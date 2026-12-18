"""
Alternative ingestion for TLC's *current* data release.

The original pipeline (data_ingestion.py -> extract_features.py) clusters the
raw GPS pickup coordinates that TLC published for early 2016. TLC has since
re-released the historical trips as Parquet with pickup/drop-off *taxi-zone IDs*
instead of coordinates, and the old CSVs are no longer publicly downloadable.

This script rebuilds the same output (data/processed/resampled_data.csv: one row
per region per 15-minute slot, with total_pickups and the shifted EWMA feature)
from the Parquet files:

  1. zone centroids: polygon centroids from TLC's taxi-zone shapefile,
     converted to latitude/longitude
  2. stream the trips in batches (constant memory) and apply the same outlier
     rules as the original pipeline: fare $0.50-$81, distance 0.25-24.43 mi,
     pickup and drop-off inside the NYC bounding box
  3. regions: StandardScaler + MiniBatchKMeans(k=30) on zone centroids weighted
     by their pickup counts (= clustering every pickup at zone resolution)
  4. 15-minute pickup counts per region, zeros -> 10, EWMA(alpha) shifted by 1

Usage:
    python src/data/build_from_tlc_parquet.py --parquet-dir data/raw --zones data/external/taxi_zones/taxi_zones.shp
"""
import argparse
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shapefile  # pyshp
from pyproj import CRS, Transformer
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler
from yaml import safe_load

logger = logging.getLogger("build_from_tlc_parquet")
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")

ROOT = Path(__file__).parent.parent.parent

# same inlier ranges as data_ingestion.py
MIN_LAT, MAX_LAT = 40.60, 40.85
MIN_LON, MAX_LON = -74.05, -73.70
MIN_FARE, MAX_FARE = 0.50, 81.0
MIN_DIST, MAX_DIST = 0.25, 24.43
START, END = pd.Timestamp("2016-01-01"), pd.Timestamp("2016-04-01")
MONTHS = ["2016-01", "2016-02", "2016-03"]


def zone_centroids(shp_path: Path) -> pd.DataFrame:
    """Area-weighted polygon centroid of every taxi zone, in lat/lon."""
    reader = shapefile.Reader(str(shp_path))
    src_crs = CRS.from_wkt(Path(shp_path).with_suffix(".prj").read_text())
    to_wgs84 = Transformer.from_crs(src_crs, "EPSG:4326", always_xy=True)
    fields = [f[0] for f in reader.fields[1:]]

    rows = []
    for rec, shp in zip(reader.records(), reader.shapes()):
        loc_id = int(dict(zip(fields, rec))["LocationID"])
        pts = np.asarray(shp.points)
        parts = list(shp.parts) + [len(pts)]
        area_sum, cx_sum, cy_sum = 0.0, 0.0, 0.0
        for a, b in zip(parts[:-1], parts[1:]):
            x, y = pts[a:b, 0], pts[a:b, 1]
            cross = x * np.roll(y, -1) - np.roll(x, -1) * y   # shoelace terms
            area = cross.sum() / 2
            if area == 0:
                continue
            area_sum += area
            cx_sum += ((x + np.roll(x, -1)) * cross).sum() / 6
            cy_sum += ((y + np.roll(y, -1)) * cross).sum() / 6
        lon, lat = to_wgs84.transform(cx_sum / area_sum, cy_sum / area_sum)
        rows.append((loc_id, lat, lon))

    df = pd.DataFrame(rows, columns=["LocationID", "lat", "lon"])
    return df.groupby("LocationID", as_index=True).mean()   # a few zones have several records


def stream_counts(parquet_dir: Path, centroids: pd.DataFrame, batch_size: int = 2_000_000):
    """Stream all trips and return pickup counts per (zone, 15-min slot)."""
    in_box = centroids[
        centroids["lat"].between(MIN_LAT, MAX_LAT) & centroids["lon"].between(MIN_LON, MAX_LON)
    ].index
    in_box = pd.Index(in_box)
    cols = ["tpep_pickup_datetime", "PULocationID", "DOLocationID", "trip_distance", "fare_amount"]

    parts, raw_rows, kept_rows = [], 0, 0
    for month in MONTHS:
        pf = pq.ParquetFile(parquet_dir / f"yellow_tripdata_{month}.parquet")
        for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
            df = batch.to_pandas()
            raw_rows += len(df)
            mask = (
                df["fare_amount"].between(MIN_FARE, MAX_FARE)
                & df["trip_distance"].between(MIN_DIST, MAX_DIST)
                & df["PULocationID"].isin(in_box)
                & df["DOLocationID"].isin(in_box)
                & (df["tpep_pickup_datetime"] >= START)
                & (df["tpep_pickup_datetime"] < END)
            )
            df = df.loc[mask, ["tpep_pickup_datetime", "PULocationID"]]
            kept_rows += len(df)
            df["slot"] = df["tpep_pickup_datetime"].dt.floor("15min")
            parts.append(df.groupby(["PULocationID", "slot"]).size())
            logger.info(f"{month}: processed {raw_rows:,} trips so far, kept {kept_rows:,}")

    counts = pd.concat(parts).groupby(level=[0, 1]).sum()
    logger.info(f"Total trips: {raw_rows:,}; after outlier removal: {kept_rows:,}")
    return counts


def main(parquet_dir: Path, shp_path: Path):
    params = safe_load(open(ROOT / "params.yaml"))["extract_features"]

    centroids = zone_centroids(shp_path)
    counts = stream_counts(parquet_dir, centroids)

    # ---- regions: weighted K-means on zone centroids -------------------------
    zone_totals = counts.groupby(level=0).sum()
    zones = centroids.loc[zone_totals.index, ["lat", "lon"]]
    X = zones.rename(columns={"lat": "pickup_latitude", "lon": "pickup_longitude"})
    w = zone_totals.values.astype(float)

    scaler = StandardScaler().fit(X, sample_weight=w)
    kmeans = MiniBatchKMeans(**params["mini_batch_kmeans"]).fit(scaler.transform(X), sample_weight=w)
    zone_to_region = pd.Series(kmeans.predict(scaler.transform(X)), index=zones.index)
    joblib.dump(scaler, ROOT / "models/scaler.joblib")
    joblib.dump(kmeans, ROOT / "models/mb_kmeans.joblib")
    logger.info(f"{len(zones)} zones clustered into {kmeans.n_clusters} regions")

    # ---- 15-minute series per region ----------------------------------------
    c = counts.rename("n").reset_index()
    c["region"] = c["PULocationID"].map(zone_to_region)
    series = c.groupby(["region", "slot"])["n"].sum()

    slots = pd.date_range(START, END, freq="15min", inclusive="left")
    full = pd.MultiIndex.from_product([range(kmeans.n_clusters), slots], names=["region", "tpep_pickup_datetime"])
    series = series.reindex(full, fill_value=0).rename("total_pickups")
    zeros = int((series == 0).sum())
    series = series.replace(0, 10)   # same epsilon as the original (keeps MAPE defined)
    logger.info(f"{len(series):,} region-slots; {zeros:,} zero slots replaced with 10")

    df = series.reset_index()
    # EWMA per region, shifted by one slot so the feature only uses the past
    df["avg_pickups"] = (
        df.groupby("region")["total_pickups"]
        .transform(lambda s: s.ewm(**params["ewma"]).mean().shift(1))
        .round()
    )
    df = df.set_index("tpep_pickup_datetime")[["region", "total_pickups", "avg_pickups"]]

    out = ROOT / "data/processed/resampled_data.csv"
    df.to_csv(out, index=True)
    logger.info(f"Saved {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet-dir", type=Path, default=ROOT / "data/raw")
    ap.add_argument("--zones", type=Path, default=ROOT / "data/external/taxi_zones/taxi_zones.shp")
    a = ap.parse_args()
    main(a.parquet_dir, a.zones)
