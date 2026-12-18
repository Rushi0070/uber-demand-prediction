"""
Walk-forward (sliding-window) cross-validation on the training months, plus a
final hold-out evaluation on March, for every model listed in params.yaml.

Training data covers Jan-Feb 2016. With 15-minute slots (96 per day) and the
default params, each fold trains on the previous 4 weeks and validates on the
next week; the window then slides forward one week (5 folds). Splits are made
on timestamps, not rows, because every timestamp has one row per region.

Outputs reports/cv_results.json (per-fold and mean/std MAE, RMSE, MAPE, and
hold-out scores). If MLFLOW_TRACKING_URI is set, the summary is also logged
to MLflow.
"""
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import set_config
from sklearn.pipeline import Pipeline
from yaml import safe_load

ROOT = Path(__file__).parent.parent.parent
sys.path.append(str(ROOT))
from src.models.validation import make_encoder, make_model, regression_metrics, walk_forward_splits  # noqa: E402

set_config(transform_output="pandas")
logger = logging.getLogger("cross_validate")
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")

TARGET = "total_pickups"
SLOTS_PER_DAY = 96


def load(path):
    df = pd.read_csv(path, parse_dates=["tpep_pickup_datetime"]).set_index("tpep_pickup_datetime")
    return df.drop(columns=[TARGET]), df[TARGET]


def pipeline(name, xgb_params):
    return Pipeline([("encoder", make_encoder()), ("model", make_model(name, xgb_params))])


def summarize(folds):
    out = {}
    for m in ["MAE", "RMSE", "MAPE"]:
        vals = np.array([f[m] for f in folds])
        out[m] = {"mean": float(vals.mean()), "std": float(vals.std())}
    return out


def main():
    params = safe_load(open(ROOT / "params.yaml"))
    cv = params["cross_validate"]
    xgb_params = params["train"]["xgboost"]

    X, y = load(ROOT / "data/processed/train.csv")
    X_test, y_test = load(ROOT / "data/processed/test.csv")
    timestamps = np.sort(X.index.unique())

    train_size = cv["train_weeks"] * 7 * SLOTS_PER_DAY
    val_size = cv["val_weeks"] * 7 * SLOTS_PER_DAY

    results = {"setup": {"n_splits": cv["n_splits"], "train_weeks": cv["train_weeks"],
                         "val_weeks": cv["val_weeks"], "window": "sliding"}, "models": {}}

    for name in cv["models"]:
        folds = []
        for i, (tr_t, va_t) in enumerate(walk_forward_splits(timestamps, cv["n_splits"], train_size, val_size), 1):
            tr, va = X.index.isin(tr_t), X.index.isin(va_t)
            pipe = pipeline(name, xgb_params).fit(X[tr], y[tr])
            scores = regression_metrics(y[va], pipe.predict(X[va]))
            scores.update(fold=i, train_from=str(tr_t[0]), val_from=str(va_t[0]), val_to=str(va_t[-1]))
            folds.append(scores)
            logger.info(f"{name} fold {i}: MAE={scores['MAE']:.2f} RMSE={scores['RMSE']:.2f} MAPE={scores['MAPE']:.4f}")

        # final hold-out: fit on all of Jan-Feb, score once on March
        pipe = pipeline(name, xgb_params).fit(X, y)
        holdout = regression_metrics(y_test, pipe.predict(X_test))
        results["models"][name] = {"cv_folds": folds, "cv_summary": summarize(folds), "holdout_march": holdout}
        s = results["models"][name]["cv_summary"]
        logger.info(f"{name} CV: MAE {s['MAE']['mean']:.2f}±{s['MAE']['std']:.2f}  "
                    f"RMSE {s['RMSE']['mean']:.2f}±{s['RMSE']['std']:.2f}  "
                    f"MAPE {s['MAPE']['mean']:.4f}±{s['MAPE']['std']:.4f} | hold-out {holdout}")

    out = ROOT / "reports/cv_results.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    logger.info(f"Saved {out}")

    if os.getenv("MLFLOW_TRACKING_URI"):
        import mlflow
        mlflow.set_experiment("Walk-forward CV")
        for name, r in results["models"].items():
            with mlflow.start_run(run_name=f"cv_{name}"):
                mlflow.log_params({"model": name, **results["setup"]})
                for m, v in r["cv_summary"].items():
                    mlflow.log_metric(f"cv_{m}_mean", v["mean"])
                    mlflow.log_metric(f"cv_{m}_std", v["std"])
                for m, v in r["holdout_march"].items():
                    mlflow.log_metric(f"holdout_{m}", v)


if __name__ == "__main__":
    main()
