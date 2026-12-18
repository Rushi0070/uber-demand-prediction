uber-demand-prediction
==============================

Predicting demand for cabs across New York City for the next 15-minute interval, per region.

Based on [Himanshu-1703/uber-demand-prediction](https://github.com/Himanshu-1703/uber-demand-prediction) (MIT), extended with XGBoost, walk-forward cross-validation and an ingestion path for TLC's current data release.

## What I added

**1. Walk-forward (sliding-window) cross-validation on MAE / RMSE / MAPE** (`src/models/cross_validate.py`, DVC stage `cross_validate`)

Instead of judging models on a single train/test split, each fold trains on the previous **4 weeks** and validates on the **next week**, then the window slides forward. That gives 5 folds over Jan-Feb 2016. Splits are made on timestamps, not rows, because every 15-minute slot has one row per region. March 2016 stays an untouched hold-out.

**2. XGBoost in the training pipeline** (`params.yaml -> train.model`)

`train.py` builds the model from `params.yaml` (`linear_regression` or `xgboost`). Results on Jan-Mar 2016 (34.5M trips, 30 regions):

| Model | CV MAE (rides / slot) | CV RMSE | CV MAPE | March hold-out MAE | Hold-out RMSE | Hold-out MAPE |
|---|---|---|---|---|---|---|
| Linear Regression | 15.00 +/- 0.36 | 22.28 +/- 0.65 | 24.1% | 14.94 | 23.11 | 25.4% |
| **XGBoost** | **14.75 +/- 0.28** | **22.06 +/- 0.49** | **22.6%** | **14.54** | **22.47** | **23.7%** |

XGBoost was better on **all 5 folds** and on the hold-out, so it's the pipeline's default model. Full per-fold numbers are in `reports/cv_results.json`.

> MAPE is inflated by low-volume regions (one region averages about 5 pickups per slot, so being off by 4 rides counts as 80%). MAE/RMSE are the more meaningful metrics here. The earlier GPS-level run of the original pipeline scored 7.9% hold-out MAPE with linear regression.

**3. Ingestion for TLC's current data release** (`src/data/build_from_tlc_parquet.py`)

TLC re-released the 2016 trips as Parquet with taxi-zone IDs instead of GPS coordinates, and the original CSVs are no longer public. This script streams the Parquet files in 2M-row batches (constant memory) and applies the same outlier rules: 34.48M trips become 33.21M. It clusters zone centroids into 30 regions with the same StandardScaler + MiniBatchKMeans, weighted by pickup counts, and writes the same `resampled_data.csv` (262,080 region-slots) that the rest of the pipeline consumes.

```bash
# data: https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2016-0{1,2,3}.parquet -> data/raw/
#       https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip -> data/external/taxi_zones/
python src/data/build_from_tlc_parquet.py
python src/features/feature_processing.py
python src/models/cross_validate.py     # walk-forward CV + hold-out -> reports/cv_results.json
python src/models/train.py              # trains the model chosen in params.yaml
pytest tests/test_cross_validation.py   # no-leakage + window-size tests for the splitter
```

**4. CI: lint + unit tests on every push.** GitHub Actions runs `ruff check .` (pyflakes + pycodestyle rules) and the cross-validation unit tests on every push. The original model-gate + AWS deployment job runs after it when the `DEPLOY_ENABLED` repository variable is set.

## Original project


Project Organization
------------

    ├── LICENSE
    ├── Makefile           <- Makefile with commands like `make data` or `make train`
    ├── README.md          <- The top-level README for developers using this project.
    ├── data
    │   ├── external       <- Data from third party sources.
    │   ├── interim        <- Intermediate data that has been transformed.
    │   ├── processed      <- The final, canonical data sets for modeling.
    │   └── raw            <- The original, immutable data dump.
    │
    ├── docs               <- A default Sphinx project; see sphinx-doc.org for details
    │
    ├── models             <- Trained and serialized models, model predictions, or model summaries
    │
    ├── notebooks          <- Jupyter notebooks. Naming convention is a number (for ordering),
    │                         the creator's initials, and a short `-` delimited description, e.g.
    │                         `1.0-jqp-initial-data-exploration`.
    │
    ├── references         <- Data dictionaries, manuals, and all other explanatory materials.
    │
    ├── reports            <- Generated analysis as HTML, PDF, LaTeX, etc.
    │   └── figures        <- Generated graphics and figures to be used in reporting
    │
    ├── requirements.txt   <- The requirements file for reproducing the analysis environment, e.g.
    │                         generated with `pip freeze > requirements.txt`
    │
    ├── setup.py           <- makes project pip installable (pip install -e .) so src can be imported
    ├── src                <- Source code for use in this project.
    │   ├── __init__.py    <- Makes src a Python module
    │   │
    │   ├── data           <- Scripts to download or generate data
    │   │   └── make_dataset.py
    │   │
    │   ├── features       <- Scripts to turn raw data into features for modeling
    │   │   └── build_features.py
    │   │
    │   ├── models         <- Scripts to train models and then use trained models to make
    │   │   │                 predictions
    │   │   ├── predict_model.py
    │   │   └── train_model.py
    │   │
    │   └── visualization  <- Scripts to create exploratory and results oriented visualizations
    │       └── visualize.py
    │
    └── tox.ini            <- tox file with settings for running tox; see tox.readthedocs.io


--------

<p><small>Project based on the <a target="_blank" href="https://drivendata.github.io/cookiecutter-data-science/">cookiecutter data science project template</a>. #cookiecutterdatascience</small></p>
