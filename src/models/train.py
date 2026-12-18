import sys
import joblib
import logging
import pandas as pd
from pathlib import Path
from sklearn import set_config
from yaml import safe_load

root_path = Path(__file__).parent.parent.parent
sys.path.append(str(root_path))
from src.models.validation import make_encoder, make_model  # noqa: E402

set_config(transform_output="pandas")

# create a logger
logger = logging.getLogger("train_model")
logger.setLevel(logging.INFO)

# attach a console handler
handler = logging.StreamHandler()
handler.setLevel(logging.INFO)
logger.addHandler(handler)

# make a formatter
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)


def save_model(model, save_path):
    joblib.dump(model, save_path)


if __name__ == "__main__":
    # data_path
    data_path = root_path / "data/processed/train.csv"

    # read the data
    df = pd.read_csv(data_path, parse_dates=["tpep_pickup_datetime"])
    logger.info("Data read successfully")

    # set the datetime column as index
    df.set_index("tpep_pickup_datetime", inplace=True)

    # make X_train and y_train
    X_train = df.drop(columns=["total_pickups"])
    y_train = df["total_pickups"]

    # one-hot encode region and day_of_week, pass lags and EWMA through
    encoder = make_encoder()
    X_train_encoded = encoder.fit_transform(X_train)
    joblib.dump(encoder, root_path / "models/encoder.joblib")
    logger.info("Encoder fitted and saved successfully")

    # pick the model from params.yaml (chosen with walk-forward CV in cross_validate.py)
    train_params = safe_load(open(root_path / "params.yaml"))["train"]
    model = make_model(train_params["model"], train_params.get("xgboost"))
    model.fit(X_train_encoded, y_train)
    logger.info(f"Model trained successfully: {train_params['model']}")

    # save the model
    save_model(model, root_path / "models/model.joblib")
    logger.info("Model saved successfully")
