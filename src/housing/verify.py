"""Task 4: reload the champion from the registry and prove it is the model we selected."""
import json

import mlflow
import mlflow.sklearn
from sklearn.metrics import root_mean_squared_error

from housing import config
from housing.data import load_split


def main() -> None:
    mlflow.set_tracking_uri(config.TRACKING_URI)
    summary = json.loads((config.HPM_HOME / "best_model.json").read_text())
    model = mlflow.sklearn.load_model(f"models:/{config.MODEL_NAME}@{config.ALIAS}")

    _, test = load_split()
    rmse = root_mean_squared_error(test[config.TARGET], model.predict(test[config.FEATURES]))
    logged = summary["metrics"]["test_rmse"]
    baseline = summary["metrics"]["baseline_test_rmse"]

    if abs(rmse - logged) > 1e-6:
        raise RuntimeError(f"Reloaded model scores {rmse:.4f} but the run logged {logged:.4f}")
    if rmse >= baseline:
        raise RuntimeError(f"Model ({rmse:.4f}) is no better than guessing the mean ({baseline:.4f})")
    print(f"Champion verified: test RMSE {rmse:.3f} against baseline {baseline:.3f}")


if __name__ == "__main__":
    main()
