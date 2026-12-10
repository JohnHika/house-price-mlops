"""Task 2: train one candidate (or all) and log each as its own MLflow run."""
import argparse
import os

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score

from housing import config
from housing.data import load_split
from housing.search_space import CANDIDATES

ALGORITHMS = {
    "random_forest": RandomForestRegressor,
    "gradient_boosting": GradientBoostingRegressor,
}


def evaluate(model, train, test) -> dict[str, float]:
    """Fit on the training data and return all metrics. The model stays fitted."""
    x_train, y_train = train[config.FEATURES], train[config.TARGET]
    x_test, y_test = test[config.FEATURES], test[config.TARGET]

    folds = KFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.SEED)
    cv = -cross_val_score(model, x_train, y_train, cv=folds,
                          scoring="neg_root_mean_squared_error")

    model.fit(x_train, y_train)
    predicted = model.predict(x_test)

    # What you would score by always guessing the average price.
    baseline = DummyRegressor().fit(x_train, y_train).predict(x_test)

    return {
        "cv_rmse_mean": float(cv.mean()),
        "cv_rmse_std": float(cv.std()),
        "test_rmse": float(root_mean_squared_error(y_test, predicted)),
        "test_mae": float(mean_absolute_error(y_test, predicted)),
        "test_r2": float(r2_score(y_test, predicted)),
        "baseline_test_rmse": float(root_mean_squared_error(y_test, baseline)),
    }


def train_candidate(candidate: dict, batch_id: str) -> None:
    train, test = load_split()
    model = ALGORITHMS[candidate["algorithm"]](random_state=config.SEED, **candidate["params"])

    with mlflow.start_run(run_name=candidate["name"]) as run:
        # batch_id groups the runs of one pipeline execution.
        mlflow.set_tags({"batch_id": batch_id, "candidate": candidate["name"]})
        mlflow.log_params({"algorithm": candidate["algorithm"], "random_state": config.SEED,
                           "cv_folds": config.CV_FOLDS, **candidate["params"]})
        metrics = evaluate(model, train, test)
        mlflow.log_metrics(metrics)

        example = train[config.FEATURES].head(3)
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            signature=infer_signature(example, model.predict(example)),
            input_example=example,
            skops_trusted_types=config.TRUSTED_TYPES,
        )
        mlflow.set_tag("model_uri", info.model_uri)
        print(f"{candidate['name']}: run {run.info.run_id} "
              f"cv_rmse={metrics['cv_rmse_mean']:.3f} test_rmse={metrics['test_rmse']:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--candidate", choices=[c["name"] for c in CANDIDATES])
    group.add_argument("--all", action="store_true")
    args = parser.parse_args()

    mlflow.set_tracking_uri(config.TRACKING_URI)
    mlflow.set_experiment(config.EXPERIMENT)
    batch_id = os.environ.get("BATCH_ID", "manual")

    for candidate in CANDIDATES:
        if args.all or candidate["name"] == args.candidate:
            train_candidate(candidate, batch_id)


if __name__ == "__main__":
    main()
