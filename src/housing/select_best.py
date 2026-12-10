"""Task 3: pick the best run of this batch and promote it in the Model Registry."""
import json
import os

import mlflow
from mlflow import MlflowClient

from housing import config
from housing.search_space import CANDIDATES


def main() -> None:
    mlflow.set_tracking_uri(config.TRACKING_URI)
    client = MlflowClient()
    batch_id = os.environ.get("BATCH_ID", "manual")
    experiment = client.get_experiment_by_name(config.EXPERIMENT)

    runs = client.search_runs(
        [experiment.experiment_id],
        filter_string=f"tags.batch_id = '{batch_id}' and attributes.status = 'FINISHED'",
        order_by=[f"metrics.{config.PRIMARY_METRIC} ASC"],
    )
    trained = {run.data.tags["candidate"] for run in runs}
    missing = {c["name"] for c in CANDIDATES} - trained
    if missing:
        raise RuntimeError(f"Batch {batch_id} has no finished run for: {sorted(missing)}")

    best = runs[0]
    metrics = best.data.metrics
    version = mlflow.register_model(best.data.tags["model_uri"], config.MODEL_NAME)
    client.set_registered_model_alias(config.MODEL_NAME, config.ALIAS, version.version)
    for key in ("cv_rmse_mean", "test_rmse", "test_r2"):
        client.set_model_version_tag(config.MODEL_NAME, version.version, key, f"{metrics[key]:.4f}")
    client.set_tag(best.info.run_id, "selected_as_best", "true")

    summary = {
        "batch_id": batch_id,
        "candidate": best.data.tags["candidate"],
        "run_id": best.info.run_id,
        "model_version": version.version,
        "metrics": metrics,
    }
    config.HPM_HOME.mkdir(parents=True, exist_ok=True)
    (config.HPM_HOME / "best_model.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
