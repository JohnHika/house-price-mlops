"""Airflow DAG: prepare data, train every candidate, register the best, verify it.

Each task runs the model code with its own Python environment ($ML_PYTHON), so
Airflow only orchestrates and never needs scikit-learn or MLflow installed.
"""
from datetime import datetime, timedelta

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG

from housing.search_space import CANDIDATES


def ml_task(task_id: str, module: str) -> BashOperator:
    return BashOperator(
        task_id=task_id,
        bash_command=f'"$ML_PYTHON" -m {module}',
        env={"BATCH_ID": "{{ run_id }}"},
        append_env=True,
    )


with DAG(
    dag_id="house_price_pipeline",
    description="Train, select and verify a house price model",
    schedule=None,  # run on demand
    start_date=datetime(2026, 12, 1),
    catchup=False,
    max_active_runs=1,
    max_active_tasks=3,
    default_args={"retries": 1, "retry_delay": timedelta(seconds=30)},
    tags=["mlops"],
) as dag:
    prepare = ml_task("prepare_data", "housing.data")
    training = [
        ml_task(f"train_{c['name']}", f"housing.train --candidate {c['name']}") for c in CANDIDATES
    ]
    select = ml_task("select_best_model", "housing.select_best")
    verify = ml_task("verify_champion", "housing.verify")

    prepare >> training >> select >> verify
