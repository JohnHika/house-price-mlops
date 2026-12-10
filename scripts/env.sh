#!/usr/bin/env bash
# Shared settings. Every other script sources this file.
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PROJECT_DIR

# Environments, databases and model files live in the Linux home folder:
# SQLite and Python are slow and unreliable on the mounted Windows drive.
export HPM_HOME="${HPM_HOME:-$HOME/hpm}"
export ML_PYTHON="$HPM_HOME/venv-ml/bin/python"
export PYTHONPATH="$PROJECT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-http://127.0.0.1:5000}"

export AIRFLOW_HOME="$HPM_HOME/airflow"
export AIRFLOW__CORE__DAGS_FOLDER="$PROJECT_DIR/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES="False"
