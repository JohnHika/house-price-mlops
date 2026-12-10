#!/usr/bin/env bash
# One-time setup inside Ubuntu/WSL. Safe to run again.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

AIRFLOW_VERSION=3.4.0
PY=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
CONSTRAINTS="https://raw.githubusercontent.com/apache/airflow/constraints-${AIRFLOW_VERSION}/constraints-${PY}.txt"

mkdir -p "$HPM_HOME"

# Two environments on purpose: Airflow pins hundreds of packages, and keeping it
# apart from the model code means neither can break the other.
[ -d "$HPM_HOME/venv-ml" ] || python3 -m venv "$HPM_HOME/venv-ml"
[ -d "$HPM_HOME/venv-airflow" ] || python3 -m venv "$HPM_HOME/venv-airflow"

"$HPM_HOME/venv-ml/bin/pip" install --upgrade pip
"$HPM_HOME/venv-ml/bin/pip" install -r "$PROJECT_DIR/requirements.txt"

"$HPM_HOME/venv-airflow/bin/pip" install --upgrade pip
"$HPM_HOME/venv-airflow/bin/pip" install -r "$PROJECT_DIR/requirements-airflow.txt" --constraint "$CONSTRAINTS"

echo "Setup complete."
