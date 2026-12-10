#!/usr/bin/env bash
# MLflow tracking server, registry and UI: http://127.0.0.1:5000
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
mkdir -p "$HPM_HOME/mlflow"
exec "$HPM_HOME/venv-ml/bin/mlflow" server \
  --backend-store-uri "sqlite:///$HPM_HOME/mlflow/mlflow.db" \
  --artifacts-destination "$HPM_HOME/mlflow/artifacts" \
  --host 127.0.0.1 --port 5000
