#!/usr/bin/env bash
# Prediction API: http://127.0.0.1:8000/docs  (MLflow must already be running.)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$PROJECT_DIR"
exec "$ML_PYTHON" -m uvicorn app.main:app --host 127.0.0.1 --port 8000
