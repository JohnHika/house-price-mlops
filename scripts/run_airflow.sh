#!/usr/bin/env bash
# Airflow (scheduler, UI, workers): http://127.0.0.1:8080
# The login is generated on first start; see
#   $AIRFLOW_HOME/simple_auth_manager_passwords.json.generated
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
export AIRFLOW__API__HOST=127.0.0.1
export PATH="$HPM_HOME/venv-airflow/bin:$PATH"
exec airflow standalone
