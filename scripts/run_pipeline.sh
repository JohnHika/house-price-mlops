#!/usr/bin/env bash
# Trigger the DAG and wait for the result. MLflow and Airflow must already be running.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
AIRFLOW="$HPM_HOME/venv-airflow/bin/airflow"
DAG=house_price_pipeline
RUN_ID="cli_$(date +%Y%m%dT%H%M%S)"

"$AIRFLOW" dags unpause "$DAG" >/dev/null
"$AIRFLOW" dags trigger "$DAG" --run-id "$RUN_ID" >/dev/null
echo "Triggered $RUN_ID"

for _ in $(seq 1 120); do
  state=$("$AIRFLOW" dags list-runs "$DAG" --output plain 2>/dev/null |
    awk -v id="$RUN_ID" '$2 == id {print $3}')
  if [ "$state" = success ] || [ "$state" = failed ]; then break; fi
  sleep 5
done

"$AIRFLOW" tasks states-for-dag-run "$DAG" "$RUN_ID" --output table
echo "DAG run state: $state"
[ "$state" = success ]
