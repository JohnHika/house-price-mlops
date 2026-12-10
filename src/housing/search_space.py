"""The hyperparameter search space. Plain Python so the Airflow DAG can import it.

Two tree ensembles are compared. Each entry becomes one Airflow task and one MLflow run.
"""

CANDIDATES = [
    {"name": "rf_shallow", "algorithm": "random_forest",
     "params": {"n_estimators": 100, "max_depth": 4}},
    {"name": "rf_medium", "algorithm": "random_forest",
     "params": {"n_estimators": 300, "max_depth": 8}},
    {"name": "rf_deep", "algorithm": "random_forest",
     "params": {"n_estimators": 500, "max_depth": 16}},
    {"name": "gb_slow", "algorithm": "gradient_boosting",
     "params": {"n_estimators": 300, "max_depth": 2, "learning_rate": 0.03}},
    {"name": "gb_medium", "algorithm": "gradient_boosting",
     "params": {"n_estimators": 200, "max_depth": 3, "learning_rate": 0.05}},
    {"name": "gb_fast", "algorithm": "gradient_boosting",
     "params": {"n_estimators": 200, "max_depth": 3, "learning_rate": 0.2}},
]
