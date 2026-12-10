"""Task 1: read the raw spreadsheet, check it, and write a fixed train/test split."""
import mlflow
import pandas as pd
from sklearn.model_selection import train_test_split

from housing import config


def load_raw() -> pd.DataFrame:
    frame = pd.read_excel(config.RAW_FILE)
    missing = set(config.COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Raw file is missing columns: {sorted(missing)}")
    frame = frame[list(config.COLUMNS)].rename(columns=config.COLUMNS)
    if frame.isna().any().any():
        raise ValueError("Raw file has empty values")
    if (frame[config.TARGET] <= 0).any():
        raise ValueError("Prices must be positive")
    return frame.astype(float)


def split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    return train_test_split(frame, test_size=config.TEST_SIZE, random_state=config.SEED)


def load_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    return (
        pd.read_csv(config.PROCESSED_DIR / "train.csv"),
        pd.read_csv(config.PROCESSED_DIR / "test.csv"),
    )


def main() -> None:
    train, test = split(load_raw())
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(config.PROCESSED_DIR / "train.csv", index=False)
    test.to_csv(config.PROCESSED_DIR / "test.csv", index=False)

    # Create the experiment here, once, so parallel training tasks do not race to do it.
    mlflow.set_tracking_uri(config.TRACKING_URI)
    mlflow.set_experiment(config.EXPERIMENT)
    print(f"Wrote {len(train)} training rows and {len(test)} test rows")


if __name__ == "__main__":
    main()
