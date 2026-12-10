"""Send a house the model has never seen to /predict and sanity-check the answer."""
import json

import httpx
import numpy as np

from housing import config
from housing.data import load_raw

URL = "http://127.0.0.1:8000/predict"


def main() -> None:
    data = load_raw()
    house = config.UNSEEN_EXAMPLE
    values = np.array([house[f] for f in config.FEATURES], dtype=float)

    matches = np.isclose(data[config.FEATURES].to_numpy(), values).all(axis=1).sum()
    if matches:
        raise SystemExit("This house is already in the dataset; change UNSEEN_EXAMPLE")
    print(f"Checked all {len(data)} rows: this house is not among them.\n")

    response = httpx.post(URL, json=house, timeout=30)
    response.raise_for_status()
    print("Request:", json.dumps(house, indent=2))
    print("Response:", json.dumps(response.json(), indent=2))

    # No true price exists for a new house, so compare with the most similar real sales.
    spread = data[config.FEATURES].std().to_numpy()
    distance = np.linalg.norm((data[config.FEATURES].to_numpy() - values) / spread, axis=1)
    nearest = data.iloc[np.argsort(distance)[:5]][config.TARGET]
    print(f"\nFive most similar real sales: {nearest.tolist()} (median {nearest.median():.1f})")


if __name__ == "__main__":
    main()
