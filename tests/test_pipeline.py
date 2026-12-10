"""Fast checks that need no running servers."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import main
from housing import config
from housing.data import load_raw, split
from housing.search_space import CANDIDATES


def test_search_space_has_distinct_combinations():
    combos = {(c["algorithm"], tuple(sorted(c["params"].items()))) for c in CANDIDATES}
    assert len(combos) == len(CANDIDATES) >= 3
    assert len({c["name"] for c in CANDIDATES}) == len(CANDIDATES)


def test_split_is_repeatable_and_does_not_overlap():
    data = load_raw()
    train, test = split(data)
    assert len(train) + len(test) == len(data) == 414
    assert not set(train.index) & set(test.index)
    assert list(split(data)[1].index) == list(test.index)


def test_example_house_is_not_in_the_data():
    values = np.array([config.UNSEEN_EXAMPLE[f] for f in config.FEATURES], dtype=float)
    assert not np.isclose(load_raw()[config.FEATURES].to_numpy(), values).all(axis=1).any()


class FakeModel:
    def predict(self, frame):
        assert list(frame.columns) == config.FEATURES
        return np.array([42.0])


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "load_champion", lambda: (FakeModel(), "7"))
    with TestClient(main.app) as test_client:
        yield test_client


def test_predict_returns_price_and_model_version(client):
    body = client.post("/predict", json=config.UNSEEN_EXAMPLE).json()
    assert body["predicted_price_per_unit_area"] == 42.0
    assert body["model_version"] == "7"


@pytest.mark.parametrize("change", [{"house_age": -1}, {"latitude": 0}, {"bedrooms": 3}])
def test_predict_rejects_bad_input(client, change):
    assert client.post("/predict", json={**config.UNSEEN_EXAMPLE, **change}).status_code == 422
