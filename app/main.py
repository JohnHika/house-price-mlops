"""FastAPI service that serves whichever model the registry calls "champion"."""
from contextlib import asynccontextmanager

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI
from mlflow import MlflowClient
from pydantic import BaseModel, ConfigDict, Field

from housing import config


class House(BaseModel):
    """Limits match the area and period of the data: outside them a prediction means little."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [config.UNSEEN_EXAMPLE]})

    transaction_date: float = Field(ge=2012, le=2014, description="Decimal year, 2013.25 = March 2013")
    house_age: float = Field(ge=0, le=60, description="Years")
    mrt_distance_m: float = Field(ge=0, le=7000, description="Metres to the nearest MRT station")
    convenience_stores: int = Field(ge=0, le=15, description="Stores within walking distance")
    latitude: float = Field(ge=24.9, le=25.05)
    longitude: float = Field(ge=121.45, le=121.6)


class Prediction(BaseModel):
    predicted_price_per_unit_area: float
    unit: str
    model_name: str
    model_version: str


def load_champion():
    mlflow.set_tracking_uri(config.TRACKING_URI)
    version = MlflowClient().get_model_version_by_alias(config.MODEL_NAME, config.ALIAS).version
    # Load that exact version, so the number reported is the number served.
    return mlflow.sklearn.load_model(f"models:/{config.MODEL_NAME}/{version}"), str(version)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model, app.state.version = load_champion()
    yield


app = FastAPI(title="House Price Prediction API", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "model_name": config.MODEL_NAME, "model_version": app.state.version}


@app.post("/predict", response_model=Prediction)
def predict(house: House):
    row = pd.DataFrame([house.model_dump()], columns=config.FEATURES).astype(float)
    value = float(app.state.model.predict(row)[0])
    return Prediction(
        predicted_price_per_unit_area=round(value, 2),
        unit=config.PRICE_UNIT,
        model_name=config.MODEL_NAME,
        model_version=app.state.version,
    )
