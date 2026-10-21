import pandas as pd
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from fd001.data import COLUMNS, validate_measurements

from contextlib import asynccontextmanager
import json

import joblib
from fastapi import FastAPI, Request

from fd001.data import project_root
from fd001.final_procedure import verify_freeze


@asynccontextmanager
async def lifespan(app: FastAPI):
    root = project_root()
    frozen = root / "artifacts/frozen"

    # Verify the artifact, inference code, and core dependencies.
    freeze_record = verify_freeze(root, frozen)

    # Load once when this server process starts.
    model = joblib.load(frozen / "model/predictor.joblib")
    config = json.loads((frozen / "config.json").read_text())

    app.state.model = model
    app.state.model_info = {
        "dataset": config["dataset"],
        "representation": model.representation,
        "window_cycles": config["window"],
        "measurement_count": len(model.preprocessor.features),
        "model_sha256": freeze_record["frozen_artifacts_sha256"][
            "model/predictor.joblib"
        ],
    }

    try:
        yield
    finally:
        app.state.model = None


app = FastAPI(
    title="Engine RUL API",
    version="0.1.0",
    lifespan=lifespan,
)

from fastapi.responses import RedirectResponse


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="docs")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/model-info")
def model_info(request: Request):
    return request.app.state.model_info

class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    history: list[dict[str, FiniteFloat]] = Field(
        min_length=30,
        max_length=10000,
    )


@app.post("/predict")
def predict(payload: PredictionRequest, request: Request):
    # Convert the received measurements into a table.
    history = pd.DataFrame(payload.history)

    # Require the expected input columns and exclude extra columns.
    if set(history.columns) != set(COLUMNS):
        raise HTTPException(
            status_code=422,
            detail=f"Each row must contain these columns: {COLUMNS}",
        )

    history = history[COLUMNS]

    try:
        # Check that measurements are valid and cycles are consecutive.
        validate_measurements(history)

        # Use the model already loaded during startup.
        predicted_rul, padded_cycles = (
            request.app.state.model.predict_history(history)
        )
    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error

    return {
        "engine_id": int(history.engine_id.iloc[0]),
        "observed_through_cycle": int(history.cycle.iloc[-1]),
        "predicted_rul_cycles": predicted_rul,
        "padded_cycles": padded_cycles,
        "model_sha256": request.app.state.model_info["model_sha256"],
    }