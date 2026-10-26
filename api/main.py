import pandas as pd
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from fd001.data import COLUMNS, validate_measurements

from contextlib import asynccontextmanager
import json

import joblib
from fastapi import FastAPI, Request
from fastapi.responses import RedirectResponse
from threadpoolctl import threadpool_limits

from fd001.data import project_root
from fd001.inference_runtime import prepare_model_import, verify_inference_bundle
from fd001.features import make_windows
from fd001.warnings import warning_states


@asynccontextmanager
async def lifespan(app: FastAPI):
    root = project_root()
    frozen = root / "artifacts/frozen"

    # Verify the artifact, inference code, and core dependencies.
    freeze_record = verify_inference_bundle(root, frozen)

    # Load once when this server process starts.
    config = json.loads((frozen / "config.json").read_text())
    prepare_model_import(config["selected"])
    model = joblib.load(frozen / "model/predictor.joblib")
    split = json.loads((frozen / "split.json").read_text())

    app.state.model = model
    app.state.config = config
    app.state.split = split
    app.state.model_info = {
        "dataset": config["dataset"],
        "representation": model.representation,
        "window_cycles": config["window"],
        "measurement_count": len(model.preprocessor.features),
        "model_sha256": freeze_record["frozen_artifacts_sha256"][
            "model/predictor.joblib"
        ],
        "replay": {
            "sensor_names": [name for name in model.preprocessor.features if name.startswith("sensor_")],
            "evaluation_engine_ids": split["evaluation"],
            "training_engine_count": len(split["train"]),
            "calibration_engine_count": len(split["calibration"]),
            "warning": config["warning"],
        },
    }

    try:
        # Apply the frozen CPU thread budget for the whole server lifespan.
        with threadpool_limits(limits=4):
            yield
    finally:
        app.state.model = None


app = FastAPI(
    title="Engine RUL API",
    version="0.1.0",
    lifespan=lifespan,
)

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


class ReplayRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    history: list[dict[str, FiniteFloat]] = Field(min_length=1, max_length=10000)
    sensor: str


def measured_history(rows):
    if any(set(row) != set(COLUMNS) for row in rows):
        raise HTTPException(
            status_code=422,
            detail=f"Each row must contain these columns: {COLUMNS}",
        )

    history = pd.DataFrame(rows, columns=COLUMNS)
    try:
        validate_measurements(history)
        if history.engine_id.nunique() != 1:
            raise ValueError("Replay inference expects one engine's observed prefix.")
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return history


def prediction_response(history, predicted_rul, padded_cycles, request):
    return {
        "engine_id": int(history.engine_id.iloc[0]),
        "observed_through_cycle": int(history.cycle.iloc[-1]),
        "predicted_rul_cycles": float(predicted_rul),
        "padded_cycles": int(padded_cycles),
        "model_sha256": request.app.state.model_info["model_sha256"],
    }


@app.post("/predict")
def predict(payload: PredictionRequest, request: Request):
    history = measured_history(payload.history)
    try:
        predicted_rul, padded_cycles = (
            request.app.state.model.predict_history(history)
        )
    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error

    return prediction_response(history, predicted_rul, padded_cycles, request)


@app.post("/replay")
def replay(payload: ReplayRequest, request: Request):
    history = measured_history(payload.history)
    model = request.app.state.model
    config = request.app.state.config
    if payload.sensor not in request.app.state.model_info["replay"]["sensor_names"]:
        raise HTTPException(status_code=422, detail="Choose a sensor listed in /model-info replay.sensor_names.")

    try:
        if len(history) < config["window"]:
            prediction, padded = model.predict_history(history)
            trajectory, warning = [], False
        else:
            windows, keys = make_windows(history, model.preprocessor, length=config["window"])
            predictions = model.predict_windows(windows)
            states = warning_states(keys.end_cycle, predictions, config["warning"])
            trajectory = [
                {"cycle": int(cycle), "prediction": float(value), "warning": bool(state)}
                for cycle, value, state in zip(keys.end_cycle, predictions, states)
            ]
            prediction, padded, warning = predictions[-1], 0, bool(states[-1])
        values = model.preprocessor.transform(history)[:, model.preprocessor.features.index(payload.sensor)]
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    return {
        **prediction_response(history, prediction, padded, request),
        "warning_active": warning,
        "prediction_history": trajectory,
        "sensor": payload.sensor,
        "sensor_history": [
            {"cycle": int(cycle), "value": float(value)}
            for cycle, value in zip(history.cycle, values)
        ],
    }
