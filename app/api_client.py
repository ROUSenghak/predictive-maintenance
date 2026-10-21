"""HTTP boundary for the replay UI; no local model or inference fallback."""
import math
import os
from typing import Literal

import requests
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, ValidationError


class APIError(Exception):
    """An actionable error suitable for the application UI."""


class ResponseModel(BaseModel):
    model_config = ConfigDict(strict=True)


class WarningPolicy(ResponseModel):
    threshold_cycles: FiniteFloat
    consecutive_cycles: int = Field(ge=1)
    minimum_real_history: int = Field(ge=1)
    latching: bool
    minimum_timely_lead: int = Field(ge=1)
    premature_lead_above: int = Field(ge=1)


class ReplayMetadata(ResponseModel):
    sensor_names: list[str] = Field(min_length=1)
    evaluation_engine_ids: list[int] = Field(min_length=1)
    training_engine_count: int = Field(ge=1)
    calibration_engine_count: int = Field(ge=1)
    warning: WarningPolicy


class ModelInfo(ResponseModel):
    dataset: Literal["FD001"]
    representation: Literal["mean_slope"]
    window_cycles: Literal[30]
    measurement_count: int = Field(ge=1)
    model_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    replay: ReplayMetadata


class PredictionPoint(ResponseModel):
    cycle: int = Field(ge=1)
    prediction: FiniteFloat
    warning: bool


class SensorPoint(ResponseModel):
    cycle: int = Field(ge=1)
    value: FiniteFloat


class ReplayResult(ResponseModel):
    engine_id: int = Field(ge=1)
    observed_through_cycle: int = Field(ge=1)
    predicted_rul_cycles: FiniteFloat
    padded_cycles: int = Field(ge=0)
    model_sha256: str
    warning_active: bool
    prediction_history: list[PredictionPoint]
    sensor: str
    sensor_history: list[SensorPoint]


class ReplayClient:
    def __init__(self, base_url=None):
        self.base_url = (base_url if base_url is not None else os.environ.get(
            "PREDICTIVE_MAINTENANCE_API_URL", "http://127.0.0.1:8000"
        )).rstrip("/")

    def _request(self, method, path, **kwargs):
        try:
            response = requests.request(
                method, f"{self.base_url}/{path}", timeout=(3, 30), **kwargs
            )
        except requests.Timeout as error:
            raise APIError("The prediction API timed out. Check the server and click Retry.") from error
        except requests.ConnectionError as error:
            raise APIError(
                "Cannot connect to the prediction API. Start the FastAPI server, "
                "check PREDICTIVE_MAINTENANCE_API_URL, and click Retry."
            ) from error
        except requests.RequestException as error:
            raise APIError("The API request failed. Check PREDICTIVE_MAINTENANCE_API_URL and click Retry.") from error
        if not response.ok:
            if response.status_code == 422:
                raise APIError("The API rejected the replay input (HTTP 422). Check the selected history and sensor, then retry.")
            raise APIError(f"The prediction API returned HTTP {response.status_code}. Check the API server and click Retry.")
        try:
            return response.json()
        except ValueError as error:
            raise APIError("The API returned malformed JSON. Check the API server and click Retry.") from error

    def model_info(self):
        try:
            info = ModelInfo.model_validate(self._request("GET", "model-info"))
            replay = info.replay
            if (len(set(replay.sensor_names)) != len(replay.sensor_names)
                    or not all(name.startswith("sensor_") for name in replay.sensor_names)
                    or len(set(replay.evaluation_engine_ids)) != len(replay.evaluation_engine_ids)
                    or any(engine < 1 for engine in replay.evaluation_engine_ids)):
                raise ValueError("Invalid replay choices")
            return info.model_dump()
        except (ValidationError, ValueError) as error:
            raise APIError("The API returned incompatible model metadata. Check that the API and app use the same version.") from error

    def replay(self, history, sensor, metadata):
        data = self._request("POST", "replay", json={"history": history, "sensor": sensor})
        try:
            result = ReplayResult.model_validate(data)
            endpoint = int(history[-1]["cycle"])
            window = metadata["window_cycles"]
            if (result.engine_id != int(history[0]["engine_id"])
                    or result.observed_through_cycle != endpoint
                    or result.model_sha256 != metadata["model_sha256"]
                    or result.sensor != sensor
                    or sensor not in metadata["replay"]["sensor_names"]):
                raise ValueError("Response identity mismatch")
            if ([point.cycle for point in result.sensor_history] != list(range(1, endpoint + 1))
                    or [point.cycle for point in result.prediction_history] != list(range(window, endpoint + 1))
                    or result.padded_cycles != max(0, window - len(history))):
                raise ValueError("Response history mismatch")
            if result.prediction_history:
                last = result.prediction_history[-1]
                if (last.warning != result.warning_active or not math.isclose(
                        last.prediction, result.predicted_rul_cycles, rel_tol=0, abs_tol=1e-9)):
                    raise ValueError("Response endpoint mismatch")
            elif result.warning_active:
                raise ValueError("Warning before complete history")
            return result.model_dump()
        except (ValidationError, ValueError, KeyError, IndexError, TypeError) as error:
            raise APIError(
                "The API returned an incompatible replay or a different model. "
                "Click Retry to reload model details and request a fresh replay."
            ) from error
