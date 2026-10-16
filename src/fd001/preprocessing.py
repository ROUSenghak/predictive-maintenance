from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from .data import MEASUREMENTS


@dataclass
class Preprocessor:
    features: list[str]
    scaler: StandardScaler
    fit_engines: list[int]
    fit_rows: int
    threshold: float = 1e-8

    @classmethod
    def fit(cls, training: pd.DataFrame, allowed_ids) -> "Preprocessor":
        ids = sorted(int(i) for i in training.engine_id.unique())
        if ids != sorted(allowed_ids):
            raise ValueError("Preprocessor received engines outside its specified training partition.")
        std = training[MEASUREMENTS].astype(float).std(ddof=0)
        features = [c for c in MEASUREMENTS if std[c] > 1e-8]
        if not features:
            raise ValueError("No varying measurements in training data.")
        scaler = StandardScaler().fit(training[features].to_numpy(dtype=np.float32))
        return cls(features, scaler, ids, len(training))

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        values = frame[self.features].to_numpy(dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite measurements.")
        return self.scaler.transform(values).astype(np.float32)

    def record(self):
        return {"features": self.features, "fit_engines": self.fit_engines, "fit_rows": self.fit_rows,
                "threshold": self.threshold, "scaler_mean": self.scaler.mean_.tolist(),
                "scaler_scale": self.scaler.scale_.tolist(), "fit_dtype": "float32"}

