"""Fixed neural architectures and a common predictor interface."""
from dataclasses import dataclass
import random
import numpy as np
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from .data import COLUMNS
from .features import make_windows, represent, shuffled_summary


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def configure_torch():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class RULNetwork(nn.Module):
    def __init__(self, features, kind):
        super().__init__()
        self.kind = kind
        if kind in {"lstm", "hybrid"}:
            self.lstm = nn.LSTM(features, 32, num_layers=1, batch_first=True)
            width = 32 + (2 * features if kind == "hybrid" else 0)
            self.head = nn.Sequential(nn.Linear(width, 16), nn.ReLU(), nn.Linear(16, 1))
        elif kind == "mlp":
            self.head = nn.Sequential(nn.Linear(2 * features, 64), nn.ReLU(), nn.Linear(64, 32),
                                      nn.ReLU(), nn.Linear(32, 1))
        else:
            raise ValueError(kind)

    def forward(self, history, summary):
        if self.kind == "mlp":
            z = summary
        else:
            states, _ = self.lstm(history)
            z = states[:, -1, :]
            if self.kind == "hybrid":
                z = torch.cat([z, summary], dim=1)
        return self.head(z).squeeze(1)


@dataclass
class NeuralEstimator:
    network: RULNetwork
    target_mean: float
    target_scale: float
    summary_scaler: StandardScaler | None

    def summary_values(self, X):
        if self.summary_scaler is None:
            return np.zeros((len(X), 1), dtype=np.float32)
        return self.summary_scaler.transform(represent(X, "mean_slope")).astype(np.float32)

    def predict(self, X):
        self.network.eval()
        S = self.summary_values(X)
        parts = []
        with torch.no_grad():
            for start in range(0, len(X), 512):
                z = self.network(torch.from_numpy(X[start:start+512]), torch.from_numpy(S[start:start+512]))
                parts.append((z * self.target_scale + self.target_mean).numpy())
        return np.concatenate(parts).astype(float)


@dataclass
class FittedPredictor:
    preprocessor: object
    estimator: object
    representation: str
    model_name: str
    shuffle_seed: int | None = None

    def predict_windows(self, X):
        if isinstance(self.estimator, NeuralEstimator):
            p = self.estimator.predict(X)
        elif self.shuffle_seed is not None:
            p = self.estimator.predict(shuffled_summary(X, self.shuffle_seed))
        else:
            p = self.estimator.predict(represent(X, self.representation))
        if np.asarray(p).shape != (len(X),) or not np.isfinite(p).all():
            raise ValueError("Invalid model predictions.")
        return p

    def predict_history(self, available_history):
        # The caller controls the observation time; labels/future lifetime never enter this path.
        frame = available_history[COLUMNS].copy()
        if frame.engine_id.nunique() != 1:
            raise ValueError("Replay inference expects one engine's observed prefix.")
        X, keys = make_windows(frame, self.preprocessor, endpoints_only=True)
        return float(self.predict_windows(X)[0]), int(keys.padded_cycles.iloc[0])

