import time
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from .models import RULNetwork, NeuralEstimator, set_seed
from .features import represent


def new_estimator(X, y, kind, seed):
    set_seed(seed)
    network = RULNetwork(X.shape[2], kind)
    summary_scaler = StandardScaler().fit(represent(X, "mean_slope")) if kind != "lstm" else None
    mean, scale = float(y.mean()), float(y.std(ddof=0))
    if scale <= 0:
        raise ValueError("Targets have no variation.")
    return NeuralEstimator(network, mean, scale, summary_scaler)


def loader_for(estimator, X, y, config):
    return DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(estimator.summary_values(X)),
                      torch.from_numpy(y)), batch_size=config["batch_size"], shuffle=True, drop_last=False,
                      generator=torch.Generator().manual_seed(config["order_seed"]), num_workers=0)


def train_epoch(estimator, loader, optimizer, config):
    estimator.network.train()
    total = 0.
    for X, S, y in loader:
        optimizer.zero_grad()
        pred = estimator.network(X, S)
        target = (y - estimator.target_mean) / estimator.target_scale
        loss = torch.nn.functional.mse_loss(pred, target)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite training loss.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(estimator.network.parameters(), config["gradient_clip"], error_if_nonfinite=True)
        optimizer.step()
        total += float(loss.detach()) * len(X)
    return total / len(loader.dataset)


def fit_neural(X, y, kind, seed, config, validation=None, epochs=None):
    estimator = new_estimator(X, y, kind, seed)
    loader = loader_for(estimator, X, y, config)
    optimizer = torch.optim.Adam(estimator.network.parameters(), lr=config["learning_rate"])
    best, best_epoch, best_state, stale = np.inf, 0, None, 0
    history = []
    for epoch in range(1, (epochs if epochs is not None else config["max_epochs"]) + 1):
        loss = train_epoch(estimator, loader, optimizer, config)
        row = {"epoch": epoch, "normalized_training_mse_during_updates": loss}
        if validation is not None:
            Xv, yv = validation
            row["train_rmse"] = float(np.sqrt(np.mean((estimator.predict(X)-y)**2)))
            row["inner_rmse"] = float(np.sqrt(np.mean((estimator.predict(Xv)-yv)**2)))
            if row["inner_rmse"] < best:
                best, best_epoch, stale = row["inner_rmse"], epoch, 0
                best_state = {k: v.detach().clone() for k, v in estimator.network.state_dict().items()}
            else:
                stale += 1
        history.append(row)
        if validation is not None and stale >= config["patience"]:
            break
    if validation is not None:
        estimator.network.load_state_dict(best_state)
        restored = np.sqrt(np.mean((estimator.predict(validation[0])-validation[1])**2))
        np.testing.assert_allclose(restored, best, rtol=1e-7)
    else:
        best_epoch = epochs
    return estimator, int(best_epoch), history


def benchmark(predictor, X):
    """CPU, four threads, warmed transformed windows. Includes feature/summary extraction.

    Excludes raw parsing, row scaling, window construction, and disk/model loading.
    Batch-1 is latency; batch-256 amortized cost is throughput, not latency.
    """
    result = {}
    for size, repeats in [(1, 30), (min(256, len(X)), 10)]:
        probe = X[:size]
        for _ in range(3): predictor.predict_windows(probe)
        elapsed = []
        for _ in range(repeats):
            start = time.perf_counter()
            predictor.predict_windows(probe)
            elapsed.append(time.perf_counter() - start)
        result[f"batch_{size}_median_ms"] = float(np.median(elapsed) * 1000)
        result[f"batch_{size}_p95_ms"] = float(np.quantile(elapsed, .95) * 1000)
    return result

