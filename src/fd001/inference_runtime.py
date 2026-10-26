"""Cross-platform runtime support for the frozen non-neural predictor.

Training remains tied to the fully pinned Linux research environment.  The
deployed predictor is a scikit-learn model, so inference does not need PyTorch.
"""
from importlib import metadata
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

from .artifacts import sha256


INFERENCE_PACKAGES = (
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "joblib",
    "threadpoolctl",
)
NEURAL_MODELS = {"lstm", "mlp", "hybrid"}


def verify_inference_bundle(root, frozen):
    """Verify immutable artifacts, source, and inference-only dependencies."""
    root, frozen = Path(root), Path(frozen)
    record = json.loads((frozen / "freeze.json").read_text())
    config = json.loads((frozen / "config.json").read_text())

    if config.get("selected") in NEURAL_MODELS:
        raise RuntimeError(
            "The frozen predictor is neural and requires the full research runtime."
        )

    for relative, expected in record["frozen_artifacts_sha256"].items():
        if sha256(frozen / relative) != expected:
            raise ValueError(f"Frozen artifact changed: {relative}")
    for relative, expected in record["code_sha256"].items():
        if sha256(root / relative) != expected:
            raise ValueError(f"Frozen inference/evaluation code changed: {relative}")

    expected_packages = record["environment"]["packages"]
    actual_packages = {name: metadata.version(name) for name in INFERENCE_PACKAGES}
    expected_inference = {name: expected_packages[name] for name in INFERENCE_PACKAGES}
    if actual_packages != expected_inference:
        raise ValueError(
            "Frozen inference dependency versions differ: "
            f"expected {expected_inference}, found {actual_packages}."
        )
    return record


def prepare_model_import(model_name):
    """Allow the sklearn predictor class to unpickle when PyTorch is absent.

    ``FittedPredictor`` shares its historical module with neural classes.  The
    placeholder only lets Python define those unused classes; attempting to use
    a neural frozen model without PyTorch is rejected above.
    """
    if model_name in NEURAL_MODELS:
        return
    try:
        __import__("torch")
        return
    except ModuleNotFoundError:
        pass

    torch = ModuleType("torch")
    nn = ModuleType("torch.nn")
    utils = ModuleType("torch.utils")
    data = ModuleType("torch.utils.data")

    nn.Module = object
    nn.functional = SimpleNamespace()
    data.DataLoader = type("DataLoader", (), {})
    data.TensorDataset = type("TensorDataset", (), {})
    utils.data = data
    torch.Tensor = type("Tensor", (), {})
    torch.nn = nn
    torch.utils = utils
    torch.backends = SimpleNamespace(
        cudnn=SimpleNamespace(benchmark=False, deterministic=False)
    )

    sys.modules.update(
        {
            "torch": torch,
            "torch.nn": nn,
            "torch.utils": utils,
            "torch.utils.data": data,
        }
    )
