"""Validate and record one completed fresh diagnostic training execution.

Run this script in the separate MLflow environment. It never trains or loads a
model. The research process must first create a new output directory with
``python -m fd001.cli temporal`` in the pinned research environment.
"""
import argparse
import csv
import hashlib
import json
import math
import tempfile
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RECORDER_VERSION = "1"
EXPERIMENT = "fd001-fresh-diagnostics"
REQUIRED = (
    "config.json",
    "manifest.json",
    "folds.json",
    "predictions.csv",
    "summary.csv",
    "pooled_metrics.csv",
    "fold_metrics.csv",
    "engine_metrics.csv",
    "stage_metrics.csv",
    "timings.csv",
    "models/fold_1/mean_slope/predictor.joblib",
    "models/fold_1/mean_slope/preprocessing.json",
    "models/fold_1/mean_slope/model_config.json",
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_execution(source, training_log):
    """Validate source integrity and return metadata without importing MLflow."""
    source = Path(source).resolve()
    training_log = Path(training_log).resolve()
    if not source.is_dir() or not training_log.is_file():
        raise ValueError("Expected a diagnostic output directory and training log.")
    if not all((source / relative).is_file() for relative in REQUIRED):
        missing = [relative for relative in REQUIRED if not (source / relative).is_file()]
        raise ValueError(f"Diagnostic output is missing required files: {', '.join(missing)}")
    manifest = json.loads((source / "manifest.json").read_text())
    if (manifest.get("status") != "complete" or not manifest.get("diagnostic")
            or manifest.get("official_test_read") is not False):
        raise ValueError("Only a completed diagnostic run that did not read official test data can be recorded.")
    hashes = manifest.get("artifacts_sha256", {})
    if not set(REQUIRED) - {"manifest.json"} <= set(hashes):
        raise ValueError("The manifest does not cover all required training evidence.")
    for relative, expected in hashes.items():
        path = (source / relative).resolve()
        if not path.is_relative_to(source):
            raise ValueError(f"Artifact escapes the execution directory: {relative}")
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Artifact hash mismatch: {relative}")

    config = json.loads((source / "config.json").read_text())
    if (config.get("stage") != "temporal" or config.get("dataset") != "FD001"
            or config.get("representations") != ["mean_slope"]
            or config.get("shuffle_seeds") != [] or config.get("fold_limit") != 1
            or config.get("target") != "uncapped_RUL" or config.get("clip_predictions") is not False):
        raise ValueError("Execution is not the fixed one-fold FD001 mean-slope diagnostic.")

    with (source / "summary.csv").open(newline="") as handle:
        summaries = list(csv.DictReader(handle))
    if len(summaries) != 1 or summaries[0].get("model") != "mean_slope":
        raise ValueError("Expected exactly one mean_slope summary row.")
    metrics = {}
    for key, value in summaries[0].items():
        if key == "model" or value in (None, ""):
            continue
        try:
            number = float(value)
        except ValueError:
            continue
        if not math.isfinite(number):
            raise ValueError(f"Non-finite summary metric: {key}")
        metrics[key] = number
    expected_metrics = {"mae", "pooled_rmse", "equal_engine_mae", "near_failure_mae", "mean_fold_rmse"}
    if not expected_metrics <= set(metrics):
        raise ValueError("Diagnostic summary is missing required metrics.")

    return {
        "source": source,
        "training_log": training_log,
        "manifest": manifest,
        "manifest_sha256": sha256(source / "manifest.json"),
        "config": config,
        "metrics": metrics,
    }


def expected_artifacts(execution):
    """Return MLflow artifact paths and hashes for post-upload verification."""
    source = execution["source"]
    expected = {
        f"execution/{path.relative_to(source)}": sha256(path)
        for path in source.rglob("*") if path.is_file()
    }
    expected[f"logs/{execution['training_log'].name}"] = sha256(execution["training_log"])
    expected[f"recorder/{Path(__file__).name}"] = sha256(Path(__file__))
    return expected


def verify_recorded_artifacts(client, run_id, execution):
    """Download every recorded file and verify it byte-for-byte."""
    with tempfile.TemporaryDirectory() as temporary:
        destination = Path(temporary)
        for artifact_path, expected in expected_artifacts(execution).items():
            try:
                downloaded = Path(client.download_artifacts(run_id, artifact_path, str(destination)))
            except Exception as error:
                raise RuntimeError(f"Recorded artifact is unavailable: {artifact_path}") from error
            if not downloaded.is_file() or sha256(downloaded) != expected:
                raise RuntimeError(f"Recorded artifact failed hash verification: {artifact_path}")


def record_execution(execution, storage, experiment_name=EXPERIMENT, tracking_uri=None):
    """Append one MLflow run; an identical completed execution is idempotent."""
    from mlflow.tracking import MlflowClient

    storage = Path(storage).resolve()
    artifact_location = None
    if tracking_uri is None:
        storage.mkdir(parents=True, exist_ok=True)
        artifact_location = (storage / "artifacts").as_uri()
        tracking_uri = f"sqlite:///{storage / 'mlflow.db'}"
    client = MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is not None and experiment.lifecycle_stage != "active":
        raise ValueError("Restore the deleted experiment or choose another name.")
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(
        experiment_name, artifact_location=artifact_location)
    existing = client.search_runs([experiment_id], filter_string=(
        f"tags.source_manifest_sha256 = '{execution['manifest_sha256']}' "
        f"AND tags.recorder_version = '{RECORDER_VERSION}' "
        "AND tags.run_kind = 'fresh-diagnostic' AND attributes.status = 'FINISHED'"
    ), max_results=1)
    if existing:
        verify_recorded_artifacts(client, existing[0].info.run_id, execution)
        return {"status": "already_recorded", "run_id": existing[0].info.run_id,
                "experiment_id": experiment_id}

    manifest, config = execution["manifest"], execution["config"]
    run = client.create_run(experiment_id, tags={
        "mlflow.runName": "mean-slope-one-fold-diagnostic",
        "run_kind": "fresh-diagnostic",
        "diagnostic": "true",
        "source_manifest_sha256": execution["manifest_sha256"],
        "source_git_commit": manifest["git_head"],
        "source_training_sha256": manifest["training_sha256"],
        "recorder_version": RECORDER_VERSION,
        "recorder_sha256": sha256(Path(__file__)),
        "original_started_utc": manifest["started_utc"],
        "original_completed_utc": manifest["completed_utc"],
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_scope": "one reused development fold; diagnostic only; no fresh test claim",
    })
    run_id = run.info.run_id
    try:
        parameters = {
            "dataset": config["dataset"],
            "stage": config["stage"],
            "target": config["target"],
            "window": config["window"],
            "fold_limit": config["fold_limit"],
            "representation": config["representations"][0],
            "clip_predictions": config["clip_predictions"],
            **{f"hgb.{key}": value for key, value in config["hgb"].items()},
        }
        for key, value in parameters.items():
            client.log_param(run_id, key, json.dumps(value) if not isinstance(value, str) else value)
        for key, value in execution["metrics"].items():
            client.log_metric(run_id, key, value)
        client.log_artifacts(run_id, str(execution["source"]), artifact_path="execution")
        client.log_artifact(run_id, str(execution["training_log"]), artifact_path="logs")
        client.log_artifact(run_id, str(Path(__file__)), artifact_path="recorder")
        verify_recorded_artifacts(client, run_id, execution)
        client.set_terminated(run_id, status="FINISHED")
    except BaseException:
        try:
            client.set_terminated(run_id, status="FAILED")
        except Exception:
            pass
        raise
    return {"status": "recorded", "run_id": run_id, "experiment_id": experiment_id}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--training-log", type=Path, required=True)
    parser.add_argument("--storage", type=Path, default=ROOT / ".mlflow-local")
    parser.add_argument("--experiment", default=EXPERIMENT)
    parser.add_argument("--tracking-uri", help="Optional existing remote MLflow HTTP(S) tracking URI.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    execution = read_execution(args.source, args.training_log)
    if args.dry_run:
        result = {"status": "dry_run", "manifest_sha256": execution["manifest_sha256"],
                  "metrics": execution["metrics"]}
    else:
        result = record_execution(execution, args.storage, args.experiment, args.tracking_uri)
    print(json.dumps(result, indent=2))
    if not args.dry_run:
        base = args.tracking_uri.rstrip("/") if args.tracking_uri else "http://localhost:5001"
        print(f"Open: {base}/#/experiments/{result['experiment_id']}/runs/{result['run_id']}")


if __name__ == "__main__":
    main()
