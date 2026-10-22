"""Lesson 1: turn an archived FD001 history study into comparable MLflow runs.

No fd001 imports, training, or deserialization: the frozen runtime stays separate.
Run --dry-run first to inspect exactly what will be recorded.
"""
import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("history_30", "history_50", "history_70")
EVIDENCE = (
    "config.json", "folds.json", "summary.csv", "predictions.csv",
    "fold_metrics.csv", "engine_metrics.csv", "paired_intervals.csv",
)
IMPORTER_VERSION = "1"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def read_study(source):
    """1. Verify provenance; 2. collect parameters; 3. verify comparable metrics."""
    source = Path(source).resolve()
    manifest = json.loads((source / "manifest.json").read_text())
    if manifest.get("status") != "complete" or manifest.get("diagnostic"):
        raise ValueError("Only completed, non-diagnostic history studies can be imported.")
    hashes = manifest["artifacts_sha256"]
    if not set(EVIDENCE).issubset(hashes):
        raise ValueError("The manifest does not cover all required evidence files.")
    for relative, expected in hashes.items():
        path = (source / relative).resolve()
        if not path.is_relative_to(source):
            raise ValueError(f"Artifact escapes source directory: {relative}")
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Artifact hash mismatch: {relative}")

    config = json.loads((source / "config.json").read_text())
    if (config.get("dataset") != "FD001"
            or config.get("history_lengths") != [30, 50, 70]
            or config.get("target") != "uncapped_RUL"
            or config.get("clip_predictions") is not False):
        raise ValueError("This importer supports the FD001 30/50/70-cycle history study only.")
    endpoint_min = config["history_common_endpoint"]
    if endpoint_min < 70:
        raise ValueError("Matched endpoints must accommodate all three histories.")
    folds = json.loads((source / "folds.json").read_text())
    fold_ids = [fold["fold"] for fold in folds]
    if len(fold_ids) != len(set(fold_ids)) or len(folds) != manifest["outer_folds"]:
        raise ValueError("Invalid fold definitions.")
    membership = {}
    for fold in folds:
        if set(fold["outer_train"]) & set(fold["outer_valid"]):
            raise ValueError("Training and validation engines overlap.")
        for engine in fold["outer_valid"]:
            if engine in membership:
                raise ValueError("An engine occurs in multiple validation folds.")
            membership[engine] = fold["fold"]

    summaries = read_csv(source / "summary.csv")
    rows = defaultdict(list)
    for row in read_csv(source / "predictions.csv"):
        if row["model"] in MODELS:
            rows[row["model"]].append(row)
    candidates, reference = {}, None
    for model in MODELS:
        length = int(model.split("_")[1])
        settings, model_files = None, []
        for fold_id in fold_ids:
            relative = f"models/fold_{fold_id}/{model}/config.json"
            if relative not in hashes:
                raise ValueError(f"Unverified model configuration: {relative}")
            saved = json.loads((source / relative).read_text())
            if (saved["length"] != length or saved["endpoint_min"] != endpoint_min
                    or saved["age"] is not False):
                raise ValueError(f"Model configuration differs from comparison: {relative}")
            if settings is not None and settings != saved["parameters"]:
                raise ValueError(f"Estimator settings vary across folds: {model}")
            settings = saved["parameters"]
            model_files.append(relative)

        population, absolute, squared, near = {}, [], [], []
        by_engine, by_fold = defaultdict(list), defaultdict(list)
        for row in rows[model]:
            engine, cycle, fold = (int(row[key]) for key in ["engine_id", "end_cycle", "fold"])
            actual, prediction = float(row["actual_rul"]), float(row["prediction"])
            if (not math.isfinite(actual) or not math.isfinite(prediction) or actual < 0
                    or cycle < endpoint_min or membership.get(engine) != fold
                    or int(row["padded_cycles"]) != 0 or int(row["seed"]) != -1):
                raise ValueError(f"Invalid evaluation endpoint: {model}, engine {engine}, cycle {cycle}")
            key = (engine, cycle)
            if key in population:
                raise ValueError(f"Duplicate evaluation endpoint: {model}, {key}")
            population[key] = (actual, fold)
            error = prediction - actual
            absolute.append(abs(error))
            squared.append(error ** 2)
            by_engine[engine].append(abs(error))
            by_fold[fold].append(error ** 2)
            if actual <= 30:
                near.append(abs(error))
        if (not population or not near or set(by_engine) != set(membership)
                or len(population) != manifest["unique_common_windows"]):
            raise ValueError(f"Missing expected evaluation population: {model}")
        if reference is not None and population != reference:
            raise ValueError("History candidates do not have identical endpoints, labels, and folds.")
        reference = population
        fold_rmse = [math.sqrt(statistics.fmean(values)) for values in by_fold.values()]
        calculated = {
            "mae": statistics.fmean(absolute),
            "pooled_rmse": math.sqrt(statistics.fmean(squared)),
            "equal_engine_mae": statistics.fmean(statistics.fmean(v) for v in by_engine.values()),
            "near_failure_mae": statistics.fmean(near),
            "mean_fold_rmse": statistics.fmean(fold_rmse),
            "sd_fold_rmse": statistics.stdev(fold_rmse),
        }
        matching = [row for row in summaries if row["model"] == model]
        if len(matching) != 1:
            raise ValueError(f"Expected one summary row for {model}.")
        metrics = {key: float(matching[0][key]) for key in calculated}
        for key, value in calculated.items():
            if not math.isclose(metrics[key], value, rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError(f"Saved metric disagrees with predictions: {model}/{key}")
        candidates[model] = {
            "parameters": {
                "dataset": config["dataset"], "target": config["target"],
                "history_length": length, "endpoint_min": endpoint_min,
                "representation": "mean_slope", "include_age": False,
                "clip_predictions": False, "outer_folds": len(folds),
                "evaluation_engines": len(by_engine), "evaluation_endpoints": len(population),
                **{f"hgb.{key}": value for key, value in settings.items()},
            },
            "metrics": metrics, "model_config_files": model_files,
        }
    return {
        "source": source, "manifest": manifest,
        "manifest_sha256": sha256(source / "manifest.json"), "candidates": candidates,
    }


def import_study(study, storage, experiment_name="fd001-history-comparison", tracking_uri=None):
    """4. Log parameters/metrics/artifacts/tags; skip completed repeat imports.

    Run one importer at a time. Failed imports remain visible; retrying creates a
    new attempt. An MLflow outage never changes the source archive.
    """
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
        raise ValueError("Restore the deleted MLflow experiment or choose another name.")
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(
        experiment_name, artifact_location=artifact_location)
    existing = client.search_runs([experiment_id], filter_string=(
        f"tags.source_manifest_sha256 = '{study['manifest_sha256']}' "
        f"AND tags.importer_version = '{IMPORTER_VERSION}' "
        "AND tags.import_kind = 'historical-study' AND attributes.status = 'FINISHED'"
    ), max_results=1)
    if existing:
        return {"status": "already_imported", "run_id": existing[0].info.run_id}

    manifest, source = study["manifest"], study["source"]
    tags = {
        "source_manifest_sha256": study["manifest_sha256"],
        "source_git_commit": manifest["git_head"],
        "source_training_sha256": manifest["training_sha256"],
        "source_directory": str(source), "importer_version": IMPORTER_VERSION,
        "importer_sha256": sha256(Path(__file__)),
        "original_started_utc": manifest["started_utc"],
        "original_completed_utc": manifest["completed_utc"],
        "imported_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_scope": "reused development fleet; matched endpoints; no fresh test claim",
    }
    parent = client.create_run(experiment_id, tags={
        **tags, "mlflow.runName": "archived-matched-history-study", "import_kind": "historical-study",
    }).info.run_id
    child = None
    try:
        for relative in ("manifest.json", *EVIDENCE):
            client.log_artifact(parent, str(source / relative), artifact_path="evidence")
        client.log_artifact(parent, str(Path(__file__)), artifact_path="importer")
        for model, candidate in study["candidates"].items():
            child = client.create_run(experiment_id, tags={
                **tags, "mlflow.runName": model, "mlflow.parentRunId": parent,
                "import_kind": "historical-candidate",
            }).info.run_id
            for key, value in candidate["parameters"].items():
                client.log_param(child, key, json.dumps(value) if not isinstance(value, str) else value)
            for key, value in candidate["metrics"].items():
                client.log_metric(child, key, value)
            for relative in candidate["model_config_files"]:
                client.log_artifact(child, str(source / relative), artifact_path=str(Path(relative).parent))
            client.set_terminated(child, status="FINISHED")
            child = None
        client.set_terminated(parent, status="FINISHED")
    except BaseException:
        # Preserve the original failure even if the tracking server is unreachable.
        for run_id in [child, parent]:
            if run_id:
                try:
                    client.set_terminated(run_id, status="FAILED")
                except Exception:
                    pass
        raise
    return {"status": "imported", "run_id": parent}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "artifacts/hgb-improvements-v1")
    parser.add_argument("--storage", type=Path, default=ROOT / ".mlflow-local")
    parser.add_argument("--experiment", default="fd001-history-comparison")
    parser.add_argument("--tracking-uri", help="Optional HTTP tracking server; default: local SQLite.")
    parser.add_argument("--dry-run", action="store_true", help="Validate and preview without MLflow or writes.")
    args = parser.parse_args()
    study = read_study(args.source)
    print("Verified archive; metrics recomputed from matching prediction populations.")
    for model, candidate in study["candidates"].items():
        params, metrics = candidate["parameters"], candidate["metrics"]
        print(f"{model}: endpoints={params['evaluation_endpoints']}, "
              f"equal_engine_mae={metrics['equal_engine_mae']:.5f}, "
              f"pooled_rmse={metrics['pooled_rmse']:.5f}")
    if not args.dry_run:
        print(json.dumps(import_study(study, args.storage, args.experiment, args.tracking_uri), indent=2))


if __name__ == "__main__":
    main()
