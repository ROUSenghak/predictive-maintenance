"""Tracking tests run separately from the frozen Linux research dependencies.

    .venv-mlflow/bin/python -m unittest discover -s tests -p test_mlflow_import.py -v
"""
import csv
import importlib.util
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import import_mlflow_runs as importer


def write_csv(path, records):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.source = Path(self.temporary.name) / "archive"
        self.source.mkdir()
        (self.source / "config.json").write_text(json.dumps({
            "dataset": "FD001", "history_lengths": [30, 50, 70],
            "history_common_endpoint": 70, "target": "uncapped_RUL", "clip_predictions": False,
        }))
        (self.source / "folds.json").write_text(json.dumps([
            {"fold": 1, "outer_train": [2], "outer_valid": [1]},
            {"fold": 2, "outer_train": [1], "outer_valid": [2]},
        ]))
        predictions, summaries = [], []
        for factor, model in enumerate(importer.MODELS, 1):
            length = int(model.split("_")[1])
            for engine in [1, 2]:
                for cycle in [70, 71]:
                    actual = 72 - cycle
                    error = factor * (1 if engine == 1 else -3)
                    predictions.append(dict(model=model, engine_id=engine, end_cycle=cycle,
                                            actual_rul=actual, prediction=actual + error,
                                            padded_cycles=0, seed=-1, fold=engine))
                folder = self.source / "models" / f"fold_{engine}" / model
                folder.mkdir(parents=True)
                (folder / "config.json").write_text(json.dumps({
                    "length": length, "endpoint_min": 70, "age": False,
                    "parameters": {"max_iter": 200, "early_stopping": False},
                }))
            summaries.append(dict(model=model, mae=2 * factor, pooled_rmse=math.sqrt(5) * factor,
                                  equal_engine_mae=2 * factor, near_failure_mae=2 * factor,
                                  mean_fold_rmse=2 * factor, sd_fold_rmse=math.sqrt(2) * factor))
        write_csv(self.source / "predictions.csv", predictions)
        write_csv(self.source / "summary.csv", summaries)
        for name in ["fold_metrics.csv", "engine_metrics.csv", "paired_intervals.csv"]:
            (self.source / name).write_text("fixture\n")
        self.manifest = dict(status="complete", diagnostic=False, outer_folds=2,
                             unique_common_windows=4, git_head="a" * 40, training_sha256="b" * 64,
                             started_utc="2026-01-01T00:00:00+00:00",
                             completed_utc="2026-01-01T00:01:00+00:00")
        self.rehash()

    def rehash(self):
        self.manifest["artifacts_sha256"] = {
            str(path.relative_to(self.source)): importer.sha256(path)
            for path in self.source.rglob("*") if path.is_file() and path.name != "manifest.json"
        }
        (self.source / "manifest.json").write_text(json.dumps(self.manifest))

    def test_tampered_artifact_is_rejected(self):
        (self.source / "summary.csv").write_text("changed")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            importer.read_study(self.source)

    def test_diagnostic_run_is_rejected(self):
        self.manifest["diagnostic"] = True
        self.rehash()
        with self.assertRaisesRegex(ValueError, "non-diagnostic"):
            importer.read_study(self.source)

    def test_same_count_but_different_endpoints_is_rejected(self):
        rows = importer.read_csv(self.source / "predictions.csv")
        rows[-1]["end_cycle"] = 72
        write_csv(self.source / "predictions.csv", rows)
        self.rehash()
        with self.assertRaisesRegex(ValueError, "identical endpoints"):
            importer.read_study(self.source)

    def test_incorrect_saved_metric_is_rejected_even_with_matching_hashes(self):
        rows = importer.read_csv(self.source / "summary.csv")
        rows[0]["equal_engine_mae"] = 99
        write_csv(self.source / "summary.csv", rows)
        self.rehash()
        with self.assertRaisesRegex(ValueError, "disagrees with predictions"):
            importer.read_study(self.source)

    @unittest.skipUnless(importlib.util.find_spec("mlflow"), "Use the optional MLflow environment")
    def test_real_sqlite_import_preserves_metrics_provenance_and_avoids_duplicates(self):
        from mlflow.tracking import MlflowClient

        study = importer.read_study(self.source)
        storage = Path(self.temporary.name) / "tracking"
        first = importer.import_study(study, storage)
        second = importer.import_study(study, storage)
        self.assertEqual(first["run_id"], second["run_id"])
        self.assertEqual(second["status"], "already_imported")
        client = MlflowClient(tracking_uri=f"sqlite:///{storage / 'mlflow.db'}")
        parent = client.get_run(first["run_id"])
        runs = client.search_runs([parent.info.experiment_id])
        self.assertEqual(len(runs), 4)
        self.assertTrue(all(run.info.status == "FINISHED" for run in runs))
        self.assertEqual(parent.data.tags["source_git_commit"], self.manifest["git_head"])
        self.assertEqual(parent.data.tags["original_started_utc"], self.manifest["started_utc"])
        self.assertIn("evidence/predictions.csv", [a.path for a in client.list_artifacts(parent.info.run_id, "evidence")])
        for run in runs:
            name = run.data.tags["mlflow.runName"]
            if name in importer.MODELS:
                self.assertEqual(run.data.tags["mlflow.parentRunId"], first["run_id"])
                self.assertEqual(run.data.metrics, study["candidates"][name]["metrics"])
                self.assertEqual(run.data.params["endpoint_min"], "70")
                self.assertEqual(run.data.params["hgb.max_iter"], "200")

    @unittest.skipUnless(importlib.util.find_spec("mlflow"), "Use the optional MLflow environment")
    def test_upload_failure_is_recorded_and_retry_completes(self):
        from mlflow.tracking import MlflowClient

        study = importer.read_study(self.source)
        storage = Path(self.temporary.name) / "tracking"
        with patch.object(MlflowClient, "log_artifact", side_effect=RuntimeError("upload failed")):
            with self.assertRaisesRegex(RuntimeError, "upload failed"):
                importer.import_study(study, storage)
        client = MlflowClient(tracking_uri=f"sqlite:///{storage / 'mlflow.db'}")
        experiment = client.get_experiment_by_name("fd001-history-comparison")
        runs = client.search_runs([experiment.experiment_id])
        self.assertEqual([run.info.status for run in runs], ["FAILED"])
        result = importer.import_study(study, storage)
        self.assertEqual(client.get_run(result["run_id"]).info.status, "FINISHED")


if __name__ == "__main__":
    unittest.main()
