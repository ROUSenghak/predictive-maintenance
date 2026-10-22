"""Tests for recording a fresh research diagnostic in the MLflow environment."""
import csv
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import record_mlflow_training_run as recorder


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TrainingRecordTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.source = Path(self.temporary.name) / "diagnostic-output"
        model = self.source / "models/fold_1/mean_slope"
        model.mkdir(parents=True)
        config = {
            "stage": "temporal", "dataset": "FD001", "target": "uncapped_RUL",
            "window": 30, "fold_limit": 1, "representations": ["mean_slope"],
            "shuffle_seeds": [], "clip_predictions": False,
            "hgb": {"max_iter": 20, "random_state": 42},
        }
        files = {
            "config.json": json.dumps(config),
            "folds.json": "[]\n",
            "predictions.csv": "engine_id,end_cycle,actual_rul,fold,model,seed,prediction\n1,30,2,1,mean_slope,-1,3\n",
            "summary.csv": (
                "model,mae,pooled_rmse,equal_engine_mae,near_failure_mae,mean_fold_rmse,sd_fold_rmse\n"
                "mean_slope,1,1,1,1,1,\n"
            ),
            "pooled_metrics.csv": "model,mae\nmean_slope,1\n",
            "fold_metrics.csv": "fold,model,mae\n1,mean_slope,1\n",
            "engine_metrics.csv": "engine_id,model,mae\n1,mean_slope,1\n",
            "stage_metrics.csv": "model,stage,mae\nmean_slope,near_failure,1\n",
            "timings.csv": "fold,model,total_fit_seconds\n1,mean_slope,0.1\n",
            "models/fold_1/mean_slope/predictor.joblib": "new diagnostic model bytes",
            "models/fold_1/mean_slope/preprocessing.json": "{}\n",
            "models/fold_1/mean_slope/model_config.json": "{}\n",
        }
        for relative, contents in files.items():
            path = self.source / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(contents)
        manifest = {
            "status": "complete", "diagnostic": True, "official_test_read": False,
            "git_head": "a" * 40, "training_sha256": "b" * 64,
            "started_utc": "2026-10-22T10:00:00+00:00",
            "completed_utc": "2026-10-22T10:01:00+00:00",
            "artifacts_sha256": {
                str(path.relative_to(self.source)): digest(path)
                for path in self.source.rglob("*") if path.is_file()
            },
        }
        (self.source / "manifest.json").write_text(json.dumps(manifest))
        self.log = Path(self.temporary.name) / "diagnostic-training.log"
        self.log.write_text("temporal fold=1 model=mean_slope fit=0.10s\n")
        self.storage = Path(self.temporary.name) / "tracking"

    def test_validation_rejects_missing_tampered_and_non_diagnostic_output(self):
        (self.source / "timings.csv").unlink()
        with self.assertRaisesRegex(ValueError, "missing required files"):
            recorder.read_execution(self.source, self.log)
        (self.source / "timings.csv").write_text("tampered\n")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            recorder.read_execution(self.source, self.log)

        manifest_path = self.source / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["artifacts_sha256"]["timings.csv"] = digest(self.source / "timings.csv")
        manifest["diagnostic"] = False
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "completed diagnostic"):
            recorder.read_execution(self.source, self.log)

    def test_real_sqlite_record_contains_evidence_and_is_idempotent(self):
        from mlflow.tracking import MlflowClient

        execution = recorder.read_execution(self.source, self.log)
        first = recorder.record_execution(execution, self.storage)
        second = recorder.record_execution(execution, self.storage)
        self.assertEqual(first["status"], "recorded")
        self.assertEqual(second, {**first, "status": "already_recorded"})

        client = MlflowClient(tracking_uri=f"sqlite:///{self.storage / 'mlflow.db'}")
        run = client.get_run(first["run_id"])
        self.assertEqual(run.info.status, "FINISHED")
        self.assertEqual(run.data.tags["run_kind"], "fresh-diagnostic")
        self.assertEqual(run.data.tags["source_git_commit"], "a" * 40)
        self.assertEqual(run.data.params["fold_limit"], "1")
        self.assertEqual(run.data.metrics["equal_engine_mae"], 1.0)
        recorder.verify_recorded_artifacts(client, first["run_id"], execution)
        experiment = client.get_experiment_by_name(recorder.EXPERIMENT)
        self.assertEqual(len(client.search_runs([experiment.experiment_id])), 1)

    def test_upload_failure_is_visible_and_a_retry_succeeds(self):
        from mlflow.tracking import MlflowClient

        execution = recorder.read_execution(self.source, self.log)
        with patch.object(MlflowClient, "log_artifacts", side_effect=RuntimeError("upload failed")):
            with self.assertRaisesRegex(RuntimeError, "upload failed"):
                recorder.record_execution(execution, self.storage)
        client = MlflowClient(tracking_uri=f"sqlite:///{self.storage / 'mlflow.db'}")
        experiment = client.get_experiment_by_name(recorder.EXPERIMENT)
        self.assertEqual([run.info.status for run in client.search_runs([experiment.experiment_id])], ["FAILED"])
        result = recorder.record_execution(execution, self.storage)
        statuses = sorted(run.info.status for run in client.search_runs([experiment.experiment_id]))
        self.assertEqual(statuses, ["FAILED", "FINISHED"])
        self.assertEqual(result["status"], "recorded")


if __name__ == "__main__":
    unittest.main()
