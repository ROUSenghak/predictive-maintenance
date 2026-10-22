"""Run in .venv-mlflow: unittest discover -s tests -p 'test_mlflow*.py' -v."""
import copy
import csv
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import enrich_mlflow_runs as enrichment
import import_mlflow_runs as importer
import test_mlflow_import as fixtures


class DataTests(unittest.TestCase):
    setUp = fixtures.ArchiveTests.setUp
    rehash = fixtures.ArchiveTests.rehash

    def load(self, ids=None):
        study = importer.read_study(self.source)
        return study, enrichment.prepare_data(study, ids)

    def test_errors_weighting_folds_and_pairing(self):
        study, data = self.load()
        rows = [r for r in data["predictions"] if r["model"] == "history_50"]
        self.assertEqual([r["signed_error"] for r in rows], [2, 2, -6, -6])
        self.assertEqual([r["absolute_error"] for r in rows], [2, 2, 6, 6])
        unequal = rows[:2] + rows[2:3]
        self.assertAlmostEqual(enrichment.aggregate(unequal)["mae"], 10 / 3)
        self.assertEqual(enrichment.aggregate(unequal)["equal_engine_mae"], 4)
        folds = [r for r in data["fold_metrics"] if r["model"] == "history_50"]
        self.assertEqual([r["rmse"] for r in folds], [2, 6])
        for row in data["summary"]:
            expected = study["candidates"][row["model"]]["metrics"]
            for key, value in expected.items():
                self.assertAlmostEqual(row[key], value)
        differences = [r for r in data["engine_differences"] if r["candidate"] == "history_50"]
        self.assertEqual([r["mae_delta"] for r in differences], [1, 3])
        self.assertEqual([r["outcome"] for r in differences], ["worsened", "worsened"])

    def test_bands_boundaries_empty_groups_and_zero_error(self):
        self.assertEqual([enrichment.band_for(x) for x in [0, 30, 30.1, 60, 60.1, 90, 90.1]],
                         [enrichment.BANDS[i] for i in [0, 0, 1, 1, 2, 2, 3]])
        _, data = self.load()
        empty = [r for r in data["rul_bands"] if r["rul_band"] != enrichment.BANDS[0]]
        self.assertTrue(all(r["mae"] is None and r["predictions"] == 0 and r["engines"] == 0 for r in empty))
        self.assertIsNone(enrichment.aggregate([])["near_failure_mae"])
        row = dict(engine_id=1, actual_rul=0, signed_error=0., absolute_error=0.)
        self.assertEqual(enrichment.aggregate([row])["mae"], 0.)
        self.assertEqual(enrichment.outcome(0), "tied")
        self.assertEqual(enrichment.outcome(1e-10), "tied")
        self.assertEqual(enrichment.outcome(-2), "improved")

    def test_selection_small_population_custom_and_unknown(self):
        _, data = self.load()
        self.assertEqual(data["selected_engines"], [1, 2])
        self.assertEqual(self.load([2, 1, 2])[1]["selected_engines"], [2, 1])
        with self.assertRaisesRegex(ValueError, "Unknown"):
            self.load([999])
        with self.assertRaisesRegex(ValueError, "Unknown"):
            self.load([])

    def test_duplicate_and_nonfinite_predictions_are_rejected(self):
        rows = importer.read_csv(self.source / "predictions.csv")
        original = copy.deepcopy(rows)
        rows.append(rows[-1].copy())
        fixtures.write_csv(self.source / "predictions.csv", rows)
        self.rehash()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.load()
        for value in ["nan", "inf", "-inf"]:
            rows = copy.deepcopy(original)
            rows[0]["prediction"] = value
            fixtures.write_csv(self.source / "predictions.csv", rows)
            self.rehash()
            with self.assertRaisesRegex(ValueError, "Invalid evaluation"):
                self.load()

    def test_package_identity_includes_engines_and_code(self):
        study, data = self.load()
        recipe = enrichment.make_recipe(study, data)
        self.assertEqual(recipe["generator_sha256"], importer.sha256(Path(enrichment.__file__)))
        other = enrichment.make_recipe(study, self.load([2])[1])
        self.assertNotEqual(enrichment.canonical(recipe), enrichment.canonical(other))


def run_snapshot(run):
    return (run.info.to_proto().SerializeToString(deterministic=True), dict(run.data.metrics),
            dict(run.data.params), {k: v for k, v in run.data.tags.items() if not k.startswith("diagnostics.")})


class TrackingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # One real render, reused with independent temporary tracking stores.
        cls.fixture = fixtures.ArchiveTests()
        cls.fixture.setUp()
        cls.addClassCleanup(cls.fixture.doCleanups)
        cls.source = cls.fixture.source
        cls.study = importer.read_study(cls.source)
        cls.data = enrichment.prepare_data(cls.study)
        cls.recipe = enrichment.make_recipe(cls.study, cls.data)
        cls.bundle_id = enrichment.digest_bytes(enrichment.canonical(cls.recipe).encode())[:20]
        cls.root = Path(cls.fixture.temporary.name) / "bundle"
        from matplotlib.figure import Figure
        original_save = Figure.savefig
        cls.layout_errors = []

        def checked_save(fig, destination, *args, **kwargs):
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            title, scope, footer = [text.get_window_extent(renderer) for text in fig.texts]
            axes = [ax.get_tightbbox(renderer) for ax in fig.axes]
            if min(box.y0 for box in axes) <= footer.y1 or max(box.y1 for box in axes) >= scope.y0:
                cls.layout_errors.append(str(destination))
            if scope.y1 >= title.y0:
                cls.layout_errors.append(str(destination) + ': heading overlaps scope')
            return original_save(fig, destination, *args, **kwargs)

        with patch.object(Figure, "savefig", checked_save):
            cls.manifests = enrichment.build_bundle(cls.study, cls.data, cls.recipe, cls.root)

    def setUp(self):
        from mlflow.tracking import MlflowClient
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.storage = Path(self.temporary.name) / "tracking"
        result = importer.import_study(self.study, self.storage)
        self.client = MlflowClient(tracking_uri=f"sqlite:///{self.storage / 'mlflow.db'}")
        self.parent_id = result["run_id"]
        self.targets = enrichment.resolve_targets(self.client, self.study, "fd001-history-comparison")
        self.before = {k: run_snapshot(r) for k, r in self.targets.items()}

    def upload(self):
        return enrichment.upload_bundle(self.client, self.targets, self.root, self.manifests, self.bundle_id)

    def assert_originals_unchanged(self):
        self.assertEqual(len(self.client.search_runs([self.targets["parent"].info.experiment_id])), 4)
        for role, run in self.targets.items():
            self.assertEqual(run_snapshot(self.client.get_run(run.info.run_id)), self.before[role])

    def test_rendered_files_manifest_and_tables(self):
        from PIL import Image
        self.assertEqual(self.layout_errors, [])
        for role, manifest in self.manifests.items():
            for relative, sha in manifest["files_sha256"].items():
                path = self.root / role / relative
                self.assertEqual(importer.sha256(path), sha)
                if path.suffix == ".png":
                    with Image.open(path) as im:
                        self.assertGreaterEqual(im.width, 900)
                        self.assertGreaterEqual(im.height, 750)
                        self.assertNotEqual(im.convert("L").getextrema()[0], im.convert("L").getextrema()[1])
            with (self.root / role / "tables/rul_bands.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertTrue(any(r["mae"] == "" and r["predictions"] == "0" for r in rows))
        self.assertEqual(len(list((self.root / "parent/charts").glob("*.png"))), 7)
        self.assertEqual(len(list((self.root / "history_50/charts").glob("*.png"))), 3)

    def test_upload_repeat_and_original_records_preserved(self):
        status, namespace = self.upload()
        self.assertEqual(status, "enriched")
        with patch.object(self.client, "log_artifact", side_effect=AssertionError("Repeat must not upload")), \
             patch.object(self.client, "set_tag", side_effect=AssertionError("Repeat must not write tags")):
            self.assertEqual(self.upload()[0], "already_enriched")
        for role, run in self.targets.items():
            self.assertTrue(enrichment.verify_remote(self.client, run.info.run_id, namespace, self.manifests[role]))
        self.assert_originals_unchanged()

    def test_failure_and_retry_preserve_completed_runs(self):
        original = self.client.log_artifact
        calls = 0

        def fail_partway(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 4:
                raise RuntimeError("simulated upload outage")
            return original(*args, **kwargs)

        with patch.object(self.client, "log_artifact", side_effect=fail_partway):
            with self.assertRaisesRegex(RuntimeError, "outage"):
                self.upload()
        key = f"diagnostics.v1.{self.bundle_id}.status"
        self.assertEqual(self.client.get_run(self.parent_id).data.tags[key], "failed")
        self.assert_originals_unchanged()
        self.assertEqual(self.upload()[0], "enriched")
        self.assertEqual(self.client.get_run(self.parent_id).data.tags[key], "complete")
        self.assert_originals_unchanged()

    def test_corrupted_uploaded_file_is_detected_and_repaired(self):
        _, namespace = self.upload()
        from urllib.parse import unquote, urlsplit
        uri = self.targets["history_50"].info.artifact_uri
        file = Path(unquote(urlsplit(uri).path)) / namespace / "tables/summary.csv"
        file.write_text("corrupted test artifact")
        self.assertFalse(enrichment.verify_remote(self.client, self.targets["history_50"].info.run_id,
                                                  namespace, self.manifests["history_50"]))
        self.assertEqual(self.upload()[0], "enriched")
        self.assert_originals_unchanged()

    def test_ambiguity_missing_and_explicit_parent(self):
        with self.assertRaisesRegex(ValueError, "not found"):
            enrichment.resolve_targets(self.client, self.study, "missing")
        extra = self.client.create_run(self.targets["parent"].info.experiment_id,
                                       tags=self.targets["parent"].data.tags)
        self.client.set_terminated(extra.info.run_id)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            enrichment.resolve_targets(self.client, self.study, "fd001-history-comparison")
        targets = enrichment.resolve_targets(self.client, self.study, "fd001-history-comparison", self.parent_id)
        self.assertEqual(targets["parent"].info.run_id, self.parent_id)

    def test_bad_candidate_association_and_scores_rejected(self):
        child = self.targets["history_50"]
        self.client.set_tag(child.info.run_id, "source_manifest_sha256", "wrong")
        with self.assertRaisesRegex(ValueError, "does not match"):
            enrichment.resolve_targets(self.client, self.study, "fd001-history-comparison")
        self.client.set_tag(child.info.run_id, "source_manifest_sha256", self.study["manifest_sha256"])
        self.client.log_metric(child.info.run_id, "mae", 999)
        with self.assertRaisesRegex(ValueError, "metrics differ"):
            enrichment.resolve_targets(self.client, self.study, "fd001-history-comparison")

    def test_missing_and_unfinished_children_rejected(self):
        child = self.targets["history_70"]
        self.client.set_terminated(child.info.run_id, "FAILED")
        with self.assertRaisesRegex(ValueError, "does not match"):
            enrichment.resolve_targets(self.client, self.study, "fd001-history-comparison")
        self.client.delete_run(child.info.run_id)
        with self.assertRaisesRegex(ValueError, "exactly one completed child"):
            enrichment.resolve_targets(self.client, self.study, "fd001-history-comparison")

    def test_dry_run_no_database_or_artifact_writes(self):
        before = {p.relative_to(self.storage): importer.sha256(p) for p in self.storage.rglob("*") if p.is_file()}
        with patch.object(enrichment, "build_bundle", side_effect=AssertionError("dry-run must not render")):
            result = enrichment.enrich(self.source, self.storage, dry_run=True)
        after = {p.relative_to(self.storage): importer.sha256(p) for p in self.storage.rglob("*") if p.is_file()}
        self.assertEqual(result["status"], "dry_run")
        self.assertEqual(before, after)
        self.assertFalse((self.storage / "diagnostics").exists())
        missing = Path(self.temporary.name) / "not-created"
        with self.assertRaisesRegex(ValueError, "missing"):
            enrichment.enrich(self.source, missing, dry_run=True)
        self.assertFalse(missing.exists())

    def test_render_handles_all_zero_error_and_single_point(self):
        small = copy.deepcopy(self.data)
        for model in enrichment.MODELS:
            rows = [r for r in small["predictions"] if r["model"] == model]
            for r in rows:
                r["prediction"] = r["actual_rul"]
                r["signed_error"] = r["absolute_error"] = 0.
        for table in ("summary", "engine_metrics", "fold_metrics", "rul_bands"):
            for r in small[table]:
                for key in ("mae", "rmse", "equal_engine_mae", "near_failure_mae", "signed_error", "pooled_rmse"):
                    if r.get(key) is not None:
                        r[key] = 0.
        small["selected_engines"] = [1]
        # One point for the shown engine exercises the trajectory x-axis boundary.
        small["predictions"] = [r for r in small["predictions"] if r["engine_id"] != 1 or r["end_cycle"] == 70]
        enrichment.render_charts(small, Path(self.temporary.name) / "zero-charts")


if __name__ == "__main__":
    unittest.main()
