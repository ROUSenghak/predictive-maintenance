"""Explain archived FD001 results with PNGs and CSVs attached to existing runs.

No training, model deserialization, new runs, or changes to original scores.
Use --dry-run first. Run one enrichment process at a time per tracking store.
"""
import argparse
import csv
import hashlib
import json
import math
import platform
import re
import statistics
import tempfile
import textwrap
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path
from urllib.parse import quote, urlsplit

import import_mlflow_runs as importer

MODELS = importer.MODELS
VERSION = "1"
COLORS = {"history_30": "#2463A0", "history_50": "#B66A17", "history_70": "#657638"}
STYLES = {"history_30": "-", "history_50": "--", "history_70": ":"}
BANDS = ("0–30", ">30–60", ">60–90", ">90")
DEFINITIONS = {
    "population": "Matched engine/end_cycle pairs for history_30/50/70; no padding; no clipping.",
    "signed_error": "prediction - actual_rul (cycles); positive means too much predicted life.",
    "absolute_error": "abs(prediction - actual_rul), in cycles.",
    "mae": "Mean absolute error over prediction points; longer engine histories contribute more.",
    "equal_engine_mae": "Mean of the per-engine MAEs; each engine contributes equally.",
    "rmse": "Square root of mean squared error over prediction points, in cycles.",
    "near_failure_mae": "Point-weighted MAE where actual_rul <= 30; not a safety guarantee.",
    "rul_band": "Based on ACTUAL RUL: [0,30], (30,60], (60,90], (90,infinity).",
    "mae_delta": "Candidate engine MAE minus history_30 engine MAE; negative is better.",
    "tie": "Absolute MAE difference <= 1e-9 cycles, with no relative tolerance.",
    "missing": "Empty CSV cells / JSON null / N/A in charts; never substituted with zero.",
    "scope": "Historical development validation, not a fresh test or deployment claim.",
}


def canonical(value):
    return json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"


def digest_bytes(value):
    return hashlib.sha256(value).hexdigest()


def band_for(actual):
    return BANDS[0] if actual <= 30 else BANDS[1] if actual <= 60 else BANDS[2] if actual <= 90 else BANDS[3]


def aggregate(rows):
    """Pure descriptive arithmetic; empty subsets have no error estimate."""
    by_engine = defaultdict(list)
    for row in rows:
        by_engine[row["engine_id"]].append(row["absolute_error"])
    near = [r["absolute_error"] for r in rows if r["actual_rul"] <= 30]
    return {
        "predictions": len(rows), "engines": len(by_engine),
        "mae": statistics.fmean(r["absolute_error"] for r in rows) if rows else None,
        "rmse": math.sqrt(statistics.fmean(r["signed_error"] ** 2 for r in rows)) if rows else None,
        "equal_engine_mae": statistics.fmean(statistics.fmean(v) for v in by_engine.values()) if rows else None,
        "near_failure_mae": statistics.fmean(near) if near else None,
        "signed_error": statistics.fmean(r["signed_error"] for r in rows) if rows else None,
    }


def outcome(delta):
    return "tied" if abs(delta) <= 1e-9 else "improved" if delta < 0 else "worsened"


def prepare_data(study, engine_ids=None):
    """Build chart tables from predictions already checked by read_study()."""
    rows = []
    for raw in importer.read_csv(study["source"] / "predictions.csv"):
        if raw["model"] not in MODELS:
            continue
        row = {key: int(raw[key]) for key in ("engine_id", "end_cycle", "fold", "seed", "padded_cycles")}
        row.update(model=raw["model"], actual_rul=float(raw["actual_rul"]), prediction=float(raw["prediction"]))
        row["signed_error"] = row["prediction"] - row["actual_rul"]
        row["absolute_error"] = abs(row["signed_error"])
        row["rul_band"] = band_for(row["actual_rul"])
        rows.append(row)
    rows.sort(key=lambda r: (r["model"], r["engine_id"], r["end_cycle"]))
    engines, folds, bands, summaries = [], [], [], []
    for model in MODELS:
        part = [r for r in rows if r["model"] == model]
        for engine in sorted({r["engine_id"] for r in part}):
            subset = [r for r in part if r["engine_id"] == engine]
            engines.append(dict(model=model, engine_id=engine, fold=subset[0]["fold"], **aggregate(subset)))
        for fold in sorted({r["fold"] for r in part}):
            folds.append(dict(model=model, fold=fold, **aggregate([r for r in part if r["fold"] == fold])))
        for band in BANDS:
            bands.append(dict(model=model, rul_band=band, **aggregate([r for r in part if r["rul_band"] == band])))
        stats = aggregate(part)
        fold_rmse = [r["rmse"] for r in folds if r["model"] == model]
        metrics = {key: stats[key] for key in ("mae", "equal_engine_mae", "near_failure_mae")}
        metrics.update(pooled_rmse=stats["rmse"], mean_fold_rmse=statistics.fmean(fold_rmse),
                       sd_fold_rmse=statistics.stdev(fold_rmse))
        for key, value in metrics.items():
            if not math.isclose(value, study["candidates"][model]["metrics"][key], rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError(f"Diagnostics disagree with validated summary: {model}/{key}")
        summaries.append(dict(model=model, predictions=len(part), engines=stats["engines"], **metrics))
    reference = {r["engine_id"]: r for r in engines if r["model"] == "history_30"}
    differences = []
    for row in engines:
        if row["model"] == "history_30":
            continue
        base = reference[row["engine_id"]]["mae"]
        delta = row["mae"] - base
        differences.append(dict(candidate=row["model"], reference="history_30", engine_id=row["engine_id"],
                                fold=row["fold"], reference_mae=base, candidate_mae=row["mae"],
                                mae_delta=delta, outcome=outcome(delta)))
    ranked = sorted((r for r in engines if r["model"] == "history_50"), key=lambda r: (r["mae"], r["engine_id"]))
    if engine_ids is None:
        selected = list(dict.fromkeys(ranked[i]["engine_id"] for i in (0, (len(ranked) - 1) // 2, len(ranked) - 1)))
        selection = "Lowest, lower-middle-ranked, highest history_50 engine MAE; ties by engine ID; deduplicated."
    else:
        selected = list(dict.fromkeys(engine_ids))
        if not selected or set(selected) - set(reference):
            raise ValueError("Unknown or empty --engine-ids; choose IDs present in the matched predictions.")
        selection = "Explicitly selected engine IDs; not a representative sample."
    return dict(predictions=rows, summary=summaries, engine_metrics=engines, fold_metrics=folds,
                rul_bands=bands, engine_differences=differences, selected_engines=selected,
                selection=selection, endpoint_min=study["candidates"][MODELS[0]]["parameters"]["endpoint_min"])


def make_recipe(study, data):
    return {
        "diagnostics_version": VERSION, "source_manifest_sha256": study["manifest_sha256"],
        "generator_sha256": importer.sha256(Path(__file__)),
        "validator_sha256": importer.sha256(Path(importer.__file__)),
        "versions": {p: version(p) for p in ("mlflow", "matplotlib", "numpy", "pillow")},
        "python": platform.python_version(), "platform": platform.platform(),
        "selected_engines": data["selected_engines"], "selection": data["selection"],
        "definitions": DEFINITIONS,
    }


def get_client(storage, tracking_uri=None):
    from mlflow.tracking import MlflowClient

    if tracking_uri is None:
        database = Path(storage).resolve() / "mlflow.db"
        if not database.is_file():
            raise ValueError("Local tracking database is missing. Import the study before enriching it.")
        # Metadata reads must never bootstrap or migrate the existing SQLite store.
        tracking_uri = f"sqlite:///file:{quote(str(database), safe='/')}?mode=ro&uri=true"
    elif urlsplit(tracking_uri).scheme not in ("http", "https"):
        raise ValueError("--tracking-uri must be HTTP(S); use --storage for a local SQLite store.")
    return MlflowClient(tracking_uri=tracking_uri)


def search_all(client, experiment_id, filter_string):
    runs, token = [], None
    while True:
        page = client.search_runs([experiment_id], filter_string=filter_string, max_results=1000, page_token=token)
        runs.extend(page)
        token = page.token
        if not token:
            return runs


def resolve_targets(client, study, experiment_name, parent_run_id=None):
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None or experiment.lifecycle_stage != "active":
        raise ValueError("Active experiment not found. Import the study first; no runs were created.")
    if parent_run_id:
        if not re.fullmatch(r"[a-fA-F0-9]{32}", parent_run_id):
            raise ValueError("--parent-run-id must be a 32-character MLflow run ID.")
        parents = [client.get_run(parent_run_id)]
    else:
        parents = search_all(client, experiment.experiment_id,
                             f"tags.source_manifest_sha256 = '{study['manifest_sha256']}' "
                             f"AND tags.importer_version = '{importer.IMPORTER_VERSION}' "
                             "AND tags.import_kind = 'historical-study' AND attributes.status = 'FINISHED'")
    if len(parents) != 1:
        raise ValueError("Expected exactly one completed matching study; import it first or select --parent-run-id.")
    parent = parents[0]

    def check(run, kind):
        expected = {"source_manifest_sha256": study["manifest_sha256"],
                    "importer_version": importer.IMPORTER_VERSION, "import_kind": kind,
                    "source_git_commit": study["manifest"]["git_head"],
                    "source_training_sha256": study["manifest"]["training_sha256"]}
        if (run.info.experiment_id != experiment.experiment_id or run.info.status != "FINISHED"
                or run.info.lifecycle_stage != "active"
                or any(run.data.tags.get(k) != v for k, v in expected.items())):
            raise ValueError(f"Run does not match the completed archive: {run.info.run_id}")

    check(parent, "historical-study")
    children = search_all(client, experiment.experiment_id, f"tags.`mlflow.parentRunId` = '{parent.info.run_id}'")
    if len(children) != 3 or sorted(r.data.tags.get("mlflow.runName", "") for r in children) != sorted(MODELS):
        raise ValueError("Parent must have exactly one completed child for each history candidate.")
    targets = {"parent": parent}
    for child in children:
        check(child, "historical-candidate")
        model = child.data.tags["mlflow.runName"]
        candidate = study["candidates"][model]
        params = {k: v if isinstance(v, str) else json.dumps(v) for k, v in candidate["parameters"].items()}
        if any(child.data.params.get(k) != v for k, v in params.items()):
            raise ValueError(f"Candidate parameters differ from archive: {model}")
        if any(k not in child.data.metrics or not math.isclose(child.data.metrics[k], v, rel_tol=1e-9, abs_tol=1e-9)
               for k, v in candidate["metrics"].items()):
            raise ValueError(f"Candidate metrics differ from archive: {model}")
        targets[model] = child
    return targets


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def scope_text(data, model=None):
    row = next(r for r in data["summary"] if r["model"] == (model or MODELS[0]))
    return (f"FD001 | {row['predictions']:,} matched points per method | {row['engines']} engines | "
            f"end cycle >= {data['endpoint_min']} | historical validation")


def guide_text(data, role):
    return f"""START HERE — FD001 history diagnostics ({role})

{scope_text(data)}
These are saved validation predictions, not live predictions or fresh test results.
The candidate run summarizes multiple fitted validation-fold models, not one deployed model.
The PNGs are in charts/. Supporting CSVs are in tables/. Open them in MLflow's
Artifacts tab, not Model metrics. Compare the original candidate runs in Runs.

READ IN ORDER (all six views are on the parent study)
1. 01_compare_history.png: Compare three metrics. Lower is better, but the metric
   definitions differ. Why can 50 cycles lead on MAE while 70 leads on RMSE?
2. 02_engine_*.png: Follow actual life and predictions across engine cycles.
   Which method tracks the selected engine? The shown points begin at the common
   endpoint, not at its first operating cycle. No smoothing or clipping is used.
3. 03_predicted_actual.png: Each dot is an engine/cycle prediction. Above the
   diagonal means too much predicted life; below means too little. Points overlap.
4. 04_signed_errors.png: Residual means prediction minus actual. Zero is exact;
   positive means overprediction. Histograms use the same bins across methods.
5. 05_rul_bands.png: Compare error at different ACTUAL remaining lifetimes.
   n = prediction points, E = distinct engines. An empty band is N/A, not zero.
   These bands use known validation labels, not information available at prediction time.
6. 06_engine_comparison.png: One dot per engine. Below the diagonal means that
   engine improved compared with 30-cycle history. Averages can hide engines that worsen.

ENGINE EXAMPLES
Selected IDs: {', '.join(map(str, data['selected_engines']))}
Selection rule: {data['selection']}
Deliberately selected diagnostic cases, not a representative sample. Use the full
engine_metrics.csv and engine_differences.csv for the population-wide comparison.

GLOSSARY AND METRIC DEFINITIONS
Cycle: numbered operating cycle; not necessarily a day, hour, or second.
Endpoint: cycle where an input window ends and a prediction is made.
History/window: the preceding 30, 50, or 70 cycles, including the endpoint.
RUL: remaining useful life, measured in cycles until failure.
Fold: a validation group of engines excluded from that fold's model fitting.
Parameter: a recorded setting. Metric: a numerical score. Artifact: a saved file.
Provenance: the record of source data, code, settings, and transformations.
{chr(10).join(f'{k}: {v}' for k, v in DEFINITIONS.items())}
mean_fold_rmse: average of fold RMSEs (equal fold weights).
sd_fold_rmse: sample standard deviation of fold RMSEs, not prediction uncertainty.
All errors are cycles, not percentages. MAE is an average, not an error bound.

LIMITS
Repeated predictions from the same engine are not independent observations.
Descriptive score differences do not establish statistical superiority. This
package adds no confidence intervals or significance claims. The archive's
paired intervals cover only their stated comparisons and are separate evidence.
Overpredicting life is not itself a measured maintenance incident. The 30-cycle
near-failure boundary is an evaluation definition, not a certified safety limit.
No model selection, retraining, model loading, or production-readiness claim.

REPRODUCIBILITY
manifest.json records exact source/generator hashes, rendering versions,
selected engines, definitions, and SHA-256 hashes of this run's package files.
Blank numeric CSV cells mean unavailable. Predictions retain full precision;
chart labels round values for readability. Original scores and evidence are unchanged.
"""


def render_charts(data, root):
    """Use common domains/bins across candidates; never sample or clip predictions."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    by_model = {m: [r for r in data["predictions"] if r["model"] == m] for m in MODELS}
    all_values = [v for r in data["predictions"] for v in (r["actual_rul"], r["prediction"])]
    lo, hi = min(0, min(all_values)), max(0, max(all_values))
    margin = max(1, (hi - lo) * .04)
    parity_limits = (lo - margin, hi + margin)
    errors = [r["signed_error"] for r in data["predictions"]]
    lo, hi = min(0, min(errors)), max(0, max(errors))
    if lo == hi:
        lo, hi = -1, 1
    bins = np.linspace(lo, hi, 41)
    histogram_top = max(max(np.histogram([r["signed_error"] for r in by_model[m]], bins=bins)[0]) for m in MODELS)
    band_top = max([r["mae"] for r in data["rul_bands"] if r["mae"] is not None] + [1]) * 1.35

    def finish(fig, destination, title, note, model=None):
        narrow = fig.get_figwidth() < 8
        fig.suptitle(textwrap.fill(title, 42) if narrow else title,
                     x=.06, ha="left", fontsize=15 if narrow else 16, fontweight="bold", y=.98)
        scope = textwrap.fill(scope_text(data, model), 80) if narrow else scope_text(data, model)
        fig.text(.06, .88 if narrow else .90, scope, fontsize=9, color="#505050")
        fig.text(.06, .025, note, fontsize=9, color="#404040", va="bottom")
        for ax in fig.axes:
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(True, color="#E5E5E5", linewidth=.6)
            ax.set_axisbelow(True)
        fig.tight_layout(rect=(.02, .23 if narrow else .17, .99, .83 if narrow else .87), pad=1.4)
        destination.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(destination, dpi=150, facecolor="white", metadata={"Software": f"FD001 diagnostics v{VERSION}"})
        plt.close(fig)

    def candidate_axes(models):
        return plt.subplots(1, len(models), figsize=(6.8, 7.5) if len(models) == 1 else (15, 6), squeeze=False)

    def parity(ax, model):
        rows = by_model[model]
        ax.scatter([r["actual_rul"] for r in rows], [r["prediction"] for r in rows],
                   color=COLORS[model], s=7, alpha=.25, edgecolors="none")
        ax.plot(parity_limits, parity_limits, color="#333333", linestyle="--", linewidth=1, label="Exact prediction")
        ax.set(xlim=parity_limits, ylim=parity_limits, xlabel="Actual RUL (cycles)",
               ylabel="Predicted RUL (cycles)", title=model)
        ax.set_aspect("equal", adjustable="box")
        ax.legend(loc="upper left", fontsize=9)

    def residual(ax, model):
        ax.hist([r["signed_error"] for r in by_model[model]], bins=bins, color=COLORS[model],
                edgecolor="white", linewidth=.35)
        ax.axvline(0, color="#333333", linestyle="--", linewidth=1)
        ax.set(xlim=(bins[0], bins[-1]), ylim=(0, max(1, histogram_top) * 1.12),
               xlabel="Predicted minus actual RUL (cycles)", ylabel="Prediction points", title=model)

    def stages(ax, model):
        rows = [r for r in data["rul_bands"] if r["model"] == model]
        for i, row in enumerate(rows):
            value = row["mae"]
            if value is not None:
                ax.bar(i, value, color=COLORS[model], width=.7)
            ax.text(i, (value or 0) + band_top * .025, "N/A" if value is None else f"{value:.2f}",
                    ha="center", fontsize=10)
        ax.set_xticks(range(4), [f"{r['rul_band']}\nn={r['predictions']:,}\nE={r['engines']}" for r in rows])
        ax.set(ylim=(0, band_top), xlabel="Actual RUL band (cycles)", ylabel="MAE (cycles)", title=model)

    settings = {"font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 12,
                "axes.labelsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10,
                "text.color": "#252525", "axes.labelcolor": "#252525"}
    with plt.rc_context(settings):
        fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))
        metrics = (("equal_engine_mae", "Equal-engine MAE (primary)"),
                   ("pooled_rmse", "Pooled RMSE"), ("near_failure_mae", "Near-failure MAE"))
        top = max(r[k] for r in data["summary"] for k, _ in metrics) * 1.22
        for ax, (key, title) in zip(axes, metrics):
            values = [r[key] for r in data["summary"]]
            bars = ax.barh(MODELS, values, color=[COLORS[m] for m in MODELS])
            ax.bar_label(bars, fmt="%.2f", padding=5)
            ax.invert_yaxis()
            ax.set(xlim=(0, max(1, top)), xlabel="Error (cycles; lower is better)", title=title)
        finish(fig, root / "parent/charts/01_compare_history.png", "Compare the three history lengths",
               "Same horizontal scale. Equal-engine MAE weights engines equally; RMSE emphasizes large errors.\n"
               "Near-failure MAE uses actual RUL <= 30. Descriptive differences are not significance tests.")

        ranked = sorted((r for r in data["engine_metrics"] if r["model"] == "history_50"),
                        key=lambda r: (r["mae"], r["engine_id"]))
        ranks = {r["engine_id"]: i + 1 for i, r in enumerate(ranked)}
        for engine in data["selected_engines"]:
            fig, ax = plt.subplots(figsize=(12, 6))
            actual = [r for r in by_model["history_30"] if r["engine_id"] == engine]
            ax.plot([r["end_cycle"] for r in actual], [r["actual_rul"] for r in actual],
                    color="#252525", linewidth=2, label="Actual RUL")
            for model in MODELS:
                subset = [r for r in by_model[model] if r["engine_id"] == engine]
                ax.plot([r["end_cycle"] for r in subset], [r["prediction"] for r in subset],
                        color=COLORS[model], linestyle=STYLES[model], linewidth=1.4, label=model)
            first, last = actual[0]["end_cycle"], actual[-1]["end_cycle"]
            ax.set(xlabel="Prediction endpoint (engine cycle)", ylabel="Remaining life (cycles)")
            ticks = sorted(set([first, last] + [int(t) for t in ax.get_xticks() if first < t < last]))
            ax.set_xticks(ticks)
            ax.set_xlim(first - .5 if first == last else first, last + .5 if first == last else last)
            ax.axhline(0, color="#999999", linewidth=.6)
            ax.legend(ncol=4, loc="upper right", fontsize=10)
            finish(fig, root / f"parent/charts/02_engine_{engine:03d}.png",
                   f"Engine {engine}: predictions over time (validation fold {actual[0]['fold']})",
                   f"{len(actual):,} points for this engine; history_50 engine-MAE rank {ranks[engine]}/{len(ranked)}. "
                   "Selected diagnostic example, not representative.\n"
                   "All curves use the same endpoints; no smoothing or clipping. See START_HERE.txt for the selection rule.")

        families = (
            ("03_predicted_actual", "Predicted versus actual remaining life", parity,
             "Every saved point is plotted; dots can overlap. Above the diagonal = too much predicted life.\n"
             "Identical x/y domains across methods. Negative predictions, if present, are retained."),
            ("04_signed_errors", "Understand error direction", residual,
             "Residual = predicted minus actual RUL. Positive = too much predicted life; negative = too little.\n"
             "Common bin edges and count scale across methods. Zero denotes an exact prediction."),
            ("05_rul_bands", "Errors at different remaining lifetimes", stages,
             "n = prediction points; E = distinct engines. MAE weights prediction points equally.\n"
             "Bands use ACTUAL RUL. Empty bands are N/A, not zero; the 30-cycle boundary is not a safety threshold."),
        )
        for filename, title, draw, note in families:
            fig, axes = candidate_axes(MODELS)
            for ax, model in zip(axes[0], MODELS):
                draw(ax, model)
            finish(fig, root / f"parent/charts/{filename}.png", title, note)
            for model in MODELS:
                fig, axes = candidate_axes([model])
                draw(axes[0, 0], model)
                # Narrow figures need shorter caption lines than the comparison figure.
                wrapped = "\n".join(textwrap.fill(line, 65) for line in note.splitlines())
                finish(fig, root / model / "charts" / f"{filename}.png", title, wrapped, model)

        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        engine_top = max([r["mae"] for r in data["engine_metrics"]] + [1]) * 1.08
        for ax, model in zip(axes, MODELS[1:]):
            subset = [r for r in data["engine_differences"] if r["candidate"] == model]
            ax.scatter([r["reference_mae"] for r in subset], [r["candidate_mae"] for r in subset],
                       color=COLORS[model], s=28, alpha=.7, marker="o" if model == "history_50" else "^")
            ax.plot([0, engine_top], [0, engine_top], color="#333333", linestyle="--", linewidth=1)
            counts = {key: sum(r["outcome"] == key for r in subset) for key in ("improved", "tied", "worsened")}
            ax.set(xlim=(0, engine_top), ylim=(0, engine_top), xlabel="history_30 engine MAE (cycles)",
                   ylabel=f"{model} engine MAE (cycles)",
                   title=f"{model} versus history_30\n{counts['improved']} improved / {counts['tied']} tied / {counts['worsened']} worsened")
            ax.set_aspect("equal", adjustable="box")
        finish(fig, root / "parent/charts/06_engine_comparison.png", "Does more history help each engine?",
               "One dot per engine; below the equality line = lower error with longer history.\n"
               "Identical axes. Ties use a 1e-9 cycle tolerance. See engine_differences.csv for exact IDs and differences.")


def build_bundle(study, data, recipe, root):
    """Materialize a complete local package before any tracking writes."""
    render_charts(data, root)
    tables = ("summary", "predictions", "engine_metrics", "fold_metrics", "rul_bands", "engine_differences")
    for role in ("parent", *MODELS):
        folder = root / role
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "START_HERE.txt").write_text(guide_text(data, role), encoding="utf-8")
        for table in tables:
            rows = data[table]
            if role != "parent":
                rows = [r for r in rows if r.get("model", r.get("candidate")) == role]
            if rows:
                write_csv(folder / "tables" / f"{table}.csv", rows)
        provenance = folder / "provenance"
        provenance.mkdir()
        for source in (Path(__file__), Path(importer.__file__), study["source"] / "manifest.json"):
            (provenance / source.name).write_bytes(source.read_bytes())
    manifests = {}
    for role in ("parent", *MODELS):
        folder = root / role
        files = {p.relative_to(folder).as_posix(): importer.sha256(p)
                 for p in sorted(folder.rglob("*")) if p.is_file()}
        manifests[role] = dict(recipe=recipe, role=role, scope=scope_text(data), files_sha256=files)
        (folder / "manifest.json").write_text(canonical(manifests[role]), encoding="utf-8")
    return manifests


def remote_files(client, run_id, path):
    """Listing failure is an error, never silently treated as an empty directory."""
    result = set()
    for item in client.list_artifacts(run_id, path):
        if item.is_dir:
            result.update(remote_files(client, run_id, item.path))
        else:
            result.add(item.path)
    return result


def verify_remote(client, run_id, namespace, manifest):
    expected = {f"{namespace}/{p}": h for p, h in manifest["files_sha256"].items()}
    expected[f"{namespace}/manifest.json"] = digest_bytes(canonical(manifest).encode())
    available = remote_files(client, run_id, namespace)
    if set(expected) != available:
        return False
    with tempfile.TemporaryDirectory(prefix="fd001-verify-") as temp:
        for path, sha in expected.items():
            downloaded = Path(client.download_artifacts(run_id, path, temp))
            if importer.sha256(downloaded) != sha:
                return False
    return True


def upload_bundle(client, targets, root, manifests, bundle_id):
    """Append only artifacts and namespaced tags; do not touch run status or scores."""
    namespace = f"diagnostics/v{VERSION}/{bundle_id}"
    status_key = f"diagnostics.v{VERSION}.{bundle_id}.status"
    parent_id = targets["parent"].info.run_id
    if all(verify_remote(client, run.info.run_id, namespace, manifests[role]) for role, run in targets.items()):
        if all(client.get_run(run.info.run_id).data.tags.get(status_key) == "complete" for run in targets.values()):
            return "already_enriched", namespace
    try:
        client.set_tag(parent_id, status_key, "uploading")
        for role, run in targets.items():
            run_id = run.info.run_id
            client.set_tag(run_id, status_key, "uploading")
            for path in sorted((root / role).rglob("*")):
                if path.is_file():
                    relative = path.relative_to(root / role)
                    directory = (Path(namespace) / relative.parent).as_posix()
                    client.log_artifact(run_id, str(path), artifact_path=directory)
        # Commit completion markers only after the entire four-run bundle verifies.
        for role, run in targets.items():
            if not verify_remote(client, run.info.run_id, namespace, manifests[role]):
                raise ValueError(f"Uploaded artifact verification failed: {role}")
        for role in (*MODELS, "parent"):
            run_id = targets[role].info.run_id
            client.set_tag(run_id, "diagnostics.latest_path", namespace)
            client.set_tag(run_id, status_key, "complete")
    except BaseException:
        for run in targets.values():
            try:
                client.set_tag(run.info.run_id, status_key, "failed")
            except Exception:
                pass
        raise
    return "enriched", namespace


def enrich(source, storage, experiment="fd001-history-comparison", tracking_uri=None,
           parent_run_id=None, engine_ids=None, dry_run=False):
    study = importer.read_study(source)
    data = prepare_data(study, engine_ids)
    recipe = make_recipe(study, data)
    bundle_id = digest_bytes(canonical(recipe).encode())[:20]
    client = get_client(storage, tracking_uri)
    targets = resolve_targets(client, study, experiment, parent_run_id)
    result = {"bundle_id": bundle_id, "selected_engines": data["selected_engines"],
              "artifact_path": f"diagnostics/v{VERSION}/{bundle_id}",
              "runs": {role: run.info.run_id for role, run in targets.items()},
              "experiment_id": targets["parent"].info.experiment_id}
    if dry_run:
        return {**result, "status": "dry_run", "outputs": "6 chart families, candidate charts, CSV tables, START_HERE.txt, manifests"}
    staging = Path(storage).resolve() / "diagnostics"
    if staging.is_relative_to(study["source"]):
        raise ValueError("Staging storage must be outside the source archive.")
    staging.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"{bundle_id}-", dir=staging) as temp:
        root = Path(temp)
        manifests = build_bundle(study, data, recipe, root)
        # Revalidate before attaching, in case the archive changed during rendering.
        if importer.read_study(source)["manifest_sha256"] != study["manifest_sha256"]:
            raise ValueError("Source changed during rendering; no artifacts were attached.")
        if tracking_uri is None:
            from mlflow.tracking import MlflowClient
            client = MlflowClient(tracking_uri=f"sqlite:///{Path(storage).resolve() / 'mlflow.db'}")
        targets = resolve_targets(client, study, experiment, parent_run_id)
        if {role: run.info.run_id for role, run in targets.items()} != result["runs"]:
            raise ValueError("Target runs changed during rendering; select --parent-run-id and retry.")
        status, namespace = upload_bundle(client, targets, root, manifests, bundle_id)
    return {**result, "status": status, "artifact_path": namespace}


def parse_engine_ids(value):
    try:
        ids = [int(v) for v in value.split(",")]
        if not ids or any(v <= 0 for v in ids):
            raise ValueError
        return ids
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use positive engine IDs separated by commas, e.g. 1,20,50") from error


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=importer.ROOT / "artifacts/hgb-improvements-v1")
    parser.add_argument("--storage", type=Path, default=importer.ROOT / ".mlflow-local")
    parser.add_argument("--experiment", default="fd001-history-comparison")
    parser.add_argument("--tracking-uri", help="Existing HTTP(S) tracking server; default: existing local SQLite store.")
    parser.add_argument("--parent-run-id", help="Select one matching completed historical parent when ambiguous.")
    parser.add_argument("--engine-ids", type=parse_engine_ids, help="Trajectory engines, e.g. 1,20,50; default: low/middle/high error.")
    parser.add_argument("--dry-run", action="store_true", help="Validate source and run associations; no rendering or tracking writes.")
    args = parser.parse_args(argv)
    try:
        result = enrich(args.source, args.storage, args.experiment, args.tracking_uri,
                        args.parent_run_id, args.engine_ids, args.dry_run)
    except (ValueError, FileNotFoundError) as error:
        parser.exit(2, f"Diagnostics not attached: {error}\n")
    print(json.dumps(result, indent=2))
    base = args.tracking_uri.rstrip("/") if args.tracking_uri else "http://localhost:5001"
    print("Open these runs in a separate browser, then choose Artifacts:")
    for role, run_id in result["runs"].items():
        print(f"  {role}: {base}/#/experiments/{result['experiment_id']}/runs/{run_id}")
        print(f"    {result['artifact_path']}/START_HERE.txt")
    if args.dry_run:
        print("Preview only: these diagnostic artifacts have not been written by this command.")


if __name__ == "__main__":
    main()
