"""Build Notebook 13 from a completed run; never fit or modify archived results."""
from pathlib import Path
from textwrap import dedent
import json
import nbformat as nbf
import pandas as pd
from fd001.data import project_root

ROOT = project_root()
OUT = ROOT / "artifacts/hgb-improvements-v1"
manifest = json.loads((OUT / "manifest.json").read_text())
if manifest["status"] != "complete":
    raise RuntimeError("Finish the experiment before constructing its narrative.")
pooled = pd.read_csv(OUT / "pooled_metrics.csv").set_index("model")
pairs = pd.read_csv(OUT / "paired_intervals.csv").set_index("candidate")
stages = pd.read_csv(OUT / "stage_metrics.csv")
diagnostics = pd.read_csv(OUT / "fit_diagnostics.csv")
candidates = pd.read_csv(OUT / "inner_candidates.csv")
selected = pd.read_csv(OUT / "selected_configurations.csv")
native_names = ["baseline", "age", "tuned", "age_tuned_selection"]
history_names = ["history_30", "history_50", "history_70", "history_selection"]
labels = {"baseline": "Original HGB", "age": "Add age",
          "tuned": "Nested tuning", "age_tuned_selection": "Nested age + tuning",
          "history_30": "30 cycles", "history_50": "50 cycles", "history_70": "70 cycles",
          "history_selection": "Nested length selection"}
best = pooled.loc[native_names].equal_engine_mae.idxmin()
baseline = pooled.loc["baseline"]
best_row = pooled.loc[best]
gain = baseline.equal_engine_mae - best_row.equal_engine_mae
summary_lines = []
for name in native_names[1:]:
    row = pooled.loc[name]
    change = row.equal_engine_mae - baseline.equal_engine_mae
    summary_lines.append(
        f"- **{labels[name]}:** equal-engine MAE {row.equal_engine_mae:.2f} cycles "
        f"({change:+.2f} versus original); pooled RMSE {row.rmse:.2f}; "
        f"near-failure MAE {row.near_failure_mae:.2f}.")
history_best = pooled.loc[history_names[:3]].equal_engine_mae.idxmin()
history_reference = pooled.loc["history_30"]
history_winner = pooled.loc[history_best]
history_gain = history_reference.equal_engine_mae-history_winner.equal_engine_mae
native_verdict = (
    "Age and nested tuning did **not improve the primary metric** on the original population."
    if best == "baseline" else
    f"The best observed native-window procedure is **{labels[best]}**, improving primary error by {gain:.2f} cycles."
)
cells = []


def md(source):
    cells.append(nbf.v4.new_markdown_cell(dedent(source).strip()))


def code(source):
    cells.append(nbf.v4.new_code_cell(dedent(source).strip()))


md(f"""# 13 — Can age, tuning, and longer history improve HGB?
NASA C-MAPSS FD001 · nested engine-level development experiments · uncapped RUL

## tl;dr
**Longer history provides an observed gain.** On matching training/evaluation
endpoints, **{labels[history_best]}** lowers equal-engine MAE from
**{history_reference.equal_engine_mae:.2f} to {history_winner.equal_engine_mae:.2f} cycles**
({100*history_gain/history_reference.equal_engine_mae:.1f}% lower) and pooled RMSE from
**{history_reference.rmse:.2f} to {history_winner.rmse:.2f} cycles**.
{native_verdict}

The original means-and-slopes HGB was reproduced across all five folds. Its
equal-engine MAE is **{baseline.equal_engine_mae:.2f} cycles**, pooled MAE
**{baseline.mae:.2f}**, pooled RMSE **{baseline.rmse:.2f}**, and near-failure MAE
**{baseline.near_failure_mae:.2f}** on 17,731 eligible windows from 100 engines.

{chr(10).join(summary_lines)}

These are observed development comparisons, not proof of improvement on an
untouched test set. Conditional paired intervals and fitting diagnostics below
qualify the findings.

History length is evaluated separately on **13,731 matched endpoints at cycle ≥70**,
with identical training endpoints across lengths. The best observed fixed length is
**{labels[history_best]}**. Its scores must be compared with the matched 30-cycle
reference, not with the full-window baseline above.
""")
md(r"""
## Context & Methods
### Research questions and relationship to earlier notebooks
[Notebook 12](12_error_analysis.ipynb) found that the selected HGB overestimates
intermediate RUL and substantially underestimates the longest RUL. Notebooks 01–11
established preprocessing, representations, model comparisons, engine folds, and
the frozen official evaluation. The present experiments test three proposed changes
and explicitly examine underfitting and overfitting.

| Experiment | Changed factor | Controls and evaluation population |
|---|---|---|
| Age ablation | Append observed endpoint cycle to means/slopes | Fixed HGB, 30-cycle history, endpoints ≥30 |
| Hyperparameter tuning | Eight profiles × four iteration counts | No age, 30-cycle history, endpoints ≥30 |
| Age + tuning selection | Joint choice of age inclusion and hyperparameters | Same 30-cycle population; all choices made inside each outer training fold |
| History ablation | 30-, 50-, or 70-cycle means/slopes | Fixed HGB; both training and evaluation restricted to endpoints ≥70 |
| Length selection | Choose among the three fixed-setting histories | Inner engine validation on the common ≥70 population |

The outer folds are the **same archived five folds**, each with 80 training and
20 held-out engines. Within each outer training fleet, three newly fixed inner
engine folds select configurations. Every transformation is fitted only on that
inner training fleet, then rebuilt from the 80 outer training engines for the final
outer fit. Inner validation scores are pooled with engine counts as weights, so
the 27/27/26 inner engine split does not change the equal-engine estimand.

**Predeclared selection:** minimize inner equal-engine MAE among candidates whose
inner near-failure MAE is no more than **0.5 cycles worse** than the corresponding
original 30-cycle, no-age HGB. This is an engineering guardrail, not an industrial
safety threshold. The original configuration is included, ensuring a feasible
fallback. Exact ties favor fewer leaves × iterations, then deterministic ordering.
The joint age/tuning procedure may omit age in a fold. Each selected configuration
is written to disk before that fold's outer predictions are calculated.

### Underfitting and overfitting controls
- Check 50, 100, 200, and 400 boosting iterations with training and inner validation
  errors retained at each point. A falling training error accompanied by worsening
  validation error warns of overfitting; improvement in both suggests inadequate
  fitting at the earlier iteration count.
- Vary learning rate, leaf count, minimum leaf size, and L2 regularization within a
  fixed, bounded search. Disable automatic row-level early stopping.
- Extend boosting with warm start only within the same training partition;
  final outer models are fitted afresh at the selected iteration count.
- Inspect training-to-outer-validation gaps, held-out fold consistency, and stage
  errors. A gap alone cannot distinguish overfitting from noise, limited signal,
  or differences between engine populations.

### Key assumptions and limitations
Targets remain uncapped and predictions unclipped. Age is observed cycle count,
not lifetime or life fraction. Actual RUL defines retrospective reporting groups,
never predictor inputs. Adjacent windows are dependent. Equal-engine MAE is the
primary metric; pooled MAE/RMSE give each window equal weight. Positive signed bias
means overestimation.

These development engines have already influenced modeling decisions. Nested
selection prevents direct outer-fold tuning in this run but does not erase earlier
development reuse. Bootstrap intervals below condition on these fitted folds and
omit retraining and selection uncertainty. No multiplicity adjustment is made.
Official labels are not loaded; the frozen model, app, and prior results are preserved.
This finite search does not establish globally optimal hyperparameters. History
length is controlled separately; a joint age × length × hyperparameter search was
not performed.
""")
md(r"""
### Reproduce the experiment or inspect its saved results
Use the project's pinned environment and editable `fd001` package. To repeat the
training procedure, supply a **new** output directory:

```sh
.venv/bin/python scripts/run_hgb_improvements.py \
  --config configs/hgb_improvements.json \
  --out artifacts/repeat-hgb-improvements
```

The runner refuses to overwrite a directory. This notebook reads
`artifacts/hgb-improvements-v1` and executes its checks, tables, and figures without
retraining. All configuration profiles, fold assignments, learning curves,
selected settings, models, preprocessing records, and OOF predictions are saved.
""")
code(r"""
from pathlib import Path
import json
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
from fd001.data import project_root, load_training
from fd001.artifacts import sha256
from fd001.evaluation import metrics
from fd001.improvements import choose_candidate

ROOT = project_root()
RUN = ROOT / "artifacts/hgb-improvements-v1"
LABELS = {"baseline": "Original HGB", "age": "Add age", "tuned": "Nested tuning",
          "age_tuned_selection": "Nested age + tuning", "history_30": "30 cycles",
          "history_50": "50 cycles", "history_70": "70 cycles",
          "history_selection": "Nested length selection"}
NATIVE = ["baseline", "age", "tuned", "age_tuned_selection"]
HISTORY = ["history_30", "history_50", "history_70", "history_selection"]
STAGES = ["0–30", "31–100", ">100"]
BLUE, ORANGE, INK = "#28689A", "#B35A16", "#333333"
plt.rcParams.update({"figure.dpi": 120, "font.size": 11, "axes.titlesize": 13,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.axisbelow": True})
""")
md("## Data\n### Verify the archived run and load its outputs")
code(r"""
manifest = json.loads((RUN / "manifest.json").read_text())
assert manifest["status"] == "complete" and manifest["official_test_read"] is False
for relative, expected_hash in manifest["artifacts_sha256"].items():
    assert sha256(RUN / relative) == expected_hash, relative
config = json.loads((RUN / "config.json").read_text())
assert sha256(RUN / "config.json") == manifest["config_sha256"]
for relative, expected_hash in json.loads((RUN / "source_hashes.json").read_text()).items():
    assert sha256(ROOT / relative) == expected_hash, relative
assert sha256(ROOT / "data/raw/cmapss_data/train_FD001.txt") == manifest["training_sha256"]
predictions = pd.read_csv(RUN / "predictions.csv")
pooled = pd.read_csv(RUN / "pooled_metrics.csv").set_index("model")
stage_metrics = pd.read_csv(RUN / "stage_metrics.csv")
fold_metrics = pd.read_csv(RUN / "fold_metrics.csv")
paired = pd.read_csv(RUN / "paired_intervals.csv").set_index("candidate")
fit_diagnostics = pd.read_csv(RUN / "fit_diagnostics.csv")
curves = pd.read_csv(RUN / "inner_learning_curves.csv")
candidates = pd.read_csv(RUN / "inner_candidates.csv")
selected = pd.read_csv(RUN / "selected_configurations.csv")
outer_folds = json.loads((RUN / "folds.json").read_text())
inner_folds = json.loads((RUN / "inner_folds.json").read_text())
preprocessing = json.loads((RUN / "preprocessing.json").read_text())
print(f"Complete run: {manifest['completed_utc']} | {manifest['elapsed_seconds']:.1f} seconds")
print("Runtime:", manifest["environment"]["python"], manifest["environment"]["packages"])
display(pd.DataFrame(config["profiles"]).set_index("name"))
print("Iterations per profile:", config["iterations"])
""")
md(r"""
### Independently check populations, labels, selection, and arithmetic
The following checks use only the raw training fleet. They reconstruct endpoint
eligibility, test all nested partition boundaries, verify preprocessing memberships,
recompute selection, and compare scalar error sums against every pooled metric.
The baseline reproduction is checked against the saved predictions from Notebook 08.
""")
code(r"""
raw = load_training(ROOT)
outer_map = {fold["fold"]: fold for fold in outer_folds}
inner_map = {(split["fold"], split["inner_fold"]): split for split in inner_folds}
for outer in outer_folds:
    assert set(outer["outer_train"]).isdisjoint(outer["outer_valid"])
    inner = [s for s in inner_folds if s["fold"] == outer["fold"]]
    assert sorted(e for s in inner for e in s["valid"]) == sorted(outer["outer_train"])
    for split in inner:
        assert set(split["train"]).isdisjoint(split["valid"])
        assert set(split["train"]) | set(split["valid"]) == set(outer["outer_train"])
for record in preprocessing:
    allowed = (outer_map[record["fold"]]["outer_train"] if record["inner_fold"] == 0
               else inner_map[(record["fold"], record["inner_fold"])]["train"])
    assert sorted(record["fit_engines"]) == sorted(allowed)
    assert record["fit_rows"] == int(raw.engine_id.isin(allowed).sum())
assert not predictions.duplicated(["model", "engine_id", "end_cycle"]).any()
for name, group in predictions.groupby("model"):
    endpoint = 30 if name in NATIVE else 70
    expected = raw.loc[raw.cycle.ge(endpoint), ["engine_id", "cycle", "actual_rul"]]
    observed = group.sort_values(["engine_id", "end_cycle"])
    np.testing.assert_array_equal(observed[["engine_id", "end_cycle", "actual_rul"]], expected)
    assert group.groupby("engine_id").fold.nunique().eq(1).all()
    for fold, part in group.groupby("fold"):
        assert set(part.engine_id) == set(outer_map[fold]["outer_valid"])
    residuals = [float(p)-float(y) for p, y in zip(group.prediction, group.actual_rul)]
    scalar = [math.fsum(abs(e) for e in residuals)/len(residuals),
              math.sqrt(math.fsum(e*e for e in residuals)/len(residuals)),
              math.fsum(residuals)/len(residuals)]
    np.testing.assert_allclose(scalar, pooled.loc[name, ["mae", "rmse", "signed_error"]].to_numpy(float),
                               rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(metrics(group)["equal_engine_mae"], pooled.loc[name, "equal_engine_mae"],
                               rtol=1e-12, atol=1e-12)
    masks = [group.actual_rul.le(30), group.actual_rul.between(31, 100), group.actual_rul.gt(100)]
    assert sum(mask.sum() for mask in masks) == len(group)
    for stage, mask in zip(STAGES, masks):
        saved = stage_metrics.loc[stage_metrics.model.eq(name) & stage_metrics.stage.eq(stage)].iloc[0]
        checked = metrics(group.loc[mask])
        np.testing.assert_allclose([checked[k] for k in ["mae", "rmse", "signed_error"]],
                                   saved[["mae", "rmse", "signed_error"]].to_numpy(float), rtol=1e-12, atol=1e-12)

for row in selected.itertuples():
    table = candidates.loc[candidates.fold.eq(row.fold)]
    if row.procedure == "history_selection":
        table = table.loc[table.panel.eq("common70")]
        reference = table.loc[table.length.eq(30)].iloc[0]
    else:
        table = table.loc[table.panel.eq("native30")]
        reference = table.loc[~table.age & table.profile.eq("baseline") & table.iterations.eq(200)].iloc[0]
        if row.procedure == "tuned":
            table = table.loc[~table.age]
    result = choose_candidate(table, reference, config["selection"]["near_failure_mae_allowance_cycles"])
    for field in ["profile", "iterations", "length", "age"]:
        assert result[field] == getattr(row, field)

archived = pd.read_csv(ROOT / "artifacts/temporal/predictions.csv")
archived = archived.loc[archived.model.eq("mean_slope")].sort_values(["engine_id", "end_cycle"])
repeated = predictions.loc[predictions.model.eq("baseline")].sort_values(["engine_id", "end_cycle"])
np.testing.assert_allclose(repeated.prediction, archived.prediction, rtol=0, atol=1e-10)
print("Passed: hashes, nested engine isolation, preprocessing membership, OOF alignment, selection, stage/pooled metrics, and baseline reproduction.")
""")
md(r"""
## Results
### Age and tuning on the original evaluation population
All four procedures use the same 17,731 endpoints and 100 engines. Training remains
window-weighted squared error, while selection and the primary comparison use
equal-engine MAE. Negative deltas indicate lower error than the original HGB.
""")
code(r"""
native_scores = pooled.loc[NATIVE, ["windows", "engines", "equal_engine_mae", "mae", "rmse",
                                   "near_failure_mae", "signed_error"]].copy()
native_scores["primary_delta"] = native_scores.equal_engine_mae - pooled.loc["baseline", "equal_engine_mae"]
display(native_scores.rename(index=LABELS).round(3))
fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
for ax, column, title in zip(axes, ["equal_engine_mae", "rmse"], ["Equal-engine MAE (primary)", "Pooled RMSE"]):
    values = native_scores[column]
    bars = ax.bar(np.arange(4), values, color=[INK, BLUE, BLUE, BLUE])
    ax.bar_label(bars, labels=[f"{value:.2f}" for value in values], padding=4)
    ax.set_xticks(np.arange(4), ["Original\nHGB", "Add\nage", "Nested\ntuning", "Nested age\n+ tuning"])
    ax.set(title=title, ylabel="Error (cycles)", ylim=(0, values.max()*1.17))
    ax.grid(axis="y", alpha=.18)
fig.suptitle("Age and tuning · same 17,731 out-of-fold development windows")
plt.show()
""")
md("### Paired engine comparisons and fold consistency")
code(r"""
comparison_columns = ["reference", "engine_mae_delta", "ci_lower", "ci_upper", "engines_improved", "engines"]
display(paired[comparison_columns].rename(index=LABELS).round(3))
fold_view = fold_metrics.pivot(index="fold", columns="model", values="equal_engine_mae")
native_deltas = fold_view[NATIVE[1:]].subtract(fold_view.baseline, axis=0)
display(native_deltas.rename(columns=LABELS).round(3).style.set_caption("Outer-fold equal-engine MAE change versus original"))

fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
order = NATIVE[1:] + HISTORY[1:]
for position, name in enumerate(order):
    row = paired.loc[name]
    ax.plot([row.ci_lower, row.ci_upper], [position, position], color=BLUE, linewidth=2)
    ax.scatter(row.engine_mae_delta, position, color=BLUE, s=40)
ax.axvline(0, color=INK, linestyle="--", linewidth=1.3)
ax.set_yticks(range(len(order)), [LABELS[name] for name in order])
ax.invert_yaxis()
ax.set(xlabel="Candidate − matching reference: equal-engine MAE (cycles)",
       title="Paired differences with conditional 95% engine-bootstrap intervals")
ax.grid(axis="x", alpha=.18)
plt.show()
""")
md(r"""
The paired bootstrap resamples engines within fitted outer folds, using 10,000 draws.
The history procedures use `history_30` as their reference; the other procedures
use `baseline`. These conditional intervals omit refitting, split-choice, and search
uncertainty. A lower point estimate with an interval crossing zero is suggestive
rather than conclusive. Improvements across engines need not occur in every fold.
""")
md(r"""
### History length on matching training and evaluation endpoints
All lengths are trained and evaluated using endpoints at cycle ≥70. A 30-cycle
window uses cycles `t−29…t`, while a 70-cycle window uses `t−69…t`. Both end at the
same observed cycle and predict the same target. All 100 engines remain included.
This removes 4,000 earlier endpoints relative to the original population, so raw
scores across the two panels do not measure an improvement.
""")
code(r"""
history_scores = pooled.loc[HISTORY, ["windows", "engines", "equal_engine_mae", "mae", "rmse",
                                     "near_failure_mae", "signed_error"]].copy()
history_scores["primary_delta"] = history_scores.equal_engine_mae - pooled.loc["history_30", "equal_engine_mae"]
display(history_scores.rename(index=LABELS).round(3))
fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
for ax, column, title in zip(axes, ["equal_engine_mae", "rmse"], ["Equal-engine MAE", "Pooled RMSE"]):
    values = history_scores[column]
    bars = ax.bar(np.arange(4), values, color=[INK, BLUE, BLUE, ORANGE])
    ax.bar_label(bars, labels=[f"{value:.2f}" for value in values], padding=4)
    ax.set_xticks(np.arange(4), ["30 cycles", "50 cycles", "70 cycles", "Nested length\nselection"])
    ax.set(title=title, ylabel="Error (cycles)", ylim=(0, values.max()*1.18))
    ax.grid(axis="y", alpha=.18)
fig.suptitle("History length · matching training examples and 13,731 OOF endpoints")
plt.show()
""")
md(r"""
### Which settings were selected inside each outer fold?
Each row below was chosen from inner validation scores before the corresponding
outer evaluation. Different settings across folds reflect selection instability
in a small fleet; no single setting is retrospectively chosen from outer scores.
""")
code(r"""
selection_columns = ["fold", "procedure", "age", "length", "profile", "iterations",
                     "valid_equal_engine_mae", "valid_near_failure_mae", "eligible_candidates"]
display(selected[selection_columns].round(3))
""")
md(r"""
### Underfitting and overfitting: training versus inner validation curves
These curves are descriptive means across the five outer-fold searches. Each point
aggregates its three inner engine folds; training engines are reused across inner
fits. The curves use the original 30-cycle representation **without age**, keeping
input information fixed while fitting complexity changes. They are tuning
diagnostics, not independent performance estimates. All corresponding age curves
remain available in `inner_learning_curves.csv` and `inner_candidates.csv`.
""")
code(r"""
profile_order = [p["name"] for p in config["profiles"]]
no_age = candidates.loc[candidates.panel.eq("native30") & ~candidates.age]
curve_means = no_age.groupby(["profile", "iterations"])[["train_rmse", "valid_rmse"]].mean()
fig, axes = plt.subplots(2, 4, figsize=(13, 7.5), sharex=True, sharey=True, layout="constrained")
for ax, profile in zip(axes.flat, profile_order):
    table = curve_means.loc[profile]
    ax.plot(table.index, table.train_rmse, "o--", color=ORANGE, label="Training")
    ax.plot(table.index, table.valid_rmse, "s-", color=BLUE, label="Inner validation")
    ax.set_title(profile.replace("_", " "))
    ax.set_xticks([50, 200, 400])
    ax.grid(alpha=.18)
for ax in axes[-1]:
    ax.set_xlabel("Boosting iterations")
for ax in axes[:, 0]:
    ax.set_ylabel("RMSE (cycles)")
axes[0, 0].legend(fontsize=9)
fig.suptitle("Fitting curves · same input representation · 15 inner fits per profile")
plt.show()

diagnostic_rows = []
for profile in profile_order:
    table = curve_means.loc[profile]
    diagnostic_rows.append({"profile": profile,
        "train_RMSE_change_50_to_200": table.loc[200, "train_rmse"]-table.loc[50, "train_rmse"],
        "valid_RMSE_change_50_to_200": table.loc[200, "valid_rmse"]-table.loc[50, "valid_rmse"],
        "train_RMSE_change_200_to_400": table.loc[400, "train_rmse"]-table.loc[200, "train_rmse"],
        "valid_RMSE_change_200_to_400": table.loc[400, "valid_rmse"]-table.loc[200, "valid_rmse"]})
curve_diagnostics = pd.DataFrame(diagnostic_rows).set_index("profile")
display(curve_diagnostics.round(3))
""")
md(r"""
### Training-to-held-out gaps after final refitting
These values refer to the final models trained on 80 engines, evaluated on 20.
Training scores are apparent errors and are not expected to equal held-out scores.
Large gaps and late-stage validation deterioration warrant caution; selecting a
configuration with a small gap but high training and validation errors can instead
favor underfitting. We therefore judge held-out accuracy and stage errors together.
""")
code(r"""
fit_means = fit_diagnostics.groupby("model")[["train_equal_engine_mae", "valid_equal_engine_mae",
                                            "train_rmse", "valid_rmse"]].mean().loc[NATIVE + HISTORY]
fit_means["MAE_gap"] = fit_means.valid_equal_engine_mae-fit_means.train_equal_engine_mae
display(fit_means.rename(index=LABELS).round(3))
fig, axes = plt.subplots(1, 2, figsize=(12.5, 5), layout="constrained")
for ax, names, title, tick_labels in zip(
    axes, [NATIVE, HISTORY], ["Age/tuning · endpoints ≥30", "History · matched endpoints ≥70"],
    [["Original\nHGB", "Add\nage", "Nested\ntuning", "Nested age\n+ tuning"],
     ["30 cycles", "50 cycles", "70 cycles", "Nested\nselection"]]):
    table = fit_means.loc[names]
    x = np.arange(len(names))
    ax.bar(x-.19, table.train_equal_engine_mae, width=.38, color=ORANGE, label="Training (apparent)")
    ax.bar(x+.19, table.valid_equal_engine_mae, width=.38, color=BLUE, label="Held-out engines")
    ax.set_xticks(x, tick_labels)
    ax.set(ylabel="Equal-engine MAE (cycles)", title=title)
    ax.legend(loc="upper left", fontsize=9)
    ax.set_ylim(0, table.valid_equal_engine_mae.max()*1.3)
    ax.grid(axis="y", alpha=.18)
fig.suptitle("Training and held-out error after refitting · compare within each population")
plt.show()
""")
md(r"""
### Stage errors and the near-failure guardrail
The inner guardrail constrains selection; it cannot guarantee the same behavior on
outer engines. Report the actual outer near-failure errors and bias rather than
assuming the guardrail transfers. Stage MAE/RMSE and signed bias are window-weighted.
""")
code(r"""
native_stages = stage_metrics.loc[stage_metrics.model.isin(NATIVE) & stage_metrics.stage.isin(STAGES)].copy()
native_stages["model"] = pd.Categorical(native_stages.model, NATIVE, ordered=True)
native_stages["stage"] = pd.Categorical(native_stages.stage, STAGES, ordered=True)
native_stages = native_stages.sort_values(["model", "stage"])
display(native_stages[["model", "stage", "windows", "engines", "mae", "rmse", "signed_error"]].round(3))
fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
for ax, column, title in zip(axes, ["mae", "signed_error"], ["MAE by true-RUL range", "Signed bias by true-RUL range"]):
    x = np.arange(3)
    for i, name in enumerate(NATIVE):
        values = native_stages.loc[native_stages.model.eq(name)].set_index("stage").loc[STAGES, column]
        ax.bar(x+(i-1.5)*.2, values, width=.2,
               color=[INK, BLUE, "#7C9EB5", ORANGE][i], label=LABELS[name])
    ax.axhline(0, color=INK, linewidth=1)
    ax.set_xticks(x, STAGES)
    ax.set(title=title, xlabel="Actual RUL range (cycles)", ylabel="Cycles")
    ax.grid(axis="y", alpha=.18)
axes[0].legend(fontsize=9)
fig.suptitle("Stage-specific accuracy · positive bias = overestimation")
plt.show()
""")
md(r"""
### Where does longer history help?
This separate table keeps the matched ≥70-endpoint population. The 50-cycle
history reduces MAE in all three RUL ranges. Near-failure MAE falls from 3.76 to
3.56 cycles; >100-cycle MAE falls from 31.42 to 26.91, and its negative bias
shrinks from −19.06 to −13.96 cycles. Substantial long-horizon error remains.
These findings do not evaluate the omitted early endpoints at cycles 30–69.
""")
code(r"""
history_stages = stage_metrics.loc[stage_metrics.model.isin(HISTORY) & stage_metrics.stage.isin(STAGES)].copy()
history_stages["model"] = pd.Categorical(history_stages.model, HISTORY, ordered=True)
history_stages["stage"] = pd.Categorical(history_stages.stage, STAGES, ordered=True)
display(history_stages.sort_values(["model", "stage"])[
    ["model", "stage", "windows", "engines", "mae", "rmse", "signed_error"]].round(3))
""")

# Interpretation is assembled only from completed, inspected outputs.
outcome_lines = []
for name in native_names[1:]:
    row, interval = pooled.loc[name], pairs.loc[name]
    delta = row.equal_engine_mae-baseline.equal_engine_mae
    near_delta = row.near_failure_mae-baseline.near_failure_mae
    fold_scores = pd.read_csv(OUT / "fold_metrics.csv").pivot(index="fold", columns="model", values="equal_engine_mae")
    improved_folds = int((fold_scores[name] < fold_scores.baseline).sum())
    outcome_lines.append(
        f"- **{labels[name]}:** primary change {delta:+.2f} cycles; conditional 95% "
        f"interval [{interval.ci_lower:+.2f}, {interval.ci_upper:+.2f}]. "
        f"{int(interval.engines_improved)}/100 engines and {improved_folds}/5 folds improve. "
        f"Near-failure MAE changes by {near_delta:+.2f} cycles.")
history_lines = []
for name in history_names[1:]:
    row, interval = pooled.loc[name], pairs.loc[name]
    delta = row.equal_engine_mae-pooled.loc["history_30", "equal_engine_mae"]
    history_lines.append(
        f"- **{labels[name]}:** primary change {delta:+.2f} cycles versus matched 30-cycle history; "
        f"conditional 95% interval [{interval.ci_lower:+.2f}, {interval.ci_upper:+.2f}].")
curve_mean = candidates.loc[candidates.panel.eq("native30") & ~candidates.age].groupby(
    ["profile", "iterations"])[["train_rmse", "valid_rmse"]].mean()
late_overfit, early_benefit = [], []
for profile in curve_mean.index.get_level_values("profile").unique():
    table = curve_mean.loc[profile]
    if table.loc[400, "train_rmse"] < table.loc[200, "train_rmse"] and table.loc[400, "valid_rmse"] > table.loc[200, "valid_rmse"]:
        late_overfit.append(profile)
    if table.loc[200, "train_rmse"] < table.loc[50, "train_rmse"] and table.loc[200, "valid_rmse"] < table.loc[50, "valid_rmse"]:
        early_benefit.append(profile)
gaps = diagnostics.groupby("model")[["train_equal_engine_mae", "valid_equal_engine_mae"]].mean()
gap = gaps.loc[best, "valid_equal_engine_mae"]-gaps.loc[best, "train_equal_engine_mae"]
tuned_choices = selected.loc[selected.procedure.ne("history_selection")]
upper_boundary = int(tuned_choices.iterations.eq(400).sum())
history_gaps = {name: gaps.loc[name, "valid_equal_engine_mae"]-gaps.loc[name, "train_equal_engine_mae"]
                for name in history_names}
md(f"""
## Takeaways
### Did the changes help?
{chr(10).join(outcome_lines)}

On the separate matched history population:
{chr(10).join(history_lines)}

**Observed decision:** {native_verdict} The fixed **50-cycle** model improves
equal-engine MAE in **all five outer folds** and **76/100 engines** compared with
the matched 30-cycle reference. The 70-cycle model has lower pooled RMSE than
50 cycles, but slightly worse equal-engine MAE. Nested length selection chooses
50 cycles in one fold and 70 in four; its held-out primary MAE is
**{pooled.loc["history_selection", "equal_engine_mae"]:.2f} cycles**, providing a
separate assessment of choosing length using only inner engines.

### What do the fitting diagnostics show?
From 50 to 200 iterations, both mean training and inner-validation RMSE decrease
for **{len(early_benefit)}/8 no-age profiles**. This indicates that the smaller fitting
budget was insufficient for those configurations. From 200 to 400 iterations,
training RMSE falls while inner-validation RMSE rises for
**{len(late_overfit)}/8 profiles** ({", ".join(late_overfit) if late_overfit else "none"}).
That pattern is consistent with overfitting at the later iterations for those profiles.

The lowest-primary-error procedure, **{labels[best]}**, still has an average
training-to-outer-held-out equal-engine MAE gap of **{gap:.2f} cycles**.
Nested selection manages this risk; it does not eliminate it. High residual errors
can also reflect limited long-horizon information and variation between engines.
A finite learning-curve grid cannot prove either the presence or absence of all
underfitting or overfitting.

For the history comparison, the training-to-held-out primary gap is
**{history_gaps["history_30"]:.2f} cycles** at 30 cycles,
**{history_gaps["history_50"]:.2f}** at 50, and
**{history_gaps["history_70"]:.2f}** at 70. The 50-cycle improvement accompanies
lower training and held-out errors with a similar gap; the 70-cycle model fits
training data more closely but has a larger gap. Longer history is not guaranteed
to improve every metric.

**{upper_boundary}/{len(tuned_choices)} tuned selections use the maximum searched
budget of 400 iterations.** A choice at that boundary cannot establish that
400 is the optimal stopping point; expanding it would require a separately
declared development experiment, not adjustment after examining these outer scores.
Selection minimizes equal-engine MAE with a near-failure guardrail, while the
curves plot RMSE. Their optima need not coincide: the 400-iteration choices do
not imply that inner RMSE was still improving.

### Interpretation and next decision
Age can provide information about how long an engine has already operated, but
different lifetimes limit its usefulness. Hyperparameter changes balance fitting
capacity against generalization. Longer histories can stabilize trend estimates
while also averaging across changing degradation rates. These are possible
mechanisms, not causal conclusions established by the ablations.

Keep the archived frozen procedure unchanged. Treat the strongest observed
development candidate as a proposal for confirmation, with its near-failure
tradeoff and conditional uncertainty stated. The next step is to freeze a
candidate procedure and evaluate it on a genuinely new fleet or development
replication; repeated tuning of these same outer folds would weaken the evidence.
The already-inspected official set is not a fresh confirmation set.
""")
md(r"""
### Sources and reproducibility
- Project evidence: [Notebook 12](12_error_analysis.ipynb),
  [fixed experiment configuration](../configs/hgb_improvements.json),
  [runner](../src/fd001/improvements.py), and the saved
  [run manifest](../artifacts/hgb-improvements-v1/manifest.json).
- [scikit-learn HGB documentation](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html):
  estimator parameters and warm-start behavior.
- [scikit-learn nested cross-validation](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html):
  separate configuration selection from evaluation.

Existing notebooks and result artifacts were retained. The notebook reads saved
experiment results only; no official test labels or final-test predictions are
used in calculations or selection.
""")
code(r"""
assert predictions.prediction.notna().all()
assert np.isfinite(predictions.prediction).all()
assert set(predictions.model) == set(NATIVE + HISTORY)
assert len(curves) == 5 * 3 * (2 * 8 * 4 + 3)
assert len(selected) == 15
print("Notebook 13 complete: eight evaluated procedures, all five outer folds, verified calculations, six figures.")
""")
notebook = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3 (FD001 project environment)", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": manifest["environment"]["python"]}})
nbf.validate(notebook)
path = ROOT / "notebooks/13_hgb_improvement_experiments.ipynb"
nbf.write(notebook, path)
print(path)
