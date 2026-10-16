# Data and artifact definitions

The raw FD001 files are in `data/raw/cmapss_data/`. Each training row is one engine/cycle observation. `engine_id` is scoped to its dataset file: training engine 1 and official test engine 1 are different simulation units. Engine separation within training-derived folds uses these file-scoped units; repeated numeric IDs across the official train/test files do not identify the same engine.

| Field | Meaning and use |
|---|---|
| `engine_id` | Integer engine identifier; splitting and joins only, never a model feature |
| `cycle` / `end_cycle` | Observed cycle / window endpoint, measured in cycles |
| `setting_1..3` | Three operating settings in supplied dataset units |
| `sensor_1..21` | Measured sensor channels in supplied dataset units; app plots training-standardized units (z), avoiding guessed physical units |
| `actual_rul` | Retrospective target in cycles; training maximum cycle minus endpoint, or supplied official endpoint label |
| `prediction` | Estimated uncapped RUL in cycles; no clipping, including if negative |
| `padded_cycles` | Number of repeated first observations added on the left for a short endpoint history; zero for normal development windows |
| `fold` | Outer development fold 1–5; reliability uses 0 to indicate its separate split |
| `seed` | Neural initialization seed; −1 means not applicable to these HGB records |
| `model` | Representation/architecture name; shuffle variants include their permutation seed |

The training-only near-constant filter retains 17 measurements in the verified folds. Filtering is fitted independently for each allowed training partition; the names and scaler statistics are stored in each `preprocessing.json`. Measurements are standardized before windows. Window means/SDs are in standardized units; slopes are standardized units per cycle. Neural MLP/hybrid summary inputs receive an additional training-only StandardScaler, persisted in the fitted estimator.

Development prediction keys are `(model, seed, engine_id, end_cycle)`; each engine belongs to one outer evaluation fold. Official predictions contain one row per test engine. Joining across experiments requires keys, not row position. The official label file is a documented exception: row 1 corresponds to engine 1, verified against sorted engine IDs and tested explicitly.

`trajectory_lower/upper` in reliability artifacts describe an empirical research band, not an asserted operational interval. `warning` is a causal latched status. Failure cycle, actual RUL, and derived lead time are used only in retrospective evaluation. All metrics report cycles except counts, coverage, error shares, runtime, model size, and NASA's dimensionless summed score.

Model files are trusted local joblib artifacts containing their fitted preprocessor and estimator. Neural estimator artifacts also contain target normalization and summary normalization. `manifest.json` records configurations, code/data hashes, dependency versions, time, status, and all completed artifact hashes. `freeze.json` binds the final model and protocol to the official evaluation; new research should create new directories and a new evaluation design instead of replacing it.
