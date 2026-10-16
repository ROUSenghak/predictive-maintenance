# Interview explanation and verified résumé material

## A two-minute explanation

“I studied whether a compact description of recent degradation could compete with sequence models on NASA's simulated FD001 engine data. I first audited the inherited notebooks: random window splits would leak engine identity, so I retained engine-level folds and checked that scaling, windows, and labels used the correct partitions and times. I reproduced the existing HGB and LSTM predictions, then extracted reusable code without changing the six originals.

“On the same development folds, a boosted tree using only 30-cycle means and slopes achieved 33.01-cycle pooled RMSE, versus 38.06 using latest readings. A shuffled-order control preserved the latest reading and marginal summaries but recomputed slopes; its RMSE worsened to about 39. That supports useful chronological information in the trends, although it is still exploratory evidence on reused folds.

“I compared an LSTM, a summary MLP, and an LSTM with summaries using inner engine validation and three initializations. Explicit summaries helped the LSTM. The MLP had the best average equal-engine MAE, 20.24 versus 20.41 for compact HGB. My declared half-cycle simplicity tolerance selected HGB. It trained much faster and had lower near-failure error; the MLP was actually smaller and faster at inference.

“Reliability was the harder part. Neural seed disagreement was not a calibrated interval. Engine-level calibration gave a 315-cycle-wide trajectory band, while a narrower endpoint band covered only 17 of 20 evaluation engines. I withheld calibrated intervals from the demo. The warning replay looked good on 20 simulated trajectories, but that does not establish operational safety.

“I froze the entire procedure before the official endpoint test. MAE was 20.11 and RMSE 30.71, but the NASA asymmetric score was 1.31 million because of two severe overestimates. I kept that failure in the report and did not tune after seeing it. The result is a reproducible research and software project with explicit limits, not an industrial predictor.”

## Design choices to defend

- **Why uncapped targets?** They preserve the inherited task and expose long-horizon difficulty. Capping would define a different target and would require a separate declared experiment; it cannot silently rescue the final score.
- **Why engine weighting?** A long-lived engine generates more overlapping windows. Equal-engine MAE gives each engine equal influence in selection. Pooled RMSE still measures total squared-error behavior and exposes large misses; neither should be relabelled as the other.
- **Why inner validation?** Neural epochs are a model-selection decision. Inner engines select the epoch; a fresh model fits all outer-training engines for that count. Outer errors are for development comparison, not checkpoint selection.
- **What does the LSTM add?** Input, forget, and output gates regulate a recurrent memory state. It can learn temporal patterns but may not discover useful trends efficiently with this data and budget. Explicit summaries supply those trends; the hybrid's better score does not prove recurrence is needed.
- **Why not choose the MLP?** It narrowly wins the primary metric. The predeclared engineering tolerance favors compact HGB, whose near-failure MAE is 4.00 versus 6.51 cycles and whose fitting is simpler and faster. The conditional paired interval for HGB minus MLP spans zero; that is not an equivalence proof. Inference speed or artifact size as the primary constraint could favor the MLP.
- **Why no interval in the app?** A nominal target is not an achieved guarantee. Overlapping windows are dependent, calibration must respect the engine, and these engines had already influenced model choices. The trajectory band is too broad for useful warning interpretation; endpoint results vary by life stage.
- **Why fit the final model on only 60 engines?** It keeps model fitting, calibration, and complete-trajectory replay disjoint for this procedure. Refit on all engines would change both the model and the meaning of the calibration scores. Historical feature/model selection reuse still remains.
- **What failed?** Means alone were weak; the hybrid did not beat the MLP; seed disagreement undercovered; long-horizon overestimates produced a very poor NASA test score. Zero observed warning misses on 20 development engines did not predict universal reliability.
- **What would you do next?** A genuinely new engine fleet or reserved dataset, a prospectively specified endpoint/stopping rule, and explicit maintenance costs. Additional tuning would use new development data and a fresh evaluation protocol, not the already opened FD001 test. These steps are proposed, not completed.

## Résumé bullets

- Built a reproducible NASA C-MAPSS FD001 research pipeline with engine-level cross-validation, training-only preprocessing, immutable experiment artifacts, and an audited reproduction of existing HGB/LSTM predictions; preserved six notebooks and added five executed research narratives.
- Evaluated eight temporal representations, three shuffled-order controls, and three neural architectures across five engine folds and three neural seeds; 34-feature means-and-slopes HGB reduced development pooled RMSE from 38.06 to 33.01 cycles (13.3%) versus latest readings.
- Implemented engine-level uncertainty diagnostics, complete-trajectory warning evaluation, and a causal Streamlit replay with automated data/inference checks; reported a frozen official-test MAE of 20.11 cycles alongside severe asymmetric-score failures and explicit reliability limitations.

All improvements above are development comparisons on simulated FD001 data. No maintenance savings, real-world deployment, calibrated safety guarantee, or industrial readiness is claimed.
