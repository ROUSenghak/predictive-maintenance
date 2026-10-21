# Interview explanation and verified résumé material

## A two-minute explanation

“I studied whether a compact description of recent degradation could compete with sequence models on NASA's simulated FD001 engine data. I first audited the inherited notebooks: random window splits would leak engine identity, so I retained engine-level folds and checked that scaling, windows, and labels used the correct partitions and times. I reproduced the existing HGB and LSTM predictions, then extracted reusable code without changing the six originals.

“On the same development folds, a boosted tree using only 30-cycle means and slopes achieved 33.01-cycle pooled RMSE, versus 38.06 using latest readings. A shuffled-order control preserved the latest reading and marginal summaries but recomputed slopes; its RMSE worsened to about 39. That supports useful chronological information in the trends, although it is still exploratory evidence on reused folds.

“I compared an LSTM, a summary MLP, and an LSTM with summaries using inner engine validation and three initializations. Explicit summaries helped the LSTM. The MLP had the best average equal-engine MAE, 20.24 versus 20.41 for compact HGB. My declared half-cycle simplicity tolerance selected HGB. It trained much faster and had lower near-failure error; the MLP was actually smaller and faster at inference.

“Reliability was the harder part. Neural seed disagreement was not a calibrated interval. Engine-level calibration gave a 315-cycle-wide trajectory band, while a narrower endpoint band covered only 17 of 20 evaluation engines. I withheld calibrated intervals from the demo. The warning replay looked good on 20 simulated trajectories, but that does not establish operational safety.

“I froze the entire procedure before the official endpoint test. MAE was 20.11 and RMSE 30.71, but the NASA asymmetric score was 1.31 million because of two severe overestimates. I kept that failure in the report and did not tune after seeing it. The result is a reproducible research and software project with explicit limits, not an industrial predictor.”

## Subsequent development to explain separately

“After the frozen evaluation, I investigated the development errors rather than changing the reported test result. The model overestimated intermediate RUL on average and underestimated the longest horizons. Adding age and using nested hyperparameter selection did not improve equal-engine MAE. Extending history to 50 cycles did: on identical training and evaluation endpoints at cycle 70 or later, engine MAE fell from 15.07 to 12.79 cycles. That is a matched development comparison; the earlier full-population score of 20.41 is not the right reference. I kept the frozen 30-cycle application unchanged and specified a separate replication on FD003.”

## Completed FD003 replication

“I then fixed a two-model replication before fitting on FD003. Both models were retrained using five engine folds, with the same endpoints at cycle 70 or later and no tuning. Fifty-cycle history lowered equal-engine MAE from 22.79 to 21.53 cycles; the paired difference was −1.26 with a conditional interval of −2.07 to −0.46. Near-failure MAE also improved, from 4.46 to 3.76. The benefit was less consistent than on FD001—58 of 100 engines and three of five folds improved. I reported that variation and kept FD003 official test files reserved. This supports the representation on another simulated subset; it does not demonstrate direct model transfer or maintenance safety.”

## Design choices to defend

- **Why uncapped targets?** They preserve the inherited task and expose long-horizon difficulty. Capping would define a different target and would require a separate declared experiment; it cannot silently rescue the final score.
- **Why engine weighting?** A long-lived engine generates more overlapping windows. Equal-engine MAE gives each engine equal influence in selection. Pooled RMSE still measures total squared-error behavior and exposes large misses; neither should be relabelled as the other.
- **Why inner validation?** Neural epochs are a model-selection decision. Inner engines select the epoch; a fresh model fits all outer-training engines for that count. Outer errors are for development comparison, not checkpoint selection.
- **What does the LSTM add?** Input, forget, and output gates regulate a recurrent memory state. It can learn temporal patterns but may not discover useful trends efficiently with this data and budget. Explicit summaries supply those trends; the hybrid's better score does not prove recurrence is needed.
- **Why not choose the MLP?** It narrowly wins the primary metric. The predeclared engineering tolerance favors compact HGB, whose near-failure MAE is 4.00 versus 6.51 cycles and whose fitting is simpler and faster. The conditional paired interval for HGB minus MLP spans zero; that is not an equivalence proof. Inference speed or artifact size as the primary constraint could favor the MLP.
- **Why no interval in the app?** A nominal target is not an achieved guarantee. Overlapping windows are dependent, calibration must respect the engine, and these engines had already influenced model choices. The trajectory band is too broad for useful warning interpretation; endpoint results vary by life stage.
- **Why fit the final model on only 60 engines?** It keeps model fitting, calibration, and complete-trajectory replay disjoint for this procedure. Refit on all engines would change both the model and the meaning of the calibration scores. Historical feature/model selection reuse still remains.
- **What failed?** Means alone were weak; the hybrid did not beat the MLP; seed disagreement undercovered; long-horizon overestimates produced a very poor NASA test score. Zero observed warning misses on 20 development engines did not predict universal reliability.
- **What does longer history establish?** Fifty-cycle means/slopes improve the observed primary metric over matched 30-cycle history in all five FD001 folds and 76/100 engines. Seventy cycles has slightly better pooled RMSE but worse equal-engine MAE. This does not establish a globally optimal window or performance on the excluded early endpoints.
- **What does the FD003 result establish?** The fixed longer-history comparison supports a benefit after retraining on a related subset. The conditional interval is below zero and the near-failure guardrail passes, but improvement is not uniform. This does not show that the frozen FD001 model transfers to FD003.
- **What would you do next?** Specify a prospective endpoint/stopping rule and a separate reliability evaluation before considering application changes. Real-machine evidence and maintenance costs are still needed for operational claims. The already opened FD001 test is not fresh confirmation data; the FD003 official test remains reserved.

## Résumé bullets

- Built a reproducible NASA C-MAPSS FD001 research pipeline with engine-level cross-validation, training-only preprocessing, immutable experiment artifacts, and an audited reproduction of existing HGB/LSTM predictions; preserved six notebooks and added five executed research narratives.
- Evaluated eight temporal representations, three shuffled-order controls, and three neural architectures across five engine folds and three neural seeds; 34-feature means-and-slopes HGB reduced development pooled RMSE from 38.06 to 33.01 cycles (13.3%) versus latest readings.
- Implemented engine-level uncertainty diagnostics, complete-trajectory warning evaluation, and a causal Streamlit replay with automated data/inference checks; reported a frozen official-test MAE of 20.11 cycles alongside severe asymmetric-score failures and explicit reliability limitations.

- Diagnosed stage-dependent RUL errors and evaluated age, nested HGB tuning, and matched history lengths; 50-cycle summaries reduced equal-engine MAE from 15.07 to 12.79 cycles on 13,731 FD001 development endpoints, while age and tuning did not improve the primary metric.

- Replicated a fixed 30-versus-50-cycle HGB comparison on FD003 using five engine folds and 17,820 matched endpoints; 50 cycles reduced equal-engine MAE from 22.79 to 21.53 and near-failure MAE from 4.46 to 3.76, with official test files reserved.

FD001 improvements are development comparisons; the FD003 study is a fixed replication with retraining on related simulated data. No maintenance savings, real-world deployment, calibrated safety guarantee, or industrial readiness is claimed.
