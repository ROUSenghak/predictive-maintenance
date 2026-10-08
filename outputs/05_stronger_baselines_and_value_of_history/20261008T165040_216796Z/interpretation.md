# Stronger baselines and the value of history

**Evaluation:** 3,524 windows from 20 validation engines; uncapped RUL, unclipped predictions.

**Lowest overall RMSE:** Boosted trees | latest + summaries, 32.39 cycles.

**Strongest new baseline by RMSE:** Boosted trees | latest + summaries, 32.39 cycles.

**Ridge | latest + summaries versus latest readings:** RMSE is 3.98 cycles lower; MAE changes by -3.51 cycles. Per-engine MAE improves on 16/20 engines. Near-failure MAE changes by -2.03 cycles.

**Ridge | full history versus latest readings:** RMSE is 2.91 cycles lower; MAE changes by -2.62 cycles. Per-engine MAE improves on 12/20 engines. Near-failure MAE changes by -0.63 cycles.

**Boosted trees | latest + summaries versus latest readings:** RMSE is 5.71 cycles lower; MAE changes by -4.59 cycles. Per-engine MAE improves on 13/20 engines. Near-failure MAE changes by -2.91 cycles.

**Boosted trees | full history versus latest readings:** RMSE is 1.77 cycles lower; MAE changes by -1.13 cycles. Per-engine MAE improves on 12/20 engines. Near-failure MAE changes by -0.69 cycles.

**Boosted trees | latest + summaries versus MLP (saved):** RMSE difference is -0.96 cycles (negative favors the new baseline).

**Boosted trees | latest + summaries versus LSTM (saved):** RMSE difference is -0.05 cycles (negative favors the new baseline).

**Closest to failure:** Boosted trees | latest + summaries has the lowest MAE, 3.80 cycles, on 620 windows with actual RUL ≤ 30.

**Limits:** one engine split, fixed model settings, no confidence intervals or significance claims. The best observed configuration is selected descriptively on this validation set; this is not an unbiased final-test estimate. Windows overlap within engines. Saved MLP/LSTM checkpoints were validation-selected and use different training configurations. The new Ridge pipelines add training-window column scaling and are not the original Ridge fit. A history representation performing worse here does not establish that historical information is useless.

**Official test:** this notebook does not open or evaluate official test files. No deployment or cross-dataset generalization claim is made.
