# Age and sensor comparison

Lowest overall validation RMSE: **LSTM (32.50 cycles)**.

Age-only Ridge RMSE: **43.71**; history-only Ridge: **34.82**. History changes RMSE by **-8.89 cycles** (+20.3% reduction; a negative reduction means worse).

Adding age to history Ridge changes RMSE by **-1.24 cycles** to **33.58**.

Lowest near-failure MAE: **MLP (5.15 cycles)** across **620** windows.

The age addition is a tradeoff: overall MAE changes from **25.05** to **25.08**, equal-engine MAE from **23.80** to **24.27**, and near-failure MAE from **16.18** to **16.60** cycles. An overall RMSE gain therefore does not imply improvement on every criterion.

This is one engine split; no confidence interval or cross-validation claim is made. The official test set has not been read.
