# Advanced risk model

Run python advanced.py after installing requirements. XGBoost is fitted on the historical training partition; logistic calibration is fitted only on validation. The untouched future test partition compares raw and calibrated Brier scores. Native XGBoost TreeSHAP contributions explain raw model margins, not calibrated probabilities. The script checks additive reconstruction and reports mean absolute contributions for the first 100 test rows. Calibration is not guaranteed to improve test performance. Synthetic data is not operational validation.
