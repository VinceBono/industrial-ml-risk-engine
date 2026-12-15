# Industrial ML Risk Engine

A reproducible Python demonstration of industrial vehicle impact-risk classification, motivated by manufacturing fleet telemetry. Uses entirely synthetic data; no employer data or confidential business logic.

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
python risk_engine.py
```

## Design

Generate 12,000 timestamped synthetic observations with motion hours, prior impacts, shift and vehicle age. Simulate a binary high-impact outcome for a nominal next-24-hour window. Compare scaled logistic regression and random forest on a chronological 80/20 split with a 24-hour training embargo. Save fitted models and metrics locally in `artifacts/`. Never load untrusted joblib files.

## Measured baseline

| Model | Average precision | ROC-AUC | F1 at 0.5 |
|---|---:|---:|---:|
| Logistic regression | 0.293 | 0.765 | 0.052 |
| Random forest | 0.258 | 0.736 | 0.101 |

Test prevalence: 9.08%. Average precision for random ranking is approximately prevalence. The low F1 values show why a default threshold warrants investigation. No threshold tuning was performed on the test set. See `baseline_metrics.json` for the recorded local run.

## Limitations

The generator samples independent rows, not actual longitudinal vehicle histories. The outcome is generated from an explicitly specified probability function, so these metrics demonstrate pipeline behavior only, not real-world safety prediction. This prototype must not be used to make safety or personnel decisions. Real deployment would require longitudinal data, site-aware validation, calibration, human review and independent safety validation.

## Roadmap

- Simulate longitudinal vehicle histories and site effects.
- Add validation-only threshold selection and calibration.
- Add explainability, API serving, containerization and experiment tracking.
- Add a dashboard and integration tests.

## License

MIT. AI-assisted portfolio prototype.
