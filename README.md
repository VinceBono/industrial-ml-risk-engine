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

## Baseline evaluation

Run `python risk_engine.py` to regenerate metrics for the current implementation. Previously recorded metrics have not been independently reconciled against the committed source; do not use them as verified results.

Run `python longitudinal.py` for the new longitudinal experiment with validation-only threshold selection.

## Limitations

The generator samples independent rows, not actual longitudinal vehicle histories. The outcome is generated from an explicitly specified probability function, so these metrics demonstrate pipeline behavior only, not real-world safety prediction. This prototype must not be used to make safety or personnel decisions. Real deployment would require longitudinal data, site-aware validation, calibration, human review and independent safety validation.

## Roadmap

- Simulate longitudinal vehicle histories and site effects.
- Add validation-only threshold selection and calibration.
- Add explainability, API serving, containerization and experiment tracking.
- Add a dashboard and integration tests.

## License

MIT. AI-assisted portfolio prototype.
