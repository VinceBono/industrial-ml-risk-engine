# Industrial ML Risk Engine

A synthetic research prototype for forecasting the probability of a high-severity
vehicle impact on the next day. It tests whether a model trained on historical
data from other sites can rank and calibrate risk at an unfamiliar facility.
The unit of prediction is one vehicle at the end of one day.

## Run the benchmark

Use Python 3.12 for the reference environment. On Linux x86_64, the constraints file
reproduces the versions used for the reported experiment.

```bash
python -m venv .venv
# Activate with source .venv/bin/activate or .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -c constraints-py312-linux.txt
python -m pytest -q
python shift_benchmark.py --output artifacts/shift
python shift_benchmark.py --no-late-change --output artifacts/control
```

On Windows and macOS, install from `requirements.txt` without the Linux reference constraints.
Open the generated `dashboard.html` to explore site performance, feature drift,
calibration, and both review policies. Use `--daily-review-capacity` to set the maximum
records selected per site per day. The output folder also contains `report.json`, `reliability.png`, and
`tree-shap.png`.
See the [protocol, results, and limitations](docs/site-benchmark.md).

Use `python shift_benchmark.py --replay-late-scores` to compare batch queue policies under
simulated delivery delays. The report counts score-day reviews separately from later
follow-ups and applies the same daily capacity to both models. [Late score replay](docs/late-score-replay.md).

Use `python replay_score_log.py examples/score-log.csv --timezone America/New_York`
to replay a timestamped score log with per-site capacity and a local review cutoff.
[CSV contract and timestamp rules](docs/score-log-replay.md).

To record parameters, metrics, and the generated reports in a local MLflow SQLite experiment,
install the optional `requirements-tracking.txt` and pass `--mlflow`.

```bash
python -m pip install -r requirements-tracking.txt -c constraints-py312-linux.txt
python shift_benchmark.py --mlflow --output artifacts/shift
mlflow ui --backend-store-uri sqlite:///artifacts/mlflow/runs.db --host 127.0.0.1
```

## Serve predictions locally

```bash
python model_bundle.py
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Open [the interactive API documentation](http://127.0.0.1:8000/docs) or send this JSON to
`POST /v1/predict`. `GET /healthz` reports the loaded model version.

```json
{"hours_7d": 36, "impacts_7d": 2, "age": 4.5, "temperature": 42}
```

The response includes raw and calibrated probabilities, a bundle SHA-256 version, and the synthetic
data source. Use `RISK_MODEL_BUNDLE` to load a different trusted local bundle at startup.

```bash
docker build -t risk-engine .
docker run --rm -p 127.0.0.1:8000:8000 risk-engine
```

The container trains and includes a demo model during its build. It runs as a non-root user.
See [security and intended use](SECURITY.md) for the deployment boundary.

## Earlier experiments

| Command | Experiment |
| --- | --- |
| `python risk_engine.py` | Independent timestamped rows, logistic regression and random forest |
| `python longitudinal.py` | Rolling history, time splits and validation-only F1 threshold selection |
| `python site_validation.py` | Time and site separation with a shared site data-generating process |
| `python advanced.py` | Separate sigmoid calibration and additive XGBoost TreeSHAP |

The original `baseline_metrics.json` reproduced in GitHub Actions at commit `639c811`
and in the reference environment. Test prevalence was 0.0908. Logistic regression and
random forest achieved average precision of 0.2929 and 0.2577, respectively.
These results apply to the independent-row experiment.

## License

[MIT](LICENSE). The histories and labels are generated from fictional parameters in the source.
