import json

import pandas as pd
import pytest
from httpx import ASGITransport, AsyncClient

from advanced import fit_calibrated_model, log_odds
from api import create_app
from longitudinal import FEATURES, partitions
from model_bundle import load_bundle, train_bundle
from shift_simulation import simulate_site_histories

SAMPLE = {"hours_7d": 36.0, "impacts_7d": 2, "age": 4.5, "temperature": 42.0}
pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(scope="module")
def trained_bundle(tmp_path_factory):
    path = tmp_path_factory.mktemp("model") / "bundle.json"
    model_version = train_bundle(path, seed=42, days=100, vehicles=36)
    return path, model_version


@pytest.fixture
async def client(trained_bundle):
    app = create_app(trained_bundle[0])
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as test_client,
    ):
        yield test_client


async def test_api_matches_training_predictions(client, trained_bundle):
    _, model_version = trained_bundle
    train, calibration, _ = partitions(simulate_site_histories(days=100, vehicles=36))
    model, calibrator = fit_calibrated_model(train, calibration)
    expected_raw = model.predict_proba(pd.DataFrame([SAMPLE], columns=FEATURES))[:, 1]
    expected_calibrated = calibrator.predict_proba(log_odds(expected_raw))[:, 1]

    health = await client.get("/healthz")
    result = await client.post("/v1/predict", json=SAMPLE)

    assert health.status_code == result.status_code == 200
    assert health.json()["model_version"] == model_version
    assert result.json()["model_version"] == model_version
    assert result.json()["raw_probability"] == pytest.approx(expected_raw[0])
    assert result.json()["calibrated_probability"] == pytest.approx(expected_calibrated[0])


@pytest.mark.parametrize(
    "changes",
    [
        {"hours_7d": 169},
        {"impacts_7d": 2.5},
        {"temperature": "42"},
        {"operator_id": "synthetic"},
    ],
)
async def test_api_rejects_invalid_and_unexpected_fields(client, changes):
    response = await client.post("/v1/predict", json=SAMPLE | changes)
    assert response.status_code == 422


async def test_api_rejects_nonfinite_values_in_json(client):
    response = await client.post(
        "/v1/predict",
        content=json.dumps(SAMPLE | {"temperature": float("nan")}),
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422
    assert "input" not in response.json()["detail"][0]


def test_load_rejects_checksum_mismatch(trained_bundle, tmp_path):
    contents = json.loads(trained_bundle[0].read_bytes())
    contents["model_sha256"] = "0" * 64
    corrupted = tmp_path / "corrupted.json"
    corrupted.write_text(json.dumps(contents), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_bundle(corrupted)


async def test_missing_model_prevents_startup(tmp_path):
    app = create_app(tmp_path / "missing.json")
    with pytest.raises(FileNotFoundError):
        async with app.router.lifespan_context(app):
            pytest.fail("app started without a model")
