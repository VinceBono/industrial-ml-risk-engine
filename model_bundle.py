"""Publish and reload a versioned, locally trained XGBoost demonstration model."""

import argparse
import base64
import hashlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, NonNegativeInt, PositiveInt
from scipy.special import expit
from xgboost import Booster

from advanced import fit_calibrated_model, log_odds
from longitudinal import FEATURES, partitions
from shift_simulation import simulate_site_histories

DEFAULT_BUNDLE = Path("artifacts/serve/bundle.json")
MAX_BUNDLE_BYTES = 4 * 1024 * 1024


class BundleManifest(BaseModel):
    """Version one of the local native-UBJSON model bundle format."""

    model_config = ConfigDict(strict=True, extra="forbid")

    schema_version: Literal[1]
    data_source: Literal["synthetic-site-history-v1"]
    features: tuple[str, ...]
    seed: NonNegativeInt
    days: PositiveInt
    vehicles: PositiveInt
    calibration_slope: FiniteFloat
    calibration_intercept: FiniteFloat
    model_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    model_ubj_base64: str


@dataclass(frozen=True)
class ModelBundle:
    """The loaded booster and metadata for one exact bundle revision."""

    booster: Booster
    manifest: BundleManifest
    model_version: str

    def predict(self, features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return raw and calibrated probabilities in input row order."""
        raw = self.booster.inplace_predict(features.loc[:, list(self.manifest.features)])
        margin = log_odds(raw).ravel()
        calibrated = expit(
            self.manifest.calibration_slope * margin + self.manifest.calibration_intercept
        )
        return raw, calibrated


def train_bundle(destination: Path, *, seed: int = 42, days: int = 180, vehicles: int = 180) -> str:
    """Train on earlier synthetic data, calibrate separately, and atomically save the bundle."""
    train, calibration, _ = partitions(
        simulate_site_histories(seed=seed, days=days, vehicles=vehicles)
    )
    model, calibrator = fit_calibrated_model(train, calibration, seed=seed)
    native = bytes(model.get_booster().save_raw(raw_format="ubj"))
    manifest = BundleManifest(
        schema_version=1,
        data_source="synthetic-site-history-v1",
        features=tuple(FEATURES),
        seed=seed,
        days=days,
        vehicles=vehicles,
        calibration_slope=float(calibrator.coef_[0, 0]),
        calibration_intercept=float(calibrator.intercept_[0]),
        model_sha256=hashlib.sha256(native).hexdigest(),
        model_ubj_base64=base64.b64encode(native).decode("ascii"),
    )
    encoded = manifest.model_dump_json().encode("utf-8")
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False)
    temporary_path = Path(handle.name)
    try:
        with handle:
            handle.write(encoded)
        os.replace(temporary_path, destination)
    finally:
        temporary_path.unlink(missing_ok=True)
    return hashlib.sha256(encoded).hexdigest()


def load_bundle(path: Path) -> ModelBundle:
    """Read a bundle from a trusted local build, then verify integrity and feature order."""
    with path.open("rb") as handle:
        encoded = handle.read(MAX_BUNDLE_BYTES + 1)
    if len(encoded) > MAX_BUNDLE_BYTES:
        raise ValueError("Model bundle exceeds the supported size.")
    manifest = BundleManifest.model_validate_json(encoded)
    native = base64.b64decode(manifest.model_ubj_base64, validate=True)
    if hashlib.sha256(native).hexdigest() != manifest.model_sha256:
        raise ValueError("Model bundle checksum mismatch.")
    if manifest.features != tuple(FEATURES):
        raise ValueError("Model bundle feature schema mismatch.")

    booster = Booster(params={"nthread": 2})
    # Validate the feature names stored by XGBoost as well as the surrounding manifest.
    booster.load_model(bytearray(native))
    if booster.feature_names != list(manifest.features):
        raise ValueError("Stored booster feature schema mismatch.")
    return ModelBundle(booster, manifest, hashlib.sha256(encoded).hexdigest())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        model_version = train_bundle(args.output, seed=args.seed)
    except ValueError as error:
        parser.error(str(error))
    print(f"model_version={model_version} path={args.output}")


if __name__ == "__main__":
    main()
