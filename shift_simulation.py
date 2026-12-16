"""Generate fictional vehicle-day telemetry with different duty and reporting by site."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SiteProfile:
    """Site parameters in hours, degrees Celsius, events/hour and log-odds."""

    daily_hours: float
    temperature_offset: float
    impact_rate: float
    incident_log_odds: float
    late_hours_change: float
    late_incident_change: float


# These fictional profiles vary both the measured inputs and the conditional event rate.
# For example, a crowded outbound site can have extra risk at the same recorded hours.
SITE_PROFILES = {
    "assembly": SiteProfile(7.0, 2.0, 0.065, 0.10, 0.8, 0.15),
    "cold_storage": SiteProfile(5.5, -10.0, 0.040, -0.20, 0.6, 0.20),
    "cross_dock": SiteProfile(9.5, 1.0, 0.085, 0.40, 1.8, 0.45),
    "parts": SiteProfile(6.0, 0.0, 0.045, -0.20, 0.0, -0.15),
    "staging": SiteProfile(7.5, 4.0, 0.075, 0.20, -0.8, 0.15),
    "yard": SiteProfile(5.5, 7.0, 0.105, 0.15, 0.3, -0.10),
}


def simulate_site_histories(
    *, days: int = 180, vehicles: int = 180, seed: int = 42, late_change: bool = True
) -> pd.DataFrame:
    """Return end-of-day features for forecasting a severe event on the following day."""
    if days < 45 or vehicles < len(SITE_PROFILES) or seed < 0:
        raise ValueError("Use at least 45 days, one vehicle per site, and a nonnegative seed.")

    time = np.arange(days)
    # partitions() uses the last labeled prediction day (days - 2). Start the
    # simulated change on the first outcome day that belongs to the test period.
    late = (time > int(0.8 * (days - 1))) & late_change
    seasonal = np.sin(2 * np.pi * time / 90)
    weekend = (time % 7 >= 5) * 1.5
    sites = tuple(SITE_PROFILES)
    histories = []

    for vehicle in range(vehicles):
        site = sites[vehicle % len(sites)]
        profile = SITE_PROFILES[site]
        # Give each vehicle its own stream so a late change cannot alter earlier draws
        # for the next vehicle. Draw outcome uniforms before workload-dependent counts.
        rng = np.random.default_rng([seed, vehicle])
        age = rng.uniform(0, 15)
        duty = rng.normal(0, 1.3)
        incident_uniform = rng.random(days)
        hours = np.clip(
            profile.daily_hours
            + duty
            + seasonal
            - weekend
            + late * profile.late_hours_change
            + rng.normal(0, 1.6, days),
            0.0,
            16.0,
        )
        temperature = (
            39.0
            + profile.temperature_offset
            + 0.42 * age
            + 0.8 * hours
            + 3.5 * seasonal
            + rng.normal(0, 2.0, days)
        )
        # This count represents recorded lower-severity impacts. Today's count never
        # contains tomorrow's target event. Rates differ with duty and site conditions.
        lower_impacts = rng.poisson(hours * profile.impact_rate)
        hours_7d = pd.Series(hours).rolling(7, min_periods=1).sum()
        impacts_7d = pd.Series(lower_impacts).rolling(7, min_periods=1).sum()
        logit = (
            -5.65
            + profile.incident_log_odds
            + late * profile.late_incident_change
            + 0.021 * hours_7d
            + 0.15 * impacts_7d
            + 0.027 * (temperature - 45.0)
            + 0.024 * age
        )
        severe = pd.Series(incident_uniform < 1.0 / (1.0 + np.exp(-logit)), dtype=float)
        histories.append(
            pd.DataFrame(
                {
                    "vehicle": vehicle,
                    "site": site,
                    "day": time,
                    "age": age,
                    "temperature": temperature,
                    "hours_7d": hours_7d,
                    "impacts_7d": impacts_7d,
                    "target": severe.shift(-1),
                }
            ).iloc[6:-1]
        )

    return pd.concat(histories, ignore_index=True)
