"""Replay review policies on a de-identified timestamped score log."""

import argparse
import csv
import json
import math
from collections import defaultdict
from datetime import UTC, date, datetime, time
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import pandas as pd

from queue_arrivals import replay_review_days, review_outcomes

REQUIRED_FIELDS = {"site_id", "vehicle_id", "scored_at", "available_at", "score"}
OPTIONAL_FIELDS = {"outcome", "reviewed_at"}


def timestamp(value: str, field: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.utcoffset() is None:
        raise ValueError(f"{field} needs an explicit UTC offset.")
    return parsed.astimezone(UTC)


@lru_cache(maxsize=1024)
def cutoff_instant(day: date, cutoff: time, zone: ZoneInfo) -> datetime:
    wall_time = datetime.combine(day, cutoff)
    valid = set()
    for fold in (0, 1):
        instant = wall_time.replace(tzinfo=zone, fold=fold).astimezone(UTC)
        if instant.astimezone(zone).replace(tzinfo=None) == wall_time:
            valid.add(instant)
    if len(valid) != 1:
        raise ValueError(f"The cutoff is ambiguous or nonexistent in {zone.key} on {day}.")
    return valid.pop()


def review_window(instant: datetime, cutoff: time, zone: ZoneInfo) -> int:
    """Return the calendar day whose cutoff can first include this timestamp."""
    day = instant.astimezone(zone).date()
    return day.toordinal() + (instant > cutoff_instant(day, cutoff, zone))


def load_log(path: Path, cutoff: time, zone: ZoneInfo) -> tuple[dict[str, list[tuple]], bool]:
    sites: dict[str, list[tuple]] = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        if (
            len(header) != len(set(header))
            or not REQUIRED_FIELDS <= set(header)
            or not set(header) <= REQUIRED_FIELDS | OPTIONAL_FIELDS
        ):
            raise ValueError(
                "Use the required score-log columns and only documented optional columns."
            )
        has_observed_reviews = "reviewed_at" in header
        for row in reader:
            try:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError("Column count differs from the header.")
                site, vehicle = row["site_id"].strip(), row["vehicle_id"].strip()
                issued = timestamp(row["scored_at"].strip(), "scored_at")
                available = timestamp(row["available_at"].strip(), "available_at")
                reviewed = row.get("reviewed_at", "").strip()
                observed = timestamp(reviewed, "reviewed_at") if reviewed else None
                score = float(row["score"])
                outcome = row.get("outcome", "").strip()
                if not site or not vehicle or not math.isfinite(score) or not 0 <= score <= 1:
                    raise ValueError(
                        "Site and vehicle IDs must be set, and score must be in [0, 1]."
                    )
                if available < issued or (observed is not None and observed < available):
                    raise ValueError("Use chronological score, availability and review times.")
                if outcome not in ("", "0", "1"):
                    raise ValueError("Outcome must be blank, 0 or 1.")
                sites[site].append(
                    (
                        vehicle,
                        issued.astimezone(zone).date().toordinal(),
                        review_window(available, cutoff, zone),
                        score,
                        int(outcome) if outcome else None,
                        review_window(observed, cutoff, zone) if observed is not None else -1,
                    )
                )
            except ValueError as error:
                raise ValueError(f"CSV line {reader.line_num}. {error}") from error
    if not sites:
        raise ValueError("The score log contains no rows.")
    return sites, has_observed_reviews


def summarize(
    days: np.ndarray, labels: np.ndarray, known: np.ndarray, selected: np.ndarray, capacity: int
) -> dict:
    paired = review_outcomes(days, labels, selected, capacity)
    paired["known_positive_recall_on_score_day"] = paired.pop("on_score_day_event_recall")
    paired["reviewed_with_known_outcome"] = int((known & (selected >= 0)).sum())
    return paired


def replay_log(
    path: Path, *, timezone: str = "UTC", cutoff: time = time(17), capacity: int = 3
) -> dict:
    if capacity < 0 or cutoff.tzinfo is not None:
        raise ValueError("Use a nonnegative capacity and a local cutoff without a timezone offset.")
    zone = ZoneInfo(timezone)
    sites, has_observed_reviews = load_log(path, cutoff, zone)
    by_site = []
    for site_id, rows in sorted(sites.items()):
        frame = pd.DataFrame(
            rows, columns=["vehicle", "day", "arrived", "score", "outcome", "observed"]
        )
        if frame[["day", "vehicle"]].duplicated().any():
            raise ValueError(f"Duplicate score for a vehicle-day at site {site_id!r}.")
        days = frame.day.to_numpy()
        for day in range(int(days.min()), int(days.max()) + 1):
            cutoff_instant(date.fromordinal(day), cutoff, zone)
        known = frame.outcome.notna().to_numpy()
        labels = frame.outcome.fillna(0).to_numpy(dtype=int)
        arrivals = frame.arrived.to_numpy()
        scores = frame.score.to_numpy()
        same_day = replay_review_days(frame, scores, arrivals, capacity)
        by_score = replay_review_days(frame, scores, arrivals, capacity, max_age=1)
        fresh = replay_review_days(frame, scores, arrivals, capacity, max_age=1, fresh_first=True)
        site_result = {
            "site_id": site_id,
            "first_score_day": date.fromordinal(int(days.min())).isoformat(),
            "last_score_day": date.fromordinal(int(days.max())).isoformat(),
            "rows": len(frame),
            "known_outcome_rows": int(known.sum()),
            "known_positive_outcomes": int(labels.sum()),
            "scores_delivered_after_score_day_cutoff": int((arrivals > days).sum()),
            "scores_delivered_after_replay": int((arrivals > days.max()).sum()),
            "policies": {
                name: summarize(days, labels, known, reviews, capacity)
                for name, reviews in (
                    ("expire_after_score_day", same_day),
                    ("one_day_backlog_by_score", by_score),
                    ("fresh_first_with_one_day_backlog", fresh),
                )
            },
        }
        if has_observed_reviews:
            observed = frame.observed.to_numpy()
            beyond = observed > days.max()
            observed_summary = summarize(
                days, labels, known, np.where(beyond, -1, observed), capacity
            )
            # Observed staffing is an input, so compare workload without imposing the simulated cap.
            observed_summary.pop("unused_slots")
            observed_summary["reviews_after_replay"] = int(beyond.sum())
            site_result["observed_reviews"] = observed_summary
        by_site.append(site_result)
    return {
        "schema_version": 1,
        "timing_source": "input_log",
        "review_timezone": timezone,
        "daily_review_cutoff": cutoff.isoformat(),
        "daily_capacity_per_site": capacity,
        "sites": by_site,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("score_log", type=Path)
    parser.add_argument("--timezone", default="UTC", help="IANA zone for the review calendar.")
    parser.add_argument("--cutoff", type=time.fromisoformat, default=time(17))
    parser.add_argument("--capacity", type=int, default=3)
    parser.add_argument("--output", type=Path, help="Write the aggregate JSON report to this path.")
    args = parser.parse_args()
    try:
        report = replay_log(
            args.score_log, timezone=args.timezone, cutoff=args.cutoff, capacity=args.capacity
        )
    except (OSError, ValueError, ZoneInfoNotFoundError) as error:
        parser.error(str(error))
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output is None:
        print(payload, end="")
    else:
        if args.output.resolve() == args.score_log.resolve():
            parser.error("The output path must differ from the score log.")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=args.output.parent, delete=False
        ) as output:
            scratch = Path(output.name)
            try:
                output.write(payload)
                output.close()
                scratch.replace(args.output)
            finally:
                scratch.unlink(missing_ok=True)
        print(args.output)


if __name__ == "__main__":
    main()
