# Replay timestamped score logs

Run the checked-in synthetic example or supply a de-identified export in the same format.

```bash
python replay_score_log.py examples/score-log.csv \
  --timezone America/New_York --cutoff 17:00 --capacity 1 \
  --output artifacts/score-log.json
```

| CSV column | Meaning |
| --- | --- |
| `site_id` | Stable de-identified site identifier. Each site has its own review budget. |
| `vehicle_id` | Stable de-identified vehicle identifier within that site. |
| `scored_at` | Time the prediction was generated, including its UTC offset. Its date in the configured timezone is the score day. |
| `available_at` | Time reviewers could first see the score, including its UTC offset. |
| `score` | Finite value in the interval from 0 to 1. |
| `outcome` | Optional independent next-day label of 0 or 1. A blank value is unknown. |
| `reviewed_at` | Optional actual review timestamp, including its UTC offset. A blank value is an unrecorded review. |

A timestamp on or before the local cutoff is eligible for that review window. Later deliveries first enter the following calendar day's review window. The calendar ends on the final score day for each site. Apply separate runs to sites that use different timezones or cutoff schedules. The loader checks chronology, a unique score per site and vehicle-day, and unambiguous cutoffs during daylight-saving transitions.

The report compares expiring scores on their own day, ranking a one-day backlog by score, and reviewing fresh scores first. Rankings use only available scores. Outcome labels enter the reporting step and may be absent. The recall denominator is the known positive outcomes, and the report gives label coverage for the site and selected rows. Recorded reviews are reported separately with their own staffing usage. The example CSV contains fictional rows. The replay prepares an analysis of timing and staffing once a governed export is available.
