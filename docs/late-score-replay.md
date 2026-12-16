# Late score delivery and fixed review capacity

The site benchmark issues one simulated score for a vehicle-day and uses a next-day impact label. A review on the score's own day is the primary timing measure. A review on a later day is recorded as follow-up. The replay measures queue allocation and label coverage under a synthetic delay model.

## Run the replay

```bash
python shift_benchmark.py --replay-late-scores --output artifacts/late-scores
```

The report adds an `arrival_replay` section for each held-out site. Set `--seed 7` or `--seed 123` to reproduce the other reference runs. All policies use the requested daily capacity and the same held-out scores and deliveries for a site and seed.

## Timing and policies

Before disruption, each score independently arrives zero, one, or two days after its vehicle-day, with probabilities 80%, 15%, and 5%. Two consecutive days beginning one-third into the test window delay all that day's newly issued scores by at least one day. The simulator creates delays without reading model outputs or labels. Reviews are assigned in daily batches across the test calendar. Each score can use at most one slot.

| Policy | How it allocates slots |
| --- | --- |
| All scores arrive on time | Reference that uses each day's complete set of scores. |
| Expire after the score day | Rank the day's delivered scores and leave unused slots open. |
| One-day backlog ranked by score | Rank eligible current and previous-day scores together, regardless of their age within that window. |
| Fresh scores first | Rank current-day deliveries first and use spare slots for previous-day arrivals. |

The report separates reviews on the score day from later reviews, including the count of next-day-positive rows in each. It also records late deliveries, scores received after the test calendar, and unused slots.

## Shifted cross-dock results

Both backlog policies filled all 108 slots per seed at the same cap of three per day. The numbers below count next-day-positive rows reviewed **on their score day**.

| Seed | Positive rows | Logistic, score-ranked backlog | Logistic, fresh first | XGBoost, score-ranked backlog | XGBoost, fresh first |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | 125 | 19 | 22 | 13 | 20 |
| 7 | 128 | 23 | 26 | 13 | 17 |
| 123 | 106 | 14 | 18 | 14 | 20 |
| Total | 359 | 56 | 66 | 40 | 57 |

For both models in each seed, the fresh-first policy preserved the score-day selections of the expiry policy and filled six otherwise unused slots with follow-ups. Over the three seeds, logistic reviewed 14 positive rows later with the score-ranked backlog and two later with fresh-first. XGBoost reviewed 16 later with the score-ranked backlog and four later with fresh-first. The timing tradeoff differs from the eventual event-label counts. Operational validation requires actual delivery timestamps, independent event labels, and the review window available at each site.
