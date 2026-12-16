# Future-period evaluation at unseen sites

## Design

The simulation assigns vehicles to six fictional site profiles. Daily workload, impact reporting
rate, temperature, and conditional event risk vary by site. Vehicle age, weekly usage, and seasonality
make observations within a vehicle dependent. In the shifted scenario, workload and baseline event
log-odds change after the forecast boundary. The control keeps the same seed and removes that change.

| Input | Observation at end of day `t` |
| --- | --- |
| `hours_7d` | Hours in motion from days `t-6` through `t` |
| `impacts_7d` | Count of recorded lower-severity impacts over the same seven days |
| `age` | Vehicle age in years |
| `temperature` | Simulated sensor reading in degrees Celsius |
| `target` | High-severity event on day `t+1` |

```mermaid
flowchart TD
    A[Simulated histories] --> B[Site and time folds]
    B --> C[Train on other sites]
    C --> D[Calibrate on later days]
    D --> E[Test on unseen future site]
    E --> F[Metrics and diagnostics]
    A --> G[Fit pooled demo model]
    G --> H[Versioned model bundle]
    H --> I[Local scoring API]
```

Each fold uses the same chronological cutoffs. With 180 simulated days the default train origins
are 6–105, calibration origins are 107–141, and test origins are 143–178. The gaps protect the
next-day label boundary. Earlier observations from the held-out site can form that site's rolling
input features. Its rows are excluded from both training and calibration.

The constant baseline predicts training prevalence. Models compare scaled logistic regression,
XGBoost, and XGBoost with sigmoid calibration fitted on the middle period. A model's review threshold
is its validation score's 90th percentile by default. The report gives the actual share flagged,
precision, and recall on the test site. Ties can change the share flagged even in validation.

A second policy ranks the same scores within each site-day and selects up to three records
by default. That is 10% of the default 30 vehicles at each site. The cap is a fixed count,
so the selected fraction can change with incoming volume. Ties are resolved by a deterministic
day-and-vehicle hash. Both policies select records before event labels are used to measure capture.

## Reference run

Seed 42, 180 vehicles, 180 simulated days, and Python 3.12 with the Linux constraints.
Every site contributed 1,080 future predictions. AP means average precision.

| Held-out site | Events | Prevalence | Logistic AP | Raw XGBoost AP | Calibrated Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| Assembly | 26 | 2.41% | 0.0383 | 0.0392 | 0.02344 |
| Cold storage | 16 | 1.48% | 0.0221 | 0.0238 | 0.01461 |
| Cross-dock | 125 | 11.57% | 0.1935 | 0.1525 | 0.10864 |
| Parts | 8 | 0.74% | 0.0125 | 0.0150 | 0.00737 |
| Staging | 26 | 2.41% | 0.0929 | 0.0609 | 0.02341 |
| Yard | 25 | 2.31% | 0.0530 | 0.0393 | 0.02259 |

The cross-dock event rate rose from 5.65% in the control to 11.57% in the shifted run.
There, calibrated XGBoost flagged 27.22% of records despite a nominal 10% validation review
target. Logistic regression ranked cross-dock events better and had a lower Brier score
(0.10576). Calibration reduced the cross-dock XGBoost Brier score by 0.000124.
The paired vehicle bootstrap interval was −0.000213 to −0.000030. The other site intervals
included zero.

## Fixed-capacity review results

The shifted cross-dock was evaluated over three seeds with the same three-record daily cap.
Both policies below use calibrated XGBoost scores except for the last column.

| Seed | Events | Cutoff reviews | Cutoff peak per day | Cutoff events captured | Capped reviews | Capped events captured | Logistic events at the same cap |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | 128 | 122 | 9 | 21 | 108 | 20 | 29 |
| 42 | 125 | 294 | 17 | 47 | 108 | 21 | 24 |
| 123 | 106 | 603 | 23 | 79 | 108 | 19 | 16 |

At seed 42 the cap increased the event share among reviewed rows from 15.99% to 19.44% and
reduced event recall from 37.60% to 16.80%. The capped policy uses a smaller review budget,
so compare logistic and XGBoost at the same cap when choosing a model for that workload.
Each day's original queue assumes scores are available together. The optional
[late-score replay](late-score-replay.md) measures the effect of delivery timing while
holding the score and review capacity fixed.

## Interpreting diagnostics

- Average precision summarizes ranking. Compare it to the test site's event rate.
- Brier is the average squared probability error. A reliability diagram compares mean predicted
  probability with observed event rate within shared probability intervals. The report includes
  the row count per bin and expected calibration error.
- The paired interval resamples groups of test predictions by vehicle with the fitted
  models fixed. It reflects within-site sampling, conditional on this simulator and these fits.
- Batch drift compares test feature distributions with historical training bins. Score drift
  uses validation scores as its reference. Jensen–Shannon distance is zero for identical
  binned distributions and one for disjoint distributions. A gap can reflect a different mix of
  vehicles, a site effect, or a time change. It does not identify a cause or set an alert threshold.
- TreeSHAP checks that the signed contributions plus the bias term reconstruct the model margin.
  The plot summarizes absolute contributions on up to 300 sampled test rows per site. The units
  are raw log-odds. Feature dependence and simulator assumptions may affect how importance is split.

The source generates its own event labels. Reported uncertainty applies to one specification and
one seed. Small event counts make several site-level estimates noisy. Operational validation
would require audited event definitions, representative telemetry and policy review.
The demo artifact is trained on pooled synthetic training and calibration rows. Its purpose is to
exercise the serving workflow. The held-out fold results measure the benchmark protocol.

## References

- [scikit-learn probability calibration](https://scikit-learn.org/stable/modules/calibration.html)
- [XGBoost model persistence](https://xgboost.readthedocs.io/en/stable/tutorials/saving_model.html)
