"""Render the benchmark's calibration and TreeSHAP diagnostics without a display server."""

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402


def save_diagnostics(report: dict[str, Any], output: Path) -> None:
    sites = report["sites"]
    variants = (
        ("xgboost_raw", "Raw XGBoost", "#2875A5"),
        ("xgboost_calibrated", "Calibrated XGBoost", "#B4502B"),
    )
    axis_limit = min(
        1.0,
        max(
            0.2,
            1.08
            * max(
                max(cell["mean_probability"], cell["observed_rate"])
                for site in sites
                for method, _, _ in variants
                for cell in site["models"][method]["reliability"]
            ),
        ),
    )
    figure, axes = plt.subplots(
        2, 3, figsize=(12, 7), sharex=True, sharey=True, layout="constrained"
    )
    for axis, site in zip(axes.flat, sites):
        axis.plot([0, axis_limit], [0, axis_limit], linestyle="--", color="#777777", linewidth=0.8)
        for method, label, color in variants:
            cells = site["models"][method]["reliability"]
            axis.plot(
                [cell["mean_probability"] for cell in cells],
                [cell["observed_rate"] for cell in cells],
                "o-",
                label=label,
                color=color,
            )
        axis.set(
            title=f"{site['site'].replace('_', ' ').title()} ({site['test']['events']} events)",
            xlim=(0, axis_limit),
            ylim=(0, axis_limit),
        )
        axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.grid(alpha=0.2)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    figure.suptitle("Synthetic fleet risk | Future-period reliability at unseen sites")
    figure.supxlabel("Mean predicted probability within bin")
    figure.supylabel("Observed event rate within bin")
    figure.savefig(output / "reliability.png", dpi=160)
    plt.close(figure)

    sample_sizes = [site["shap_sample_rows"] for site in sites]
    importance = sorted(
        (
            np.average(
                [site["mean_absolute_shap_raw_margin"][name] for site in sites],
                weights=sample_sizes,
            ),
            name,
        )
        for name in sites[0]["mean_absolute_shap_raw_margin"]
    )
    figure, axis = plt.subplots(figsize=(8, 3.5), layout="constrained")
    axis.barh(
        [name.replace("_", " ") for _, name in importance],
        [value for value, _ in importance],
        color="#2875A5",
    )
    axis.set(
        title=f"XGBoost feature contributions | {sum(sample_sizes):,} synthetic test rows",
        xlabel="Mean absolute TreeSHAP contribution (raw log-odds)",
    )
    axis.grid(axis="x", alpha=0.2)
    figure.savefig(output / "tree-shap.png", dpi=160)
    plt.close(figure)
