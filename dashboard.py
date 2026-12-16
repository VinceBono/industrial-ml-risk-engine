"""Write a benchmark dashboard that opens locally without a web server."""

import json
from pathlib import Path
from typing import Any


def write_dashboard(report: dict[str, Any], output: Path) -> Path:
    template = Path(__file__).with_name("dashboard_template.html").read_text(encoding="utf-8")
    # Keep JSON inside the inert script element even if a display label contains '<'.
    data = json.dumps(report, allow_nan=False).replace("<", r"\u003c")
    path = output / "dashboard.html"
    path.write_text(template.replace("{{BENCHMARK_JSON}}", data), encoding="utf-8")
    return path
