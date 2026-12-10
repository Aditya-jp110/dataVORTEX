"""Smoke test the same CLI used by Docker Compose, using a real Redis service."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_demo(tmp_path, *args):
    return subprocess.run(
        [sys.executable, "-m", "agents.orchestrator_agent",
         "--input", "data/sample_customers.csv", *args],
        cwd=ROOT, env={**os.environ, "OUTPUT_PATH": str(tmp_path)},
        text=True, capture_output=True, timeout=120,
    )


def test_customer_demo_writes_report(tmp_path):
    result = run_demo(tmp_path, "--target", "churn_risk")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "completed successfully" in result.stdout
    reports = list(tmp_path.glob("report_*.html"))
    assert len(reports) == 1
    report = reports[0].read_text(encoding="utf-8")
    assert "Data quality" in report
    assert "Missing cells" in report


def test_unknown_target_fails_cleanly(tmp_path):
    result = run_demo(tmp_path, "--target", "not_a_column")
    assert result.returncode != 0
    assert "not_a_column" in result.stdout
    assert not list(tmp_path.glob("report_*.html"))
