"""Public reports contain numeric comparison evidence only."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import evaluate
import experiment
from tools.verify_exact_parity import verify_exact_parity


FIXTURE = Path(__file__).resolve().parents[1] / "research/exact_parity_20261030"
REPORT_FIELDS = {
    "schema_version", "input_status", "observed_display_match", "strict_gate",
    "official_formula_replication", "label_exposure", "scope", "rules",
    "input_sha256", "verifier_sha256", "counts", "details",
}
DETAIL_FIELDS = {
    "date", "previous_market_date", "official_close", "computed_close",
    "official_change_pct", "computed_change_pct", "close_error", "change_error_pp",
    "level_display_match", "return_display_match", "observed_display_match",
}
COUNT_FIELDS = {"observations", "calendar_rows", "prediction_rows"} | {
    f"{kind}_{status}"
    for kind in ("numeric", "level", "return")
    for status in ("pass", "fail", "ambiguous")
}
EVALUATION_FIELDS = {
    "metric", "mae", "rmse", "bias", "dir_hit", "mae_dev", "mae_holdout",
    "level_mae", "level_mape_pct", "level_mape_scaled_pct", "level_ratio_mean",
    "level_ratio_cv", "pred_level_last", "official_level_last", "n",
}


@pytest.mark.parametrize("name", ["amount_only", "sse_price_adjusted"])
def test_numeric_report_schema(name):
    current = verify_exact_parity(
        FIXTURE / "official.csv", FIXTURE / f"predictions_{name}.csv", FIXTURE / "calendar.csv",
    )
    saved = json.loads((FIXTURE / f"{name}_report.json").read_text())
    assert saved == current
    assert set(current) == REPORT_FIELDS
    assert set(current["counts"]) == COUNT_FIELDS
    assert set(current["rules"]) == {
        "level_absolute_error", "return_absolute_error_pp", "half_unit_ties",
        "returns", "comparison_arithmetic", "diagnostic_significant_digits",
    }
    assert all(set(row) == DETAIL_FIELDS for row in current["details"])


def test_research_evaluation_and_cli_schema(monkeypatch, capsys):
    dates = ["20260105", "20260106"]
    panel = SimpleNamespace(date_index=lambda day: dates.index(day) + 1)
    monkeypatch.setattr(evaluate, "load_official", lambda: (
        dates, np.array([101.0, 102.0]), np.array([1.0, 1.0]),
    ))
    monkeypatch.setattr(evaluate, "model_series", lambda *_: np.array([100.0, 101.0, 102.0]) * 1e8)
    result = evaluate.evaluate({}, panel)
    assert set(result) == EVALUATION_FIELDS
    monkeypatch.setattr(experiment, "build_panel", lambda: panel)
    monkeypatch.setattr(experiment, "evaluate", lambda *_: result)
    monkeypatch.setattr("sys.argv", ["experiment.py", "--spec", "{}", "--no-log"])
    experiment.main()
    assert set(json.loads(capsys.readouterr().out)) == {
        "spec", "mae_dev", "mae_holdout", "rmse", "bias", "dir_hit",
        "level_mape_pct", "level_mape_scaled_pct", "level_ratio_cv",
    }
