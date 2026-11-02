"""Independent synthetic scorer fixtures, not an official-formula reference solution."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from validation.verify_exact_parity import main, verify_exact_parity


DATES = ["2026-07-24", "2026-07-27", "2026-07-28", "2026-07-29"]


def write(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header.split(","))
        writer.writerows(rows)


@pytest.fixture
def inputs(tmp_path):
    paths = [tmp_path / name for name in ("official.csv", "predictions.csv", "calendar.csv")]
    write(paths[0], "date,official_close,official_change_pct",
          [(DATES[1], "101", "1"), (DATES[3], "1e2", "0")])
    write(paths[1], "date,computed_close", zip(DATES, ("100", "101", "100", "100")))
    write(paths[2], "date", [(day,) for day in DATES])
    return paths


def replace(path, old, new):
    path.write_text(path.read_text().replace(old, new))


def test_independent_sparse_path_and_hashes(inputs):
    report = verify_exact_parity(*inputs)
    assert report["strict_gate"] == report["observed_display_match"] == "pass"
    assert report["details"][0]["computed_change_pct"] == "1"
    assert report["details"][0]["previous_market_date"] == DATES[0]
    assert report["counts"]["numeric_pass"] == 2
    assert report["official_formula_replication"] == "not_established"
    assert "forbidden" in report["label_exposure"]["solver_use"]
    assert report["input_sha256"]["official"] == hashlib.sha256(inputs[0].read_bytes()).hexdigest()
    assert str(inputs[0].parent) not in json.dumps(report)
    assert verify_exact_parity(*inputs) == report


@pytest.mark.parametrize("wrong", ["-1", "100", "0.01"])
def test_sign_unit_and_internally_consistent_wrong_values(inputs, wrong):
    replace(inputs[0], ",1\n", "," + wrong + "\n")
    report = verify_exact_parity(*inputs)
    assert report["strict_gate"] == "fail"
    assert report["counts"]["return_fail"] >= 1


def test_uniformly_wrong_levels_even_when_returns_correct(inputs):
    write(inputs[1], "date,computed_close", zip(DATES, ("200", "202", "200", "200")))
    report = verify_exact_parity(*inputs)
    assert report["counts"]["level_fail"] == 2
    assert report["counts"]["return_pass"] == 2
    assert report["strict_gate"] == "fail"


def test_return_is_independent_of_sparse_official_levels(inputs):
    replace(inputs[0], ",0\n", ",1\n")
    report = verify_exact_parity(*inputs)
    assert report["counts"]["level_pass"] == 2
    assert report["details"][0]["computed_change_pct"] == "1"
    assert report["counts"]["return_fail"] == 1
    assert report["strict_gate"] == "fail"


@pytest.mark.parametrize("close,change,raw,status,field", [
    ("100.0", "0.05", "100.05", "ambiguous", "level_display_match"),
    ("100.0", "0.00", "100.005", "ambiguous", "return_display_match"),
    ("100.0", "-0.05", "99.95", "ambiguous", "level_display_match"),
    ("100.0", "0.00", "99.995", "ambiguous", "return_display_match"),
    ("100.0", "0.05", "100.049999999999999999999999999999999999999", "pass", "level_display_match"),
    ("100.0", "0.05", "100.050000000000000000000000000000000000001", "fail", "level_display_match"),
])
def test_exact_open_rounding_intervals(inputs, close, change, raw, status, field):
    write(inputs[0], "date,official_close,official_change_pct", [(DATES[1], close, change)])
    write(inputs[1], "date,computed_close", [(DATES[0], "100"), (DATES[1], raw)])
    report = verify_exact_parity(*inputs)
    assert report["details"][0][field] == report["strict_gate"] == status


@pytest.mark.parametrize("index", [0, 1, 2])
@pytest.mark.parametrize("fault", ["duplicate", "unsorted", "invalid_date", "empty", "header_only", "extra_column"])
def test_invalid_dates_and_structure(inputs, index, fault):
    path = inputs[index]
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.reader(stream))
    if fault == "duplicate":
        rows.append(rows[-1])
    elif fault == "unsorted":
        rows[1:] = rows[:0:-1]
    elif fault == "invalid_date":
        rows[1][0] = "2026-02-30"
    elif fault == "empty":
        rows[1][0] = ""
    elif fault == "header_only":
        rows = rows[:1]
    else:
        rows[0].append("claimed_return")
        for row in rows[1:]:
            row.append("5.00")
    write(path, ",".join(rows[0]), rows[1:])
    with pytest.raises(ValueError):
        verify_exact_parity(*inputs)


@pytest.mark.parametrize("bad", ["NaN", "Infinity", "", "0", "-1", "1.001"])
def test_official_levels_must_be_finite_positive_and_on_grid(inputs, bad):
    replace(inputs[0], "101", bad)
    with pytest.raises(ValueError):
        verify_exact_parity(*inputs)


@pytest.mark.parametrize("bad", ["NaN", "Infinity", "", "-100", "-101", "0.001"])
def test_official_returns_must_be_finite_above_minus_100_and_on_grid(inputs, bad):
    replace(inputs[0], ",1\n", "," + bad + "\n")
    with pytest.raises(ValueError):
        verify_exact_parity(*inputs)


@pytest.mark.parametrize("bad", ["NaN", "Infinity", "", "0", "-1"])
def test_predictions_require_finite_positive_levels(inputs, bad):
    replace(inputs[1], ",101\n", "," + bad + "\n")
    with pytest.raises(ValueError):
        verify_exact_parity(*inputs)


@pytest.mark.parametrize("fault", ["missing_predecessor", "missing_middle", "extra_date", "unknown_date"])
def test_prediction_calendar_coverage(inputs, fault):
    if fault == "missing_predecessor":
        replace(inputs[1], f"{DATES[0]},100\n", "")
    elif fault == "missing_middle":
        replace(inputs[1], f"{DATES[2]},100\n", "")
    elif fault == "extra_date":
        inputs[2].write_text(inputs[2].read_text() + "2026-07-30\n")
        inputs[1].write_text(inputs[1].read_text() + "2026-07-30,100\n")
    else:
        replace(inputs[1], DATES[1], "2026-07-25")
    with pytest.raises(ValueError):
        verify_exact_parity(*inputs)


def test_calendar_requires_first_predecessor_but_accepts_contiguous_warmup(inputs):
    replace(inputs[1], "date,computed_close\n", "date,computed_close\n2026-07-23,100\n")
    replace(inputs[2], "date\n", "date\n2026-07-23\n")
    assert verify_exact_parity(*inputs)["strict_gate"] == "pass"
    for path in inputs[1:]:
        with path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.reader(stream))
        write(path, ",".join(rows[0]), rows[3:])
    with pytest.raises(ValueError, match="preceding market day"):
        verify_exact_parity(*inputs)


def test_cli_from_unrelated_directory_and_exit_codes(inputs, tmp_path):
    script = Path(__file__).resolve().parent / "validation" / "verify_exact_parity.py"
    output = tmp_path / "report.json"
    args = [flag for pair in zip(("--official", "--predictions", "--calendar"), map(str, inputs)) for flag in pair]
    args += ["--output", str(output)]
    result = subprocess.run([sys.executable, str(script), *args], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(output.read_text())["strict_gate"] == "pass"
    replace(inputs[0], ",1\n", ",2\n")
    assert main(args) == 1
    replace(inputs[0], ",2\n", ",NaN\n")
    assert main(args) == 2
    assert json.loads(output.read_text())["input_status"] == "invalid"
    before = inputs[0].read_bytes()
    assert main(args[:-1] + [str(inputs[0])]) == 2
    assert inputs[0].read_bytes() == before
