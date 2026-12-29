"""Frozen numeric candidates remain independently replayable without Git history."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


RUN = Path(__file__).resolve().parents[1] / "autoresearch/loop-261121-2039"


def test_candidate_catalogue_matches_ledger():
    catalogue = json.loads((RUN / "candidates/manifest.json").read_text())
    with (RUN / "loop-results.tsv").open() as stream:
        rows = list(csv.DictReader((line for line in stream if not line.startswith("#")), delimiter="\t"))
    assert set(catalogue["candidates"]) == {row["candidate"] for row in rows}
    assert set(catalogue["candidates"].values()) == set(catalogue["sha256"])
    archived = {row["candidate"]: row for row in catalogue["archived_candidates"]}
    assert len(archived) == 47
    for row in rows:
        assert archived[row["candidate"]]["model"] == catalogue["candidates"][row["candidate"]]
        assert archived[row["candidate"]]["spec"] == json.loads(row["spec"])
    assert all(row["model"] in catalogue["sha256"] for row in archived.values())
    for name, expected in catalogue["sha256"].items():
        assert hashlib.sha256((RUN / "candidates" / name).read_bytes()).hexdigest() == expected


@pytest.mark.parametrize("name", ["model_v1", "model_v2", "model_v3", "model_v4"])
def test_candidate_constant_turnover_fixed_point(name, tmp_path):
    spec = importlib.util.spec_from_file_location(name, RUN / "candidates" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    panel = SimpleNamespace(
        close=np.full((5, 2), 10.0),
        float_shares=np.full((5, 2), 1000.0),
        vol_shares=np.full((5, 2), 10.0),
        board=np.array(["main_a", "growth_a"]),
        codes=np.array(["600001.SH", "300001.SZ"]),
    )
    actual = module.predict(panel, {"decay": 0.5}, tmp_path)
    expected = 20000.0 * 0.01 / (1 - 0.5 * (1 - 0.01))
    np.testing.assert_allclose(actual, np.full(5, expected), rtol=1e-12, atol=0)


def test_replay_rejects_changed_ledger_spec_before_loading_market(monkeypatch, tmp_path):
    import shutil

    spec = importlib.util.spec_from_file_location("candidate_replay", RUN / "replay.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    run = tmp_path / "run"
    shutil.copytree(RUN, run, ignore=shutil.ignore_patterns("__pycache__"))
    with (run / "loop-results.tsv").open() as stream:
        rows = list(csv.DictReader((line for line in stream if not line.startswith("#")), delimiter="\t"))
    changed = json.loads(rows[0]["spec"])
    changed["candidate_note"] = "changed"
    rows[0]["spec"] = json.dumps(changed)
    with (run / "loop-results.tsv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    monkeypatch.setattr(module, "RUN", run)
    monkeypatch.setattr(module, "INPUT_HASHES", {})
    monkeypatch.setattr(module, "build_panel", lambda: pytest.fail("changed ledger reached market inputs"))
    monkeypatch.setattr("sys.argv", ["replay.py", "--extra", str(tmp_path)])
    with pytest.raises(ValueError, match="does not match"):
        module.main()
