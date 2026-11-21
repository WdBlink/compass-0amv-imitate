"""Rescore the run ledger using frozen numeric candidates without checking out Git history."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import importlib.util
import sys

RUN = Path(__file__).resolve().parent
REPO = RUN.parents[1]
sys.path.insert(0, str(REPO / "research/autoresearch"))

import numpy as np
from evaluate import load_official
from model import daily_change_pct
from panel import build_panel
EXTRA = Path.home() / 'Data/datasets/derived/compass-0amv/autoresearch-261121-2039'
INPUT_HASHES = {
    'blocks.npz': '6cadc8aa101d29047492a45b41b519d794a8804fa653c9a70bee6f5b8214d611',
    'lifecycle.npz': 'e8aaf0c268009d747900e7a1d646804bd68d3844a65d1998fc7f772c9020f4d8',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extra', type=Path, default=EXTRA, help='local market-only supplemental input directory')
    args = parser.parse_args()
    for name, expected in INPUT_HASHES.items():
        if hashlib.sha256((args.extra / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'{name}: supplement differs from the frozen input')
    with (RUN / 'loop-results.tsv').open() as log:
        rows = list(csv.DictReader((line for line in log if not line.startswith('#')), delimiter='\t'))
    handoff = json.loads((RUN / 'handoff.json').read_text())
    expected_rounds = list(range(handoff['config']['budget'] + 1))
    if [int(row['iteration']) for row in rows] != expected_rounds:
        raise ValueError('missing, duplicate or out-of-order experiment row')
    if len({row['candidate'] for row in rows}) != len(rows):
        raise ValueError('each experiment must name its own immutable candidate identifier')
    selected = rows[handoff['selected_iteration']]
    if selected['status'] != 'keep' or selected['candidate'] != handoff['selected_candidate']:
        raise ValueError('selected experiment does not match the handoff')
    catalogue = json.loads((RUN / "candidates/manifest.json").read_text())
    if set(catalogue["candidates"]) != {row["candidate"] for row in rows}:
        raise ValueError("candidate catalogue does not cover the run ledger")
    archived = {row["candidate"]: row for row in catalogue["archived_candidates"]}
    if any(row["candidate"] not in archived or
           archived[row["candidate"]]["model"] != catalogue["candidates"][row["candidate"]] or
           archived[row["candidate"]]["spec"] != json.loads(row["spec"]) for row in rows):
        raise ValueError("run ledger does not match frozen candidate specifications")
    modules = {}
    for name, expected in catalogue["sha256"].items():
        path = RUN / "candidates" / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("numeric candidate differs from its frozen snapshot")
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        modules[name] = module
    panel = build_panel()
    dates, official, changes = load_official()
    indices = np.array([panel.date_index(day) for day in dates])
    if len(set(dates)) != 64 or dates != sorted(dates) or not (indices > 0).all() or not (np.diff(indices) == 1).all():
        raise ValueError("official observations must cover the recorded contiguous window")
    for row in rows:
        module = modules[catalogue["candidates"][row["candidate"]]]
        levels = module.predict(panel, json.loads(row["spec"]), args.extra)
        predicted = daily_change_pct(levels)[indices]
        if not np.isfinite(predicted).all():
            raise ValueError("candidate returned nonfinite daily changes")
        errors = np.abs(predicted - changes)
        ratio = official / (levels[indices] / 1e8)
        actual = dict(n=len(indices), metric=float(errors.mean()), dev=float(errors[:32].mean()),
                      holdout=float(errors[32:].mean()), cv=float(ratio.std() / ratio.mean()))
        for field, saved in [("metric", "metric"), ("dev", "mae_dev"), ("holdout", "mae_holdout"), ("cv", "level_ratio_cv")]:
            if not math.isclose(actual[field], float(row[saved]), rel_tol=0, abs_tol=1e-9):
                raise ValueError(f"iteration {row['iteration']}: numeric mismatch for {saved}")
    print(f'{len(rows)} rows reproduced on all 64 dates (tolerance 1e-9).')


if __name__ == '__main__':
    main()
