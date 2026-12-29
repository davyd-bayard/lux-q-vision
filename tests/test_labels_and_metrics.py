"""Label rules and metrics, on a few made-up clips and on the published labels (results/meta_public.json)."""
import json
from pathlib import Path

import numpy as np
from data import FOLDS, make_labels, mask_hud
from metrics import balanced_accuracy, cast_auc, control, holdout_report, metrics

REPO = Path(__file__).resolve().parent.parent
META = json.loads((REPO / "results" / "meta_public.json").read_text(encoding="utf-8"))


def clip(name, verdict, impact=None):
    """Rows of one made-up cast at t = 1.0 s: 8 series frames, the impact or miss frame if any, the before_cast frame."""
    rows = [{"game": "p01", "clip": name, "verdict": verdict, "role": f"series_{0.2 * k:.1f}", "t": 1 + 0.2 * k} for k in range(8)]
    if impact:
        rows.append({"game": "p01", "clip": name, "verdict": verdict, "role": "impact", "t": impact})
    if verdict == "miss":
        rows.append({"game": "p01", "clip": name, "verdict": verdict, "role": "miss", "t": 1.6})
    return rows + [{"game": "p01", "clip": name, "verdict": verdict, "role": "before_cast", "t": 0.0}]


def test_label_rules():
    meta = clip("q1", "hit_champion", 1.45) + clip("q2", "miss") + clip("q3", "no_cast") + clip("q4", "hit_champion")
    tr, te = make_labels(meta)
    got = lambda y, c: {m["role"]: int(v) for m, v in zip(meta, y) if m["clip"] == c and v >= 0}
    assert got(tr, "q1") == {"series_0.4": 0, "series_0.6": 0, "impact": 0}          # impact - 0.1 ... + 0.3 s
    assert got(tr, "q2") == {f"series_{o}": 2 for o in ("0.4", "0.6", "0.8", "1.0")}
    assert got(tr, "q3") == {} and got(tr, "q4") == {}                              # no impact time: not used
    assert got(te, "q1") == {"impact": 0} and got(te, "q2") == {"miss": 2} and got(te, "q4") == {}


def test_published_dataset():
    tr, te = make_labels(META)
    assert len(META) == 4766 and sum(m["role"] == "before_cast" for m in META) == 374
    assert np.bincount(tr[tr >= 0]).tolist() == [749, 652, 442] and np.bincount(te[te >= 0]).tolist() == [247, 652, 111]
    ctl = np.array([m["role"] in ("before_cast", "idle_keyframe") for m in META])
    assert ctl.sum() == 374 + 401 and (tr[ctl] == -1).all() and (te[ctl] == -1).all()   # controls are never used
    assert {m["game"] for m in META} == {g for f in FOLDS for g in f}               # the held-out game is not there


def test_metrics():
    y = np.array([0, 0, 1, 1, 1, 2])
    p = np.array([0, 2, 1, 1, 0, 2])
    r = metrics(y, p)
    assert r["recall"] == {"HIT": 0.5, "IDLE": 2 / 3, "MISS": 1.0}
    assert abs(r["balanced_accuracy"] - 13 / 18) < 1e-12 and balanced_accuracy(y, p) == r["balanced_accuracy"]
    assert r["confusion"] == [[1, 0, 1], [1, 2, 0], [0, 0, 1]]


def test_cast_auc_and_control():
    meta = clip("q1", "hit_champion", 1.5) + clip("q2", "miss")
    P = np.full((len(meta), 3), 0.1)
    P[3, 0] = 0.9
    P[-1, 1] = 0.8
    assert cast_auc(meta, P) == (1.0, 2)
    assert control(meta, P, "before_cast") == [1, 2]


def test_holdout_report_runs():
    meta = [{**m, "game": "p10"} for m in META if m["game"] == "p03"]
    y = make_labels(meta)[1]
    P = [np.eye(3)[np.maximum(y, 0)]] * 3
    r = holdout_report(meta, P)
    assert r["balanced_accuracy"] == 1.0 and r["ci95_within_game"] == [1.0, 1.0] and r["n"] == np.bincount(y[y >= 0]).tolist()


def test_hud_mask():
    X = np.zeros((2, 252, 448, 3), np.uint8)
    M = mask_hud(X)
    assert not X.any() and (M[:, 210, 200] == 114).all() and (M[:, 5] == 114).all() and not M[:, 100, 200].any()
