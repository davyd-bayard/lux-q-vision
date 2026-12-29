"""Metrics. Main one: balanced accuracy (mean of the three recalls)."""
from collections import defaultdict

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

from data import CLASSES, FOLDS

WEIGHTS_2025 = {"HIT": 87, "IDLE": 129, "MISS": 55}          # class counts of the 2025 practice tool set


def metrics(y, p):
    rec = {c: float(np.mean(p[y == i] == i)) for i, c in enumerate(CLASSES)}
    return {
        "recall": rec,
        "balanced_accuracy": float(np.mean(list(rec.values()))),
        "accuracy_2025_weights": float(sum(WEIGHTS_2025[c] * rec[c] for c in CLASSES) / sum(WEIGHTS_2025.values())),
        "macro_f1": float(f1_score(y, p, labels=[0, 1, 2], average="macro", zero_division=0)),
        "confusion": [[int(((y == i) & (p == j)).sum()) for j in range(3)] for i in range(3)],
    }


def balanced_accuracy(y, p):
    """Same value as metrics(y, p)["balanced_accuracy"], without the rest (used inside the bootstraps)."""
    return float(np.mean([float(np.mean(p[y == i] == i)) for i in range(3)]))


def game_ci(y, p, g, n=2000, seed=0):
    """95 % CI of the balanced accuracy, resampling whole games (not frames)."""
    rng, games, v = np.random.default_rng(seed), np.unique(g), []
    for _ in range(n):
        idx = np.concatenate([np.where(g == k)[0] for k in rng.choice(games, len(games))])
        if all((y[idx] == i).any() for i in range(3)):           # a draw that lacks one of the classes is dropped
            v.append(balanced_accuracy(y[idx], p[idx]))
    return [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]


def cast_auc(meta, proba):
    """Hit vs miss, one score per cast: max of P(HIT) over the 8 frames from cast to cast + 1.4 s."""
    seq, lab = defaultdict(dict), {}
    for i, m in enumerate(meta):
        if m["role"].startswith("series_") and m["verdict"] in ("hit_champion", "hit_minion_monster", "miss"):
            k = (m["game"], m["clip"])
            seq[k][m["role"]] = i
            lab[k] = m["verdict"]
    # only the casts whose 8 frames exist and were all predicted
    keys = [k for k in seq if len(seq[k]) == 8 and np.isfinite(proba[list(seq[k].values())]).all()]
    y = np.array([lab[k] != "miss" for k in keys], int)
    s = np.array([proba[list(seq[k].values()), 0].max() for k in keys])
    return float(roc_auc_score(y, s)), len(keys)


CONTROLS = ("before_cast", "idle_keyframe")


def control(meta, proba, role):
    """Frames without a Q that are kept out of training and of the main metric. [called IDLE, total]
    before_cast comes from the same clips as HIT and MISS: a share far below the IDLE recall would mean that the model
    separates sources of images, not actions."""
    q = np.array([m["role"] == role for m in meta]) & np.isfinite(proba).all(1)
    return [int((proba[q].argmax(1) == 1).sum()), int(q.sum())]


def report(meta, proba, y_test):
    """Everything published for one set of cross-validated probabilities."""
    g = np.array([m["game"] for m in meta])
    s = (y_test >= 0) & np.isfinite(proba).all(1)
    p = proba[s].argmax(1)
    r = metrics(y_test[s], p)
    r["ci95_balanced_accuracy"] = game_ci(y_test[s], p, g[s])
    r["per_fold"] = [metrics(y_test[s & np.isin(g, f)], proba[s & np.isin(g, f)].argmax(1))["balanced_accuracy"]
                     for f in FOLDS]
    r["cast_auc"], r["n_casts"] = cast_auc(meta, proba)
    for role in CONTROLS:
        k, n = control(meta, proba, role)
        if n:
            r[role] = {"n": n, "idle_share": k / n}
    return r


def holdout_report(meta, P):
    """Held-out game, or several held-out games pooled. P: one probability array per seed. The ensemble is their mean.

    CI: bootstrap over clips (HIT, MISS) and over blocks of 5 consecutive IDLE frames, inside each game. It describes
    the uncertainty INSIDE the games given, not between games.
    """
    y = np.array([{"impact": 0, "idle": 1, "miss": 2}.get(m["role"], -1) for m in meta])
    s = y >= 0
    # resampling unit: the clip for HIT and MISS; for IDLE, a block of 5 consecutive frames (file number // 5)
    grp = np.array([f"{m['game']}/" + (m["clip"] if not m["role"].startswith("idle") else f"idle{int(m['clip'][1:4]) // 5}")
                    for m in meta])
    E = np.mean(P, 0)
    r = metrics(y[s], E[s].argmax(1))
    rng, vals = np.random.default_rng(0), []
    G, ys, ps = grp[s], y[s], E[s].argmax(1)
    parts = [np.unique(G[ys == i]) for i in range(3)]           # units of each class: resampled class by class
    rows = {k: np.where(G == k)[0] for k in np.unique(G)}
    for _ in range(4000):
        idx = np.concatenate([rows[k] for p in parts for k in rng.choice(p, len(p))])
        vals.append(balanced_accuracy(ys[idx], ps[idx]))
    r["ci95_within_game"] = [round(float(q), 3) for q in np.percentile(vals, [2.5, 97.5])]
    r["seeds"] = [metrics(ys, p[s].argmax(1))["balanced_accuracy"] for p in P]
    r["cast_auc"], r["n_casts"] = cast_auc(meta, E)
    r["n"] = np.bincount(ys, minlength=3).tolist()
    for t in ("hit_champion", "hit_minion_monster"):
        q = np.array([m["role"] == "impact" and m["verdict"] == t for m in meta])
        r[f"recall_{t}"] = [int((E[q].argmax(1) == 0).sum()), int(q.sum())]
    for role in CONTROLS:
        r[role] = control(meta, E, role)
    return r
