"""Step 4. The model of step 2, WITHOUT any retraining, on the 9 real games.

The saved results (results/early/step4_*) were obtained with frames that had the colour leak (docs/RESULTS.md); this
script now builds clean frames, so a rerun can differ.

Model (frozen on 1 December 2026): EfficientNet-B0 ImageNet, frozen, 448x252 images (PIL bicubic), average + max
pooling, StandardScaler + logistic regression C = 1, trained on the 271 images of 2025 (practice tool, training dummy,
no HUD). Nothing is tuned on the new data.

Protocol fixed BEFORE looking at the results:
  HIT  = 1 frame at the impact time of the clips "hit champion" and "hit minion / monster"
  MISS = 1 frame at cast + 0.6 s (spell in flight) of the clips "miss"
  IDLE = all IDLE frames of the games (one every 12 s, far from any press of the Q key, in game)
  Metrics: recall per class, balanced accuracy, macro-F1, and accuracy re-weighted to the class shares of 2025
  (87 HIT / 129 IDLE / 55 MISS), to compare with the 80.1 % of step 2. 95 % CI: bootstrap over games.
Secondary analysis: predictions from cast + 0 to + 1.4 s, every 0.2 s.

Usage (GPU):
  python real_games.py frames     # decode + shrink (cache)
  python real_games.py features   # EfficientNet-B0
  python real_games.py eval
  python real_games.py probe      # diagnostic: same probe retrained on the other 8 real games (leave one game out)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

import honest_evaluation as he

sys.path.append(str(he.REPO / "bench"))
from metrics import metrics  # noqa: E402

STEP2 = he.REPO / "cache" / "step2"
CACHE = he.REPO / "cache" / "step4"
RES = he.RES


def build_frames():
    from frames import GAMES, SERIES, TRAINING_GAMES, game_frames
    CACHE.mkdir(parents=True, exist_ok=True)
    X, meta = [], []
    for d in sorted(p for p in GAMES.iterdir() if p.is_dir() and p.name[:3] in TRAINING_GAMES):
        x, m, _ = game_frames(d, d.name[:3])
        X += x
        meta += m
        print(d.name, len(X), flush=True)
    np.save(CACHE / "img_448.npy", np.stack(X))
    (CACHE / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


def extract(X):
    import timm
    import torch
    dev = "cuda"
    model = timm.create_model("efficientnet_b0.ra_in1k", pretrained=True, num_classes=0).to(dev).eval()
    cfg = timm.data.resolve_data_config({}, model=model)
    mean = torch.tensor(cfg["mean"], device=dev).view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"], device=dev).view(1, 3, 1, 1)
    avg, mx = [], []
    with torch.no_grad():
        for i in range(0, len(X), 8):
            x = torch.from_numpy(np.ascontiguousarray(X[i:i + 8])).to(dev).permute(0, 3, 1, 2).float() / 255.0
            fm = model.forward_features((x - mean) / std)
            avg.append(fm.float().mean((2, 3)).cpu().numpy())
            mx.append(fm.float().amax((2, 3)).cpu().numpy())
    return np.concatenate([np.concatenate(avg), np.concatenate(mx)], 1)


def features():
    # check: the pipeline recomputes the features of step 2 on a few images of 2025
    f = extract(np.asarray(np.load(STEP2 / "img_448.npy", mmap_mode="r")[:16]))
    ref = np.load(STEP2 / "feat_efficientnet_b0_448.npz")
    r = np.concatenate([ref["avg"][:16], ref["max"][:16]], 1)
    print("check on 2025 images: max gap", float(np.abs(f - r).max()), "max reference value", float(np.abs(r).max()))
    F = extract(np.load(CACHE / "img_448.npy", mmap_mode="r"))
    assert np.isfinite(F).all()
    np.save(CACHE / "feat_448_avgmax.npy", F)


def model_2025():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    ref = np.load(STEP2 / "feat_efficientnet_b0_448.npz")
    y = np.load(STEP2 / "meta.npz")["y"]
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(np.concatenate([ref["avg"], ref["max"]], 1), y)


def ci_by_game(y, p, g, key, n=2000, seed=0):
    rng, games, vals = np.random.default_rng(seed), np.unique(g), []
    for _ in range(n):
        idx = np.concatenate([np.where(g == k)[0] for k in rng.choice(games, len(games))])
        if all((y[idx] == i).any() for i in range(3)):
            vals.append(metrics(y[idx], p[idx])[key])
    return [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)]


def with_counts(y, p):
    return {"n": {c: int((y == i).sum()) for i, c in enumerate(he.CLASSES)}} | metrics(y, p)


def evaluate():
    meta = json.loads((CACHE / "meta.json").read_text(encoding="utf-8"))
    proba = model_2025().predict_proba(np.load(CACHE / "feat_448_avgmax.npy"))
    np.save(RES / "step4_2025_model_proba.npy", proba)
    out = analyse(meta, proba)
    (RES / "step4_2025_model.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["main"], indent=1))


def analyse(meta, proba):
    pred = proba.argmax(1)
    role = np.array([m["role"] for m in meta])
    verdict = np.array([m["verdict"] for m in meta])
    game = np.array([m["game"] for m in meta])
    sel = np.isin(role, ["impact", "miss", "idle"])
    y = np.array([{"impact": 0, "idle": 1, "miss": 2}[r] for r in role[sel]])
    p, g = pred[sel], game[sel]
    m = with_counts(y, p)
    for key in ("balanced_accuracy", "accuracy_2025_weights", "macro_f1"):
        m[f"ci95_{key}"] = ci_by_game(y, p, g, key)
    out = {"main": m}
    for v, name in (("hit_champion", "champion"), ("hit_minion_monster", "minion_monster")):
        s = (role == "impact") & (verdict == v)
        out[f"hit_recall_{name}"] = {"n": int(s.sum()), "recall": float(np.mean(pred[s] == 0))}
    out["per_game"] = {k: with_counts(y[g == k], p[g == k]) for k in np.unique(g).tolist()}
    # share of each prediction against the time since the cast
    series = {}
    for v in ("hit_champion", "hit_minion_monster", "miss", "no_cast"):
        series[v] = {}
        for o in [round(0.2 * k, 1) for k in range(8)]:
            s = (role == f"series_{o:.1f}") & (verdict == v)
            if s.any():
                series[v][f"{o:.1f}"] = {c: round(float(np.mean(pred[s] == i)), 3) for i, c in enumerate(he.CLASSES)} | {"n": int(s.sum())}
    out["series"] = series
    return out


def probe():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from data import make_labels
    meta = json.loads((CACHE / "meta.json").read_text(encoding="utf-8"))
    y = make_labels(meta)[1]
    s = y >= 0
    F, y, g = np.load(CACHE / "feat_448_avgmax.npy")[s], y[s], np.array([m["game"] for m in meta])[s]
    p = np.full(len(y), -1)
    for k in np.unique(g):
        te = g == k
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced"))
        p[te] = clf.fit(F[~te], y[~te]).predict(F[te])
    print(json.dumps(with_counts(y, p), indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["frames", "features", "eval", "probe"])
    {"frames": build_frames, "features": features, "eval": evaluate, "probe": probe}[ap.parse_args().mode]()
