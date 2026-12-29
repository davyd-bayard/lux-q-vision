"""Recomputes every published number from the saved probabilities. No image and no GPU needed.

  python summarize.py         current results -> results/summary.json
                              results/cv/ (benchmark), results/hud_mask/, results/hard_negatives/ (variants),
                              results/holdout/ (game p10)
  python summarize.py --v1    first version, with the COLOUR LEAK (docs/RESULTS.md) -> results/v1_leaky/summary.json
                              results/early/ (steps 4 and 5) and results/v1_leaky/ (benchmark). Kept for the record.

Labels: results/meta_public.json. One JSON + one .npy per model and seed.
Published figure per model = mean over the seeds. Ensemble = mean of the probabilities of the seeds, given apart.
Paired comparison of the first two models: bootstrap over games on the difference between their ensembles.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from data import CLASSES, make_labels
from metrics import CONTROLS, balanced_accuracy, control, holdout_report, metrics, report

RESULTS = Path(__file__).resolve().parent.parent / "results"


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def model_summary(meta, y_test, runs, probas):
    """runs: saved JSON results (finetune part), probas: matching arrays. Returns (summary, ensemble array)."""
    fresh = [report(meta, p, y_test) for p in probas]
    for r, f in zip(runs, fresh):        # the saved JSON must match what the arrays give
        assert abs(r["balanced_accuracy"] - f["balanced_accuracy"]) < 1e-9, "JSON and probabilities disagree"
    E = np.mean(probas, 0)
    e = report(meta, E, y_test)
    controls = {f"{r}_called_idle": control(meta, E, r) for r in CONTROLS}
    acc = [x["balanced_accuracy"] for x in fresh]
    return {
        "accuracy": [round(x, 6) for x in acc],
        "mean": round(float(np.mean(acc)), 6),
        "std": round(float(np.std(acc, ddof=1)), 6) if len(acc) > 1 else None,
        "mean_recall": {c: round(float(np.mean([x["recall"][c] for x in fresh])), 6) for c in CLASSES},
        "mean_cast_auc": round(float(np.mean([x["cast_auc"] for x in fresh])), 4),
        "cast_auc": [round(x["cast_auc"], 4) for x in fresh],
        "per_fold": [[round(v, 3) for v in x["per_fold"]] for x in fresh],
        "ci95": [x["ci95_balanced_accuracy"] for x in fresh],
        "ensemble": {k: e[k] for k in ("balanced_accuracy", "recall", "confusion", "ci95_balanced_accuracy", "per_fold", "cast_auc")},
    } | {k: v for k, v in controls.items() if v[1]}, E


def paired_difference(meta, y_test, EA, EB, n=4000):
    """Balanced accuracy of A minus that of B, with a bootstrap over whole games (the same draw for both models)."""
    g = np.array([m["game"] for m in meta])
    s = y_test >= 0
    y = y_test[s]
    pa, pb, gg = EA[s].argmax(1), EB[s].argmax(1), g[s]
    rng, games, d = np.random.default_rng(0), np.unique(gg), []
    for _ in range(n):
        idx = np.concatenate([np.where(gg == k)[0] for k in rng.choice(games, len(games))])
        if all((y[idx] == i).any() for i in range(3)):
            d.append(balanced_accuracy(y[idx], pa[idx]) - balanced_accuracy(y[idx], pb[idx]))
    d = np.array(d)
    return {"difference": round(float(metrics(y, pa)["balanced_accuracy"] - metrics(y, pb)["balanced_accuracy"]), 4),
            "ci95": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)],
            "p_first_better": round(float((d > 0).mean()), 3)}


def hit_recall_by_target(meta, E):
    out = {}
    for t in ("hit_champion", "hit_minion_monster"):
        q = np.array([m["role"] == "impact" and m["verdict"] == t for m in meta])
        out[t] = [int((E[q].argmax(1) == 0).sum()), int(q.sum())]
    return out


def show(name, o):
    e, r = o["ensemble"], o["mean_recall"]
    std = f" +- {100 * o['std']:.1f}" if o["std"] is not None else "       "
    print(f"{name[:34]:34s} {' '.join(f'{100 * x:5.1f}' for x in o['accuracy']):18s} mean {100 * o['mean']:.1f}{std}  "
          f"HIT {100 * r['HIT']:.1f}  IDLE {100 * r['IDLE']:.1f}  MISS {100 * r['MISS']:.1f}  AUC {o['mean_cast_auc']:.3f}"
          f"  | ensemble {100 * e['balanced_accuracy']:.1f} {e['ci95_balanced_accuracy']} AUC {e['cast_auc']:.3f}"
          + "".join(f"  {r} called IDLE {o[r + '_called_idle']}" for r in CONTROLS if r + "_called_idle" in o))


def v1_meta(meta):
    """Frames of the first version: no before_cast control, and key frames counted as any other IDLE frame."""
    return [{**m, "role": "idle"} if m["role"] == "idle_keyframe" else m for m in meta if m["role"] != "before_cast"]


def runs_in(folder):
    """{model: [(saved JSON, fine-tuning probabilities, probe probabilities or None), ... by seed]}"""
    out = defaultdict(list)
    for f in sorted(folder.glob("*_g?.json")):
        r, pp = read(f), f.with_name(f.stem + "_proba_probe.npy")
        out[r["model"]].append((r, np.load(f.with_name(f.stem + "_proba_finetune.npy")).astype(float),
                                np.load(pp).astype(float) if pp.exists() else None))
    return out


def benchmark(folder, meta):
    """Tables of one benchmark folder."""
    runs = runs_in(folder)
    if not runs:
        return None
    y_test, out, ens = make_labels(meta)[1], {}, {}
    for name, rs in runs.items():
        o, ens[name] = model_summary(meta, y_test, [r["finetune"] for r, _, _ in rs], [p for _, p, _ in rs])
        o = {"seeds": [r["seed"] for r, _, _ in rs]} | o
        if "params_M" in rs[0][0]:
            o["latency_ms"] = [r["latency_ms"] for r, _, _ in rs if "latency_ms" in r]
            o["params_M"] = rs[0][0]["params_M"]
        for _, _, pp in rs:
            if pp is not None:
                o["probe"] = report(meta, pp, y_test)["balanced_accuracy"]
        o["hit_recall_by_target"] = hit_recall_by_target(meta, ens[name])
        out[name] = o
    out = dict(sorted(out.items(), key=lambda kv: (-len(kv[1]["seeds"]), -kv[1]["mean"])))      # 3-seed models first
    for name, o in out.items():
        show(name, o)
    if any("probe" in o for o in out.values()):
        print("  frozen probes: " + "  ".join(f"{n.split('.')[0]} {100 * o['probe']:.1f}" for n, o in out.items() if "probe" in o))
    print("  HIT recall of the ensembles, champion / minion-monster: "
          + "  ".join(f"{n.split('_')[0]} {o['hit_recall_by_target']}" for n, o in out.items()))
    res = {"models": out}
    if len(out) > 1:
        a, b = list(out)[:2]
        res["first_minus_second"] = {"first": a, "second": b} | paired_difference(meta, y_test, ens[a], ens[b])
        print("  first - second (ensembles):", res["first_minus_second"])
    return res


def header(meta):
    y_train, y_test = make_labels(meta)
    out = {"n_frames": len(meta), "n_train": np.bincount(y_train[y_train >= 0]).tolist(),
           "n_test": np.bincount(y_test[y_test >= 0]).tolist()}
    print(f"{len(meta)} frames; training labels HIT/IDLE/MISS {out['n_train']}, test {out['n_test']}")
    return out


def summarize_v1():
    print("FIRST VERSION, WITH THE COLOUR LEAK: these numbers are not valid estimates (docs/RESULTS.md)\n")
    meta = v1_meta(read(RESULTS / "meta_public.json"))
    out, y_test = header(meta) | {"early": {}}, make_labels(meta)[1]
    print("\nEarlier steps, same test frames")
    for key in ("step4_2025_model", "step5_finetuned_b0"):
        p = np.load(RESULTS / "early" / f"{key}_proba.npy")
        r = report(meta, p, y_test)
        r["hit_recall_by_target"] = hit_recall_by_target(meta, p)
        out["early"][key] = r
        print(f"  {key:20s} balanced {100 * r['balanced_accuracy']:.1f} {r['ci95_balanced_accuracy']}  "
              + "  ".join(f"{c} {100 * r['recall'][c]:.1f}" for c in CLASSES) + f"  AUC {r['cast_auc']:.3f}")
    print("\nBenchmark, fine-tuned models")
    return out | {"cv": benchmark(RESULTS / "v1_leaky", meta)}


def summarize():
    meta = read(RESULTS / "meta_public.json")
    out = header(meta)
    for folder, title in (("cv", "Benchmark, fine-tuned models"), ("hud_mask", "HUD-mask ablation"),
                          ("hard_negatives", "Before-cast frames learned as IDLE")):
        print("\n" + title)
        out[folder] = benchmark(RESULTS / folder, meta)
        if out[folder] is None:
            print(f"  no file yet in results/{folder}/")
    H = RESULTS / "holdout"
    print("\nHeld-out game p10")
    if (H / "meta_public.json").exists():
        hm = read(H / "meta_public.json")
        # f.stem[6:] drops "proba_"
        out["holdout"] = {f.stem[6:]: holdout_report(hm, list(np.load(f))) for f in sorted(H.glob("proba_*.npy"))}
        print(json.dumps(out["holdout"], indent=1))
    else:
        out["holdout"] = None
        print("  no file yet in results/holdout/")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", action="store_true")
    v1 = ap.parse_args().v1
    res = summarize_v1() if v1 else summarize()
    (RESULTS / ("v1_leaky" if v1 else "") / "summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
