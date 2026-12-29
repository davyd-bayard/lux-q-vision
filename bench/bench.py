"""Benchmark of pretrained backbones on the real games, with game-level cross-validation (one CUDA GPU per process).

Each model is used in two ways:
  - "probe": frozen backbone, standard output vector + StandardScaler + logistic regression (C = 1, balanced classes);
  - "finetune": the fixed recipe of models.py.
Validation: 3 folds of 3 whole games (data.FOLDS). Published figure per model = mean over the seeds.
The probe is deterministic, so it is run for seed 0 only.

Usage:
  python bench.py --data DATASET --out OUT                                  all models, seed 0
  python bench.py --data DATASET --out OUT --jobs <model>:<seed>,...        chosen models and seeds
  python bench.py --data DATASET --out OUT --quick                          smoke test (1 fold, 1 epoch, 64 images)
  python bench.py --out OUT --next                                          jobs that the selection rule asks for next
Selection rule (docs/PROTOCOL.md, amendment 1): all 11 models with seed 0; the 3 best fine-tuned balanced accuracies
and EfficientNet-B0 also get seeds 1 and 2; the finalists are ranked on their mean over the 3 seeds.
"""
import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from data import FOLDS, load, make_labels
from metrics import report
from models import EPOCHS, MODELS, REFERENCE, create, finetune, latency, predict


def one_model(name, meta, X, y_train, y_test, dev, quick, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    g = np.array([m["game"] for m in meta])
    folds = FOLDS[:1] if quick else FOLDS
    res = {"model": name, "seed": seed}
    res["latency_ms"], res["params_M"] = latency(name, dev)

    # probe on the frozen backbone (deterministic: seed 0 only)
    proba_p = np.full((len(meta), 3), np.nan)
    if seed == 0:
        t0 = time.time()
        net0, prep0 = create(name, 0, dev)              # 0 classes: timm returns the pooled features
        feats = predict(net0, prep0, X, np.arange(len(meta)), dev, output=lambda o: o.float())
        del net0
        torch.cuda.empty_cache()
        for f in folds:
            te = np.isin(g, f)
            tr = np.where(~te & (y_train >= 0))[0]
            if quick:
                tr = tr[:200]
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced"))
            clf.fit(feats[tr], y_train[tr])
            proba_p[te] = clf.predict_proba(feats[te])
        res["probe"] = report(meta, proba_p, y_test) | {"time_s": round(time.time() - t0)}

    # fine-tuning
    t0 = time.time()
    proba_f = np.full((len(meta), 3), np.nan)
    skipped = 0
    for f in folds:
        te = np.isin(g, f)
        tr = np.where(~te & (y_train >= 0))[0]
        if quick:
            tr = np.random.default_rng(0).choice(tr, 64, replace=False)
        net, prep, s = finetune(name, X, y_train, tr, dev, 1 if quick else EPOCHS, seed)
        skipped += s
        q = np.where(te)[0]
        proba_f[q] = predict(net, prep, X, q, dev)
        del net
        torch.cuda.empty_cache()
        print(f"  {name} s{seed} fold {f} done ({time.time() - t0:.0f} s)", flush=True)
    res["finetune"] = report(meta, proba_f, y_test) | {"time_s": round(time.time() - t0), "skipped_steps": skipped}
    return res, proba_p, proba_f


def next_step(out):
    """Applies the selection rule to the results found in OUT. Writes finalists.json once the ranking is known."""
    acc = {}
    for f in out.glob("*_g?.json"):
        r = json.loads(f.read_text(encoding="utf-8"))
        acc[r["model"], r["seed"]] = r["finetune"]["balanced_accuracy"]
    failed = [n for n in MODELS if (out / f"{n.split('.')[0]}_g0_ERROR.txt").exists() and (n, 0) not in acc]
    missing = [f"{n}:0" for n in MODELS if (n, 0) not in acc and n not in failed]
    if not missing:
        top3 = sorted([n for n in MODELS if n not in failed], key=lambda n: -acc[n, 0])[:3]
        # dict.fromkeys: drops the duplicate when the reference is in the top 3, and keeps the order
        missing = [f"{n}:{s}" for n in dict.fromkeys(top3 + [REFERENCE]) for s in (1, 2) if (n, s) not in acc]
    if missing:
        print("python bench.py --data DATASET --out OUT --jobs " + ",".join(missing))
        return
    order = sorted(top3, key=lambda n: -np.mean([acc[n, s] for s in range(3)]))
    (out / "finalists.json").write_text(json.dumps({"top3_seed0": top3, "order_3_seeds": order}, indent=1), encoding="utf-8")
    jobs = [f"final:{n}:{s}" for n in dict.fromkeys(order[:2] + [REFERENCE]) for s in range(3)]
    print("python train.py --data DATASET --out OUT2 --jobs " + ",".join(
        jobs + [f"{m}:{n}:{s}" for m in ("hudmask", "hard", "finalhard") for n in order[:2] for s in range(3)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--next", action="store_true")
    ap.add_argument("--data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--models", default="")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--jobs", default="")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.next:
        return next_step(out)
    if not a.data:
        ap.error("--data is needed")
    dev = f"cuda:{a.gpu}"
    torch.cuda.set_device(a.gpu)
    if a.jobs:
        jobs = [(t.rsplit(":", 1)[0], int(t.rsplit(":", 1)[1])) for t in a.jobs.split(",")]
    else:
        jobs = [(n, 0) for n in (a.models.split(",") if a.models else list(MODELS))]
    meta, X = load(a.data)
    y_train, y_test = make_labels(meta)
    print(f"{len(meta)} frames, training {np.bincount(y_train[y_train >= 0])}, test {np.bincount(y_test[y_test >= 0])}", flush=True)
    for name, seed in jobs:
        base = f"{name.split('.')[0]}_g{seed}"
        f = out / f"{base}.json"
        if f.exists():
            print("already done:", base)
            continue
        print("==", name, "seed", seed, flush=True)
        try:
            res, pp, pf = one_model(name, meta, X, y_train, y_test, dev, a.quick, seed)
            if "probe" in res:
                np.save(out / f"{base}_proba_probe.npy", pp.astype(np.float32))
            np.save(out / f"{base}_proba_finetune.npy", pf.astype(np.float32))
            f.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
            probe = f"probe {res['probe']['balanced_accuracy']:.3f}  " if "probe" in res else ""
            print(f"  {probe}fine-tuning {res['finetune']['balanced_accuracy']:.3f}"
                  f"  cast AUC {res['finetune']['cast_auc']:.3f}", flush=True)
            # backup copy in the log, in case the session disk is wiped (it happened once)
            print("RESJSON " + json.dumps(res, ensure_ascii=True, separators=(",", ":")), flush=True)
        except Exception:
            (out / f"{base}_ERROR.txt").write_text(traceback.format_exc(), encoding="utf-8")
            print("  ERROR", base, flush=True)
            traceback.print_exc()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
