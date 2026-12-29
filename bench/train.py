"""Jobs of the held-out step (protocol: docs/PROTOCOL.md). Recipe and metrics are those of the benchmark, unchanged.

  final:<model>:<seed>     trains on the 9 games and saves the weights (fp16)
  finalhard:<model>:<seed> same, with the before_cast frames learned as IDLE ("hard negatives")
  cv:<model>:<seed>        3 folds, full frames
  hudmask:<model>:<seed>   3 folds, game interface painted gray in training AND test frames
  hard:<model>:<seed>      3 folds, before_cast frames of the training games learned as IDLE
<model> = a timm name from models.MODELS

Usage:  python train.py --data DATASET --out OUT --jobs final:efficientnet_b0.ra_in1k:0,...   (bench.py --next prints them)
"""
import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from data import FOLDS, load, make_labels, mask_hud
from metrics import report
from models import EPOCHS, finetune, predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = f"cuda:{a.gpu}"
    torch.cuda.set_device(a.gpu)
    meta, X = load(a.data)
    y_train, y_test = make_labels(meta)
    g = np.array([m["game"] for m in meta])
    y_hard = np.where(np.array([m["role"] for m in meta]) == "before_cast", 1, y_train)     # the test labels do not change
    Xm = mask_hud(X) if "hudmask:" in a.jobs else None      # a second copy of every frame: only when a job needs it

    def limit(tr):
        """--limit N: N training frames drawn at random (always the same ones), to try the whole chain quickly."""
        return np.random.default_rng(0).choice(tr, a.limit, replace=False) if a.limit else tr

    for t in a.jobs.split(","):
        mode, name, seed = t.split(":")
        seed = int(seed)
        base = f"{mode}_{name.split('.')[0]}_g{seed}"
        if (out / f"{base}.json").exists():
            print("already done", base, flush=True)
            continue
        t0 = time.time()
        print("==", base, flush=True)
        try:
            y = y_hard if "hard" in mode else y_train       # hard and finalhard
            if mode.startswith("final"):
                tr = limit(np.where(y >= 0)[0])
                net, prep, s = finetune(name, X, y, tr, dev, a.epochs, seed)
                # weights are stored in fp16 (half the size): whoever loads them calls net.float()
                torch.save({k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in net.state_dict().items()}, out / f"{base}.pt")
                res = {"n_train": len(tr), "skipped_steps": s}
                del net
            else:
                D = Xm if mode == "hudmask" else X
                proba = np.full((len(meta), 3), np.nan)
                s = 0
                for f in FOLDS:
                    te = np.isin(g, f)
                    tr = limit(np.where(~te & (y >= 0))[0])
                    net, prep, k = finetune(name, D, y, tr, dev, a.epochs, seed)
                    s += k
                    q = np.where(te)[0]
                    proba[q] = predict(net, prep, D, q, dev)
                    del net
                    torch.cuda.empty_cache()
                np.save(out / f"{base}_proba_finetune.npy", proba.astype(np.float32))
                res = {"finetune": report(meta, proba, y_test) | {"skipped_steps": s}}
            res = {"job": base, "model": name, "seed": seed, "time_s": round(time.time() - t0)} | res
            (out / f"{base}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
            print("RESJSON " + json.dumps(res, separators=(",", ":")), flush=True)
        except Exception:               # a failed job leaves its traceback in a file, and the queue goes on
            (out / f"{base}_ERROR.txt").write_text(traceback.format_exc())
            traceback.print_exc()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
