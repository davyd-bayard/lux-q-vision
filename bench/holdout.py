"""Single test on the held-out game p10. Frozen protocol and its amendments: docs/PROTOCOL.md.

  python holdout.py frames --work WORK                  frames of p10 -> WORK/frames.npy, WORK/meta.json
  python holdout.py test --work WORK --weights WEIGHTS  ensembles of 3 seeds -> results/holdout/
Models: the first two of results/cv/finalists.json (main, second), then EfficientNet-B0 (reference).
The first two are also tested in their "hard negatives" variant (secondary result).
WEIGHTS holds final_<model>_g<seed>.pt and finalhard_<model>_g<seed>.pt, made by train.py. A CUDA GPU is needed for "test".
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from metrics import holdout_report

RESULTS = Path(__file__).resolve().parent.parent / "results" / "holdout"


def make_frames(work):
    from frames import GAMES, game_frames, jpeg
    folder = next(GAMES.glob("p10_*"))
    X, meta, excluded = game_frames(folder, "p10")
    work.mkdir(parents=True, exist_ok=True)
    np.save(work / "frames.npy", np.stack([jpeg(x) for x in X]))
    (work / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (work / "excluded.json").write_text(json.dumps(excluded, indent=1), encoding="utf-8")
    print(Counter(m["role"] for m in meta), Counter(m["verdict"] for m in meta if m["role"] == "series_0.0"))
    print("excluded:", dict(excluded))


def test(work, weights):
    import torch
    from models import REFERENCE, create, predict
    X = np.load(work / "frames.npy")
    meta = json.loads((work / "meta.json").read_text(encoding="utf-8"))
    RESULTS.mkdir(parents=True, exist_ok=True)
    out, everything = {}, np.arange(len(meta))
    order = json.loads((RESULTS.parent / "cv" / "finalists.json").read_text(encoding="utf-8"))["order_3_seeds"][:2]
    # main model, second one, then the reference (once, even if it is one of the first two); then the two variants
    runs = [("final", n) for n in dict.fromkeys(order + [REFERENCE])] + [("finalhard", n) for n in order]
    for mode, name in runs:
        short = f"{mode}_{name.split('.')[0]}"
        P = []
        for seed in range(3):
            net, prep = create(name, 3, "cuda")
            net.load_state_dict(torch.load(weights / f"{short}_g{seed}.pt", weights_only=True))
            net.float()
            P.append(predict(net, prep, X, everything, "cuda"))
            del net
            torch.cuda.empty_cache()
        np.save(RESULTS / f"proba_{short}.npy", np.stack(P))
        out[short] = holdout_report(meta, P)
        print(short, json.dumps(out[short]))
    (RESULTS / "meta_public.json").write_text(json.dumps(meta), encoding="utf-8")
    (RESULTS / "holdout.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["frames", "test"])
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--weights", type=Path)
    a = ap.parse_args()
    if a.mode == "frames":
        make_frames(a.work)
    elif a.weights is None:
        ap.error("test needs --weights")
    else:
        test(a.work, a.weights)
