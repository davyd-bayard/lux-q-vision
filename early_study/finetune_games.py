"""Step 5. Fine-tuning EfficientNet-B0 on the real games (local GPU, fp32), with the recipe of step 2, unchanged.

Fixed BEFORE the results: 3 folds of 3 whole games, one seed (0), label rules of bench/data.py, test frames of step 4.
The benchmark (bench/bench.py) later reused the same folds, labels and recipe, with fp16 training and JPEG frames.

The saved results (results/early/step5_*) come from frames with the colour leak (docs/RESULTS.md).

Usage (GPU, after "real_games.py frames"):  python finetune_games.py
"""
import json
import time

import numpy as np
import torch

import finetune as ft
import real_games as rg
from data import FOLDS, make_labels
from metrics import metrics

BACKBONE = "efficientnet_b0.ra_in1k"


def main():
    meta = json.loads((rg.CACHE / "meta.json").read_text(encoding="utf-8"))
    X = np.load(rg.CACHE / "img_448.npy")
    role = np.array([m["role"] for m in meta])
    verdict = np.array([m["verdict"] for m in meta])
    game = np.array([m["game"] for m in meta])
    y_train, y_test = make_labels(meta)

    proba = np.full((len(meta), 3), np.nan)
    t0 = time.time()
    for k, test in enumerate(FOLDS):
        in_test = np.isin(game, test)
        tr = np.where(~in_test & (y_train >= 0))[0]
        # predicted: the test frames, plus the whole series of each cast (cast + 0 ... 1.4 s)
        q = np.where(in_test & (np.char.startswith(role, "series_") | (y_test >= 0)))[0]
        print(f"fold {k} test {test}: {len(tr)} training frames {np.bincount(y_train[tr], minlength=3)}", flush=True)
        m = ft.train(BACKBONE, X, y_train, tr, seed=0)
        proba[q] = ft.predict(m, X, q)
        s = in_test & (y_test >= 0)
        r = metrics(y_test[s], proba[s].argmax(1))
        print(f"   recalls {r['recall']}  balanced {r['balanced_accuracy']:.3f}  ({time.time() - t0:.0f} s)", flush=True)
        torch.save(m.net.state_dict(), rg.CACHE / f"effnet_b0_fold{k}.pt")
        del m
        torch.cuda.empty_cache()

    np.save(rg.RES / "step5_finetuned_b0_proba.npy", proba)
    s = y_test >= 0
    res = {"main": rg.with_counts(y_test[s], proba[s].argmax(1))}
    for key in ("balanced_accuracy", "accuracy_2025_weights", "macro_f1"):
        res["main"][f"ci95_{key}"] = rg.ci_by_game(y_test[s], proba[s].argmax(1), game[s], key)
    for v, name in (("hit_champion", "champion"), ("hit_minion_monster", "minion_monster")):
        q = (role == "impact") & (verdict == v)
        res[f"hit_recall_{name}"] = float(np.mean(proba[q].argmax(1) == 0))
    (rg.RES / "step5_finetuned_b0.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
