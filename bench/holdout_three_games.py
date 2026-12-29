"""Held-out games p10, p11 and p12 together. Amendment 3 of docs/PROTOCOL.md (27 December 2026).

  python holdout_three_games.py        results/holdout/proba_*.npy + meta_public*.json -> results/holdout/three_games.json

p10 was predicted on 24 December (holdout.py). p11 and p12 were played on 27 December and predicted once with the same
weights: no retraining, no tuning. Their frames were extracted like those of p10 (holdout.py frames), and their saved
probabilities are in results/holdout/proba_<model>_p11.npy and _p12.npy. This script only computes the report, with the
same function as for p10. Main figure, fixed before the test: RegNetY ensemble on p11 + p12. Then the three games pooled.
"""
import json
from pathlib import Path

import numpy as np

from metrics import holdout_report

H = Path(__file__).resolve().parent.parent / "results" / "holdout"
GAMES = ("p10", "p11", "p12")
SETS = (("p11+p12", ("p11", "p12")), ("p10+p11+p12", GAMES), ("p10", ("p10",)), ("p11", ("p11",)), ("p12", ("p12",)))


def load(model, game):
    suffix = "" if game == "p10" else f"_{game}"
    meta = json.loads((H / f"meta_public{suffix}.json").read_text(encoding="utf-8"))
    return meta, np.load(H / f"proba_{model}{suffix}.npy")


def main():
    out = {}
    for model in json.loads((H / "holdout.json").read_text(encoding="utf-8")):
        data = {g: load(model, g) for g in GAMES}
        out[model] = {}
        for name, games in SETS:
            meta = sum((data[g][0] for g in games), [])                # lists joined end to end
            # saved arrays are (seed, frame, class): the games are joined along the frames
            r = out[model][name] = holdout_report(meta, np.concatenate([data[g][1] for g in games], 1))
            print(model, name, f"{100 * r['balanced_accuracy']:.1f}", r["ci95_within_game"], "n", r["n"], flush=True)
    (H / "three_games.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
