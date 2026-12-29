"""The bug, measured: did the first models use the colour shift between IDLE frames and the others?

Takes HIT and MISS test instants of the training games, extracts each one through the two routes of the first dataset
(raw RGB for HIT / MISS, ffmpeg JPEG for IDLE), and scores both versions with cross-validation models that never saw
the game. The picture is the same: a sound model should answer the same thing.
Control: the same shift applied in the opposite direction.

  python check_colour_path.py --weights fold0.pt fold1.pt fold2.pt [--hits 24] [--misses 16]
Weights: EfficientNet-B0 of step 5 (early_study/finetune_games.py), one state dict per fold, in the order of data.FOLDS.
They were trained on frames with the leak and are not in the repository. Needs the clips (LUX_Q_GAMES). Runs on CPU.
Writes results/colour_leak/test.json: totals, mean colour shift, and one row per frame.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.append(str(REPO / "bench"))
from data import CLASSES, FOLDS  # noqa: E402
from frames import GAMES, frames_at, jpeg, shrink  # noqa: E402
from models import REFERENCE, create, predict  # noqa: E402
from settings import FFMPEG  # noqa: E402
ROUTES = ("raw_route", "jpeg_route", "opposite_shift")


def raw_frame(clip, t):
    """The OLD route of HIT / MISS frames. Kept here only, to measure the bug: never use it to build a dataset."""
    r = subprocess.run([FFMPEG, "-v", "error", "-threads", "1", "-ss", f"{max(t, 0):.3f}", "-i", str(clip), "-frames:v", "1",
                        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True)
    return shrink(np.frombuffer(r.stdout, np.uint8).reshape(1080, 1920, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs=3, required=True)
    ap.add_argument("--hits", type=int, default=24, help="per fold")
    ap.add_argument("--misses", type=int, default=16)
    a = ap.parse_args()
    torch.set_num_threads(2)
    meta = json.loads((REPO / "results" / "meta_public.json").read_text(encoding="utf-8"))
    rng, rows, shift = np.random.default_rng(0), [], []
    for fold, w in zip(FOLDS, a.weights):
        idx = []
        for role, n in (("impact", a.hits), ("miss", a.misses)):
            pool = [i for i, m in enumerate(meta) if m["game"] in fold and m["role"] == role]
            idx += sorted(int(v) for v in rng.choice(pool, n, replace=False))
        clips = [next(GAMES.glob(meta[i]["game"] + "*")) / "clips" / meta[i]["clip"] for i in idx]
        raw = np.stack([jpeg(raw_frame(c, meta[i]["t"])) for c, i in zip(clips, idx)])
        jpg = np.stack([jpeg(frames_at(c, [meta[i]["t"]])[0]) for c, i in zip(clips, idx)])
        shift.append((jpg.astype(float) - raw).mean((1, 2)))
        opposite = np.clip(2 * raw.astype(int) - jpg, 0, 255).astype(np.uint8)         # raw - (jpg - raw)
        net, prep = create(REFERENCE, 3, "cpu", pretrained=False)
        net.load_state_dict(torch.load(w, map_location="cpu", weights_only=True))
        net.float()
        P = [predict(net, prep, X, np.arange(len(X)), "cpu").argmax(1) for X in (raw, jpg, opposite)]
        rows += [{"game": meta[i]["game"], "clip": meta[i]["clip"], "t": meta[i]["t"], "truth": "HIT" if meta[i]["role"] == "impact" else "MISS"}
                 | {r: CLASSES[int(p[k])] for r, p in zip(ROUTES, P)} for k, i in enumerate(idx)]
        print(fold, "done", flush=True)
    out = {"model": REFERENCE, "mean_shift_rgb_jpeg_minus_raw": np.concatenate(shift).mean(0).round(2).tolist()}
    for name, sel in (("all", rows), ("HIT", [r for r in rows if r["truth"] == "HIT"]), ("MISS", [r for r in rows if r["truth"] == "MISS"])):
        out[name] = {"n": len(sel)} | {f"called_idle_{r}": sum(x[r] == "IDLE" for x in sel) for r in ROUTES}
    print(json.dumps(out, indent=1))
    d = REPO / "results" / "colour_leak"
    d.mkdir(parents=True, exist_ok=True)
    (d / "test.json").write_text(json.dumps(out | {"rows": rows}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
