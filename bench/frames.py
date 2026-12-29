"""Extracts, from the cut and labelled games, the frames the models see: 448x252 (bicubic), then JPEG quality 95.

As a script, builds the cross-validation dataset (frames/ + meta.json) from the training games:
  python frames.py --out DATASET [--games p01 p02 ...]
Games are the sub-folders of LUX_Q_GAMES; the game id is the first three characters of the folder name.

Every frame, whatever its class, goes through capture/extract.py (IDLE frames already did, in cut_game.py).
Frames taken from the clips are moved to the nearest P frame ("t_image"); labels use the original instant ("t").
Two roles are controls, never trained on and never in the main metric, but expected to be called IDLE:
  before_cast     1.0 s before the cast, no Q on screen, from the same clips as HIT and MISS;
  idle_keyframe   IDLE frames that fall on a key frame of the video.
"""
import argparse
import io
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parent.parent / "capture"))
from extract import extract_jpeg, nearest_p_frame, on_key_frame  # noqa: E402
from settings import GAMES  # noqa: E402

W, H = 448, 252
MISS_OFFSET = 0.6                                       # s after the cast: the orb is in flight
BEFORE_OFFSET = 1.0                                     # s before the cast: control frame, no Q on screen yet
SERIES = [round(0.2 * k, 1) for k in range(8)]          # cast + 0.0 ... 1.4 s
TRAINING_GAMES = [f"p{k:02d}" for k in range(1, 10)]    # never the held-out game


def shrink(rgb):
    return np.asarray(Image.fromarray(rgb).resize((W, H), Image.BICUBIC))


def jpeg(a):
    """The pixels a frame has once saved in the dataset (JPEG quality 95) and read back, without touching the disk."""
    b = io.BytesIO()
    Image.fromarray(a).save(b, "JPEG", quality=95)
    return np.asarray(Image.open(b).convert("RGB"))


def frames_at(video, times):
    """Frames at the given times (s), shrunk. None past the end of the video."""
    out = []
    for t in times:
        b = extract_jpeg(video, t)
        out.append(shrink(np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))) if b else None)
    return out


def game_frames(folder, game):
    """(frames, meta, excluded) of one game. Frames are not JPEG-compressed yet."""
    X, meta, excluded = [], [], Counter()
    for e in json.loads((folder / "labels.json").read_text(encoding="utf-8")):
        v = e["verdict"]
        if e["cast_clip"] is None or v == "ambiguous":
            excluded["ambiguous" if v == "ambiguous" else f"{v}, cast time unknown"] += 1
            continue
        times = [e["cast_clip"] + o for o in SERIES]
        roles = [f"series_{o:.1f}" for o in SERIES]
        if v.startswith("hit"):
            if e["impact_clip"] is not None:
                times.append(e["impact_clip"])
                roles.append("impact")
            else:
                excluded["hit without impact time (kept in the series, no HIT frame)"] += 1
        if v == "miss":
            times.append(e["cast_clip"] + MISS_OFFSET)
            roles.append("miss")
        if e["cast_clip"] >= BEFORE_OFFSET:
            times.append(e["cast_clip"] - BEFORE_OFFSET)
            roles.append("before_cast")
        # the picture is taken at the nearest P frame; the label keeps the instant that was asked for
        for im, t, r in zip(frames_at(folder / "clips" / e["clip"], [nearest_p_frame(t) for t in times]), times, roles):
            if im is not None:
                X.append(im)
                meta.append({"game": game, "clip": e["clip"], "verdict": v, "role": r, "t": round(t, 3),
                                            "t_image": nearest_p_frame(t)})
            else:
                excluded["frame past the end of the clip"] += 1
    # IDLE frames were extracted at full size by cut_game.py: they only need shrinking
    t_idle = {x["image"]: x["t_video"] for x in json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["idle"]}
    for f in sorted((folder / "idle").glob("*.jpg")):
        X.append(shrink(np.asarray(Image.open(f).convert("RGB"))))
        meta.append({"game": game, "clip": f.name, "verdict": "idle",
                     "role": "idle_keyframe" if on_key_frame(t_idle[f.name]) else "idle", "t": None})
    return X, meta, excluded


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--games", nargs="+", default=TRAINING_GAMES)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    X, meta = [], []
    for d in sorted(p for p in GAMES.iterdir() if p.is_dir() and p.name[:3] in a.games):
        x, m, excluded = game_frames(d, d.name[:3])
        X += x
        meta += m
        print(d.name, len(meta), dict(excluded), flush=True)
    # "before_cast" frames go last, so that all the others keep the numbers they had in the first version of the dataset
    order = sorted(range(len(meta)), key=lambda i: meta[i]["role"] == "before_cast")
    for k, i in enumerate(order):
        Image.fromarray(X[i]).save(out / "frames" / f"{k:05d}.jpg", "JPEG", quality=95)
    meta = [meta[i] for i in order]
    (out / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    print(Counter(m["role"] for m in meta))


if __name__ == "__main__":
    main()
