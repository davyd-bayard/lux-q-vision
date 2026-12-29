"""Data loading, label rules and folds. No torch import here, so results can be re-analysed without a GPU stack.

meta.json is a list with one entry per frame (frame i = frames/{i:05d}.jpg):
  game     p01 ... p09
  clip     qNNN.mp4 (cast) or iNNN.jpg (IDLE frame)
  verdict  hit_champion | hit_minion_monster | miss | no_cast | idle      (verdict of the whole cast)
  role     series_0.0 ... series_1.4 (cast + offset, s) | impact | miss (cast + 0.6 s) | idle
           controls, never trained on: before_cast (cast - 1.0 s) | idle_keyframe (IDLE frame on a video key frame)
  t        time in the clip (s), null for IDLE frames; labels are computed on it
  t_image  time of the frame actually extracted: nearest P frame (capture/extract.py)
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

# Three folds of three whole games, fixed before the first result on real games (early_study/finetune_games.py).
FOLDS = [["p01", "p04", "p07"], ["p02", "p05", "p08"], ["p03", "p06", "p09"]]
CLASSES = ["HIT", "IDLE", "MISS"]       # alphabetical, as in the 2025 notebook: an index means the same class everywhere


def load(data):
    data = Path(data)
    meta = json.loads((data / "meta.json").read_text(encoding="utf-8"))
    X = np.empty((len(meta), 252, 448, 3), np.uint8)          # preallocated: np.stack would double the memory
    for i in range(len(meta)):
        X[i] = np.asarray(Image.open(data / "frames" / f"{i:05d}.jpg").convert("RGB"))
    return meta, X


def make_labels(meta):
    """Training labels and test labels (-1 = not used). 0 = HIT, 1 = IDLE, 2 = MISS.

    Training: HIT  = impact frame + series frames within [impact - 0.1 s, impact + 0.3 s];
              MISS = series frames at cast + 0.4 / 0.6 / 0.8 / 1.0 s of missed casts;
              IDLE = all IDLE frames, except those on a key frame.
    Test:     one frame per cast (HIT at impact, MISS at cast + 0.6 s) + the same IDLE frames.
    """
    impact = {(m["game"], m["clip"]): m["t"] for m in meta if m["role"] == "impact"}
    y_train = np.full(len(meta), -1)
    for i, m in enumerate(meta):
        k = (m["game"], m["clip"])
        if m["role"] == "idle":
            y_train[i] = 1
        elif m["role"] == "impact":
            y_train[i] = 0
        elif m["role"].startswith("series_") and m["verdict"].startswith("hit") and k in impact:
            if impact[k] - 0.1 <= m["t"] <= impact[k] + 0.3:
                y_train[i] = 0
        elif m["role"] in ("series_0.4", "series_0.6", "series_0.8", "series_1.0") and m["verdict"] == "miss":
            y_train[i] = 2
    y_test = np.array([{"impact": 0, "idle": 1, "miss": 2}.get(m["role"], -1) for m in meta])
    return y_train, y_test


def mask_hud(X):
    """Paints the interface gray: HUD, minimap and team portraits, chat, cast bar, top band (448x252 frames).

    It does NOT cover the texts drawn in the scene ("ROOTED", damage numbers), nor the target panel (top left).
    """
    X = X.copy()
    for y0, y1, x0, x1 in (
            (205, 252, 0, 448),         # HUD band at the bottom
            (118, 252, 358, 448),       # minimap and team portraits
            (155, 252, 0, 156),         # chat
            (170, 252, 190, 258),       # cast bar
            (0, 10, 0, 448)):           # top band
        X[:, y0:y1, x0:x1] = 114        # flat mid gray
    return X
