"""Makes sample/ from the private dataset: 16 test frames per class, 2 per game, fixed seed.

Areas that can show player names are painted gray: chat, top band, target panel and notifications (top left), voice
overlay (left edge).
Every frame was then looked at, enlarged; frames where a name could still be read (scoreboard, kill
announcement, death recap) are listed in REJECTED and replaced.

  python make_sample.py --data DATASET
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

SAMPLE = Path(__file__).resolve().parent.parent / "sample"
SEED, PER_CLASS = 2026, 16
# y0, y1, x0, x1 on the 448x252 frames
MASKS = ((155, 252, 0, 156),      # chat
         (0, 12, 0, 448),         # top band
         (0, 40, 0, 120),         # target panel and notifications, top left
         (80, 155, 0, 48))        # voice overlay, left edge
EXCLUDED_GAMES = {"p01"}          # recorded with the player names displayed above the champions
REJECTED = {1832, 1969, 2134, 2188, 2899, 3151, 3159, 3563, 3593, 3680, 3689, 4369}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    data = ap.parse_args().data
    meta = json.loads((data / "meta.json").read_text(encoding="utf-8"))
    rng, rows = np.random.default_rng(SEED), []
    games = sorted({m["game"] for m in meta} - EXCLUDED_GAMES)
    for label, role in (("HIT", "impact"), ("MISS", "miss"), ("IDLE", "idle")):
        pools = {g: [int(i) for i in rng.permutation([i for i, m in enumerate(meta) if m["game"] == g and m["role"] == role])]
                 for g in games}
        order = [str(g) for g in rng.permutation(games)]
        picked = []
        # NB: this loop never ends if the pools run dry before PER_CLASS frames are found. It did not happen here.
        while len(picked) < PER_CLASS:              # round robin over the games
            for g in order:
                pools[g] = [i for i in pools[g] if i not in REJECTED]
                if pools[g] and len(picked) < PER_CLASS:
                    picked.append(pools[g].pop(0))
        rows += [(label, i) for i in sorted(picked)]
    (SAMPLE / "images").mkdir(parents=True, exist_ok=True)
    for f in (SAMPLE / "images").glob("*.jpg"):
        f.unlink()
    with (SAMPLE / "labels.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "label", "game", "clip", "verdict", "role", "t", "dataset_index"])
        for label, i in rows:
            m = meta[i]
            x = np.array(Image.open(data / "frames" / f"{i:05d}.jpg").convert("RGB"))
            for y0, y1, x0, x1 in MASKS:
                x[y0:y1, x0:x1] = 114
            name = f"{label.lower()}_{m['game']}_{i:05d}.jpg"
            Image.fromarray(x).save(SAMPLE / "images" / name, "JPEG", quality=95)
            w.writerow([name, label, m["game"], m["clip"], m["verdict"], m["role"], m["t"] if m["t"] is not None else "", i])
    print(len(rows), "images in", SAMPLE / "images")


if __name__ == "__main__":
    main()
