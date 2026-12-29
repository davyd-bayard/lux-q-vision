"""Classifies screenshots with fine-tuned weights (CPU or GPU).

  python predict.py --model efficientnet_b0.ra_in1k --weights final_efficientnet_b0_g0.pt [more.pt ...] ../sample/images
Several weight files of the same model = ensemble (mean of the probabilities). Weights come from train.py; they are
not in this repository. If a labels.csv sits next to the image folder (as in sample/), the recalls are printed too.
The sample frames are partly masked for privacy: scores on them are a demo, not a benchmark.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data import CLASSES
from frames import H, W
from models import MODELS, REFERENCE, create, predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+", type=Path, help="image files or folders")
    ap.add_argument("--model", choices=list(MODELS), default=REFERENCE)
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    # "*.[jp][pn]g" = .jpg and .png (and .jng, .ppg, which nobody has)
    files = [f for p in a.images for f in (sorted(p.glob("*.[jp][pn]g")) if p.is_dir() else [p])]
    X = np.stack([np.asarray(im if im.size == (W, H) else im.resize((W, H), Image.BICUBIC))
                  for im in (Image.open(f).convert("RGB") for f in files)])
    P = []
    for w in a.weights:
        net, prep = create(a.model, 3, a.device, pretrained=False)
        net.load_state_dict(torch.load(w, map_location=a.device, weights_only=True))
        net.float()                     # the weights are stored in fp16
        P.append(predict(net, prep, X, np.arange(len(X)), a.device))
    proba = np.mean(P, 0)
    for f, p in zip(files, proba):
        print(f"{f.name:32s} {CLASSES[int(p.argmax())]:5s} " + "  ".join(f"{c} {v:.2f}" for c, v in zip(CLASSES, p)))
    table = files[0].parent.parent / "labels.csv"           # sample/images/x.jpg -> sample/labels.csv
    if table.exists():
        truth = {r["file"]: r["label"] for r in csv.DictReader(table.open(encoding="utf-8"))}
        for i, c in enumerate(CLASSES):
            s = [int(p.argmax()) == i for f, p in zip(files, proba) if truth.get(f.name) == c]
            if s:
                print(f"recall {c}: {sum(s)}/{len(s)}")


if __name__ == "__main__":
    main()
