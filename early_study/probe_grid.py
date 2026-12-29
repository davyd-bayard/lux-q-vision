"""Step 2, part 1. Which frozen features can see Lux's Q?

Grid: backbone x resolution x pooling (60 combinations). Each one is evaluated with a linear probe (StandardScaler +
logistic regression, C fixed, no tuning) on the protocols of step 1 (blocks = reference, bursts as a check).

Hypothesis: at 224x224 the projectile disappears, and average pooling dilutes a small object. A higher resolution
and / or max pooling should help, above all for the MISS class.

Usage (GPU):
  python probe_grid.py cache       # shrunk images
  python probe_grid.py features    # extraction
  python probe_grid.py probes      # grid of probes
"""
import argparse
import json
import time

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import honest_evaluation as he  # same bursts, blocks and metrics

CACHE = he.REPO / "cache" / "step2"
RES = he.RES

# (width, height): multiples of 14 for the ViT with 14-pixel patches; 224x224 = original recipe (squashed image)
RESOLUTIONS = {"224c": (224, 224), "448": (448, 252), "672": (672, 378), "896": (896, 504)}
BACKBONES = [
    "mobilenetv2_100.ra_in1k",           # same family as the 2025 model
    "resnet50.a1_in1k",
    "efficientnet_b0.ra_in1k",
    "convnext_tiny.in12k_ft_in1k",
    "vit_small_patch14_dinov2.lvd142m",  # self-supervised features, known to be good when frozen
]
POOLINGS = ["avg", "max", "avgmax"]


def meta():
    paths, y = he.list_images()
    t = np.array([p.stat().st_mtime for p in paths])
    names = np.array([f"{he.CLASSES[l]}/{p.name}" for p, l in zip(paths, y)])
    return paths, y, t, names


def cache_images():
    CACHE.mkdir(parents=True, exist_ok=True)
    paths, y, t, names = meta()
    np.savez(CACHE / "meta.npz", y=y, t=t, names=names)
    for name, (w, h) in RESOLUTIONS.items():
        f = CACHE / f"img_{name}.npy"
        if f.exists():
            continue
        X = np.zeros((len(paths), h, w, 3), np.uint8)
        for k, p in enumerate(paths):
            X[k] = np.asarray(Image.open(p).convert("RGB").resize((w, h), Image.BICUBIC))
        np.save(f, X)
        print(f"{name}: {X.shape} -> {f.name}", flush=True)


def load_meta():
    d = np.load(CACHE / "meta.npz")
    return d["y"], d["t"], d["names"]


def extract():
    import timm
    import torch

    dev = "cuda"
    for bb in BACKBONES:
        model = None
        for res_name in RESOLUTIONS:
            f = CACHE / f"feat_{bb.split('.')[0]}_{res_name}.npz"
            if f.exists():
                continue
            if model is None:
                kw = {"dynamic_img_size": True} if "vit" in bb else {}
                # fp32: in fp16, ResNet50 a1 overflows (inf -> NaN)
                model = timm.create_model(bb, pretrained=True, num_classes=0, **kw).to(dev).eval()
                cfg = timm.data.resolve_data_config({}, model=model)
                mean = torch.tensor(cfg["mean"], device=dev).view(1, 3, 1, 1)
                std = torch.tensor(cfg["std"], device=dev).view(1, 3, 1, 1)
            X = np.load(CACHE / f"img_{res_name}.npy", mmap_mode="r")
            t0 = time.time()
            avg, mx = [], []
            with torch.no_grad():
                for i in range(0, len(X), 8):
                    x = torch.from_numpy(np.ascontiguousarray(X[i:i + 8])).to(dev).permute(0, 3, 1, 2).float() / 255.0
                    x = (x - mean) / std
                    fm = model.forward_features(x)
                    if fm.ndim == 3:  # ViT: (B, N, C) -> patch tokens only
                        fm = fm[:, getattr(model, "num_prefix_tokens", 1):, :]
                        avg.append(fm.float().mean(1).cpu().numpy())
                        mx.append(fm.float().amax(1).cpu().numpy())
                    else:             # ConvNet: (B, C, H, W)
                        avg.append(fm.float().mean((2, 3)).cpu().numpy())
                        mx.append(fm.float().amax((2, 3)).cpu().numpy())
            avg, mx = np.concatenate(avg), np.concatenate(mx)
            assert np.isfinite(avg).all() and np.isfinite(mx).all(), f"non-finite values: {bb} {res_name}"
            np.savez(f, avg=avg, max=mx)
            print(f"{bb:38s} {res_name:5s} {time.time() - t0:5.1f} s", flush=True)
        del model
        torch.cuda.empty_cache()


def probes(n_rep):
    y, t, names = load_meta()
    g = he.bursts(t)
    b = he.blocks(t, g)
    clf = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))     # a fresh one per fit
    rows = []
    for bb in BACKBONES:
        for res_name in RESOLUTIONS:
            d = np.load(CACHE / f"feat_{bb.split('.')[0]}_{res_name}.npz")
            for pool in POOLINGS:
                F = np.concatenate([d["avg"], d["max"]], 1) if pool == "avgmax" else d[pool]
                row = {"backbone": bb.split(".")[0], "resolution": res_name, "pooling": pool, "dim": int(F.shape[1])}
                for proto, reps in (("blocks", 1), ("bursts", n_rep)):
                    accs, f1s, rmiss = [], [], []
                    for rep in range(reps):
                        p = np.full(len(y), -1)
                        for tr, te in he.splits(proto, y, g, b, rep):
                            p[te] = clf().fit(F[tr], y[tr]).predict(F[te])
                        m = he.metrics(y, p)
                        accs.append(m["accuracy"])
                        f1s.append(m["macro_f1"])
                        rmiss.append(m["recall"]["MISS"])
                        if proto == "blocks":
                            row["blocks_ci95"] = he.bootstrap_ci(y, p, g)
                            row["blocks_recall"] = m["recall"]
                            row["blocks_confusion"] = m["confusion"]
                    row[f"{proto}_acc"] = float(np.mean(accs))
                    row[f"{proto}_f1"] = float(np.mean(f1s))
                    row[f"{proto}_recall_miss"] = float(np.mean(rmiss))
                rows.append(row)
                print(f"{row['backbone']:24s} {res_name:5s} {pool:6s}  blocks {row['blocks_acc']:.3f} "
                      f"(MISS {row['blocks_recall_miss']:.2f})  bursts {row['bursts_acc']:.3f}", flush=True)
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "step2_probe_grid.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cache", "features", "probes"])
    ap.add_argument("--rep", type=int, default=5)
    a = ap.parse_args()
    {"cache": cache_images, "features": extract, "probes": lambda: probes(a.rep)}[a.mode]()
