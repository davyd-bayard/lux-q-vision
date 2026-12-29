"""Step 2, part 2. Light fine-tuning + Grad-CAM.

Recipe FIXED in advance (no tuning on the test images, 271 of them do not allow it):
  AdamW, lr 1e-4 (backbone) / 1e-3 (head), cosine decay, 12 epochs, batch 8, class-weighted cross-entropy, light
  augmentations (horizontal flip, 85-100 % crop, brightness / contrast +-15 %).
Evaluation: "blocks" protocol of step 1 (5 time slices), 2 seeds planned.

Grad-CAM: on the model trained without block 5 (the one with the most MISS), applied to the images of that block,
which it has never seen.

Usage (GPU):  python finetune.py --backbone efficientnet_b0.ra_in1k --res 448
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fnn
from PIL import Image

import honest_evaluation as he

sys.path.append(str(Path(__file__).resolve().parent.parent / "bench"))
from models import augment  # noqa: E402  (same augmentations everywhere)

CACHE = he.REPO / "cache" / "step2"
RES = he.RES
EPOCHS = 12
BATCH = 8
DEV = "cuda"


class Model:
    def __init__(self, backbone):
        import timm

        kw = {"dynamic_img_size": True} if "vit" in backbone else {}
        self.net = timm.create_model(backbone, pretrained=True, num_classes=3, **kw).to(DEV)
        cfg = timm.data.resolve_data_config({}, model=self.net)
        self.mean = torch.tensor(cfg["mean"], device=DEV).view(1, 3, 1, 1)
        self.std = torch.tensor(cfg["std"], device=DEV).view(1, 3, 1, 1)

    def norm(self, x):
        return (x - self.mean) / self.std


def to_batch(X, idx):
    return torch.from_numpy(np.ascontiguousarray(X[idx])).to(DEV).permute(0, 3, 1, 2).float() / 255.0


def train(backbone, X, y, tr, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = Model(backbone)
    head = list(m.net.get_classifier().parameters())
    head_ids = {id(p) for p in head}
    body = [p for p in m.net.parameters() if id(p) not in head_ids]
    opt = torch.optim.AdamW([{"params": body, "lr": 1e-4}, {"params": head, "lr": 1e-3}], weight_decay=0.05)
    n_steps = EPOCHS * int(np.ceil(len(tr) / BATCH))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_steps)
    cnt = np.bincount(y[tr], minlength=3)
    weights = torch.tensor(len(tr) / (3 * np.maximum(cnt, 1)), dtype=torch.float32, device=DEV)
    m.net.train()
    for ep in range(EPOCHS):
        perm = np.random.permutation(tr)
        for k in range(0, len(perm), BATCH):
            idx = perm[k:k + BATCH]
            if len(idx) < 2:
                continue
            x = m.norm(augment(to_batch(X, idx)))
            loss = Fnn.cross_entropy(m.net(x), torch.from_numpy(y[idx]).to(DEV), weight=weights)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    m.net.eval()
    return m


@torch.no_grad()
def predict(m, X, idx):
    out = []
    for k in range(0, len(idx), BATCH):
        out.append(m.net(m.norm(to_batch(X, idx[k:k + BATCH]))).softmax(1).cpu().numpy())
    return np.concatenate(out)


def gradcam(m, X, i, target=None):
    """Grad-CAM map (H', W') of image i, on the last feature map."""
    x = m.norm(to_batch(X, np.array([i])))
    fm = m.net.forward_features(x)
    fm.retain_grad()
    logits = m.net.forward_head(fm)
    c = int(logits.argmax(1)) if target is None else target
    m.net.zero_grad()
    logits[0, c].backward()
    a, g = fm.detach(), fm.grad
    if a.ndim == 3:  # ViT: tokens -> grid
        npre = getattr(m.net, "num_prefix_tokens", 1)
        a, g = a[:, npre:], g[:, npre:]
        H, W = x.shape[2] // 14, x.shape[3] // 14          # 14-pixel patches (DINOv2)
        a = a.reshape(1, H, W, -1).permute(0, 3, 1, 2)
        g = g.reshape(1, H, W, -1).permute(0, 3, 1, 2)
    # Grad-CAM: each channel weighted by its mean gradient, summed, negative part cut, then scaled to [0, 1]
    cam = Fnn.relu((g.mean((2, 3), keepdim=True) * a).sum(1))[0]
    cam = cam / (cam.max() + 1e-8)
    return cam.cpu().numpy(), c


def gradcam_sheet(m, X, y, names, idx, proba, file):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pred = proba.argmax(1)
    chosen = []
    for true, pr, n in ((0, 0, 2), (2, 2, 2), (2, 1, 2), (1, 1, 1), (1, 0, 1)):  # HIT ok, MISS ok, MISS->IDLE, IDLE ok, IDLE->HIT
        cand = [i for i, p in zip(idx, pred) if y[i] == true and p == pr]
        chosen += cand[:n]
    fig, axes = plt.subplots(len(chosen), 2, figsize=(14, 3.9 * len(chosen)))
    axes = np.atleast_2d(axes)
    for r, i in enumerate(chosen):
        img = X[i]
        cam, c = gradcam(m, X, i)
        cam = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize((img.shape[1], img.shape[0]), Image.BILINEAR)) / 255.0
        p = proba[list(idx).index(i)]
        title = f"{names[i]} | true {he.CLASSES[y[i]]} -> predicted {he.CLASSES[c]} ({p[c]:.0%})"
        axes[r, 0].imshow(img)
        axes[r, 0].set_title(title, fontsize=9)
        axes[r, 0].axis("off")
        axes[r, 1].imshow(img)
        axes[r, 1].imshow(cam, cmap="jet", alpha=0.45)
        axes[r, 1].set_title("Grad-CAM", fontsize=9)
        axes[r, 1].axis("off")
    fig.tight_layout()
    fig.savefig(file, dpi=70)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--res", required=True)
    ap.add_argument("--seeds", type=int, default=2)
    a = ap.parse_args()

    X = np.load(CACHE / f"img_{a.res}.npy")
    d = np.load(CACHE / "meta.npz")
    y, t, names = d["y"], d["t"], d["names"]
    g = he.bursts(t)
    b = he.blocks(t, g)
    short = a.backbone.split(".")[0]
    RES.mkdir(parents=True, exist_ok=True)
    result = {"backbone": a.backbone, "resolution": a.res, "epochs": EPOCHS, "seeds": []}
    for seed in range(a.seeds):
        proba = np.zeros((len(y), 3))
        t0 = time.time()
        for k, (tr, te) in enumerate(he.splits("blocks", y, g, b, 0)):
            m = train(a.backbone, X, y, tr, seed)
            proba[te] = predict(m, X, te)
            acc = (proba[te].argmax(1) == y[te]).mean()
            print(f"seed {seed} block {k}: acc {acc:.3f}  ({time.time() - t0:.0f} s)", flush=True)
            if seed == 0 and k == he.N_BLOCKS - 1:
                gradcam_sheet(m, X, y, names, te, proba[te], CACHE / f"gradcam_{short}_{a.res}.png")
            del m
            torch.cuda.empty_cache()
        p = proba.argmax(1)
        r = he.metrics(y, p)
        r["ci95_accuracy"] = he.bootstrap_ci(y, p, g)
        r["seed"] = seed
        r["errors"] = [f"{names[i]} -> {he.CLASSES[p[i]]}" for i in np.where(p != y)[0]]
        result["seeds"].append(r)
        print(f"== seed {seed}: blocks acc {r['accuracy']:.3f} CI95 {[round(v, 3) for v in r['ci95_accuracy']]} "
              f"F1 {r['macro_f1']:.3f} recalls {r['recall']}", flush=True)
        # Written after every seed. The original script wrote only at the very end, and lost the result of seed 0.
        (RES / f"step2_finetune_{short}_{a.res}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
