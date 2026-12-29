"""The 11 pretrained backbones (via timm), the training recipe and the inference code.

Recipe, fixed on the 2025 practice tool images and never tuned on the real games:
  AdamW (1e-4 body / 1e-3 head, weight decay 0.05), cosine schedule, 12 epochs, batch 8, class-weighted cross-entropy;
  horizontal flip per image; ONE random crop (85-100 %) per batch; brightness / contrast +-15 % per image;
  mixed precision fp16 for training, fp32 for inference (in fp16, EfficientNet-B0 features overflow to NaN).
Frames are 448x252. Swin needs a size that fits its windows: 2 rows are added at the top and at the bottom (256). They
are zeros added AFTER normalisation, so they have the mean colour of the normalisation, not black.

The order of the random calls matters for exact reproduction: do not reorder.
"""
import time
import warnings

import numpy as np
import torch
import torch.nn.functional as Fnn

warnings.filterwarnings("ignore", message="Detected call of `lr_scheduler.step")
EPOCHS, BATCH = 12, 8
# timm options that let a ViT made for 224x224 take 448x252: position embeddings are interpolated, and the image is
# padded up to a multiple of the patch size.
VIT = dict(dynamic_img_size=True, dynamic_img_pad=True)
MODELS = {
    "efficientnet_b0.ra_in1k": {},                      # reference
    "mobilenetv3_large_100.ra_in1k": {},
    "resnet18.a1_in1k": {},
    "resnet50.a1_in1k": {},
    "regnety_016.tv2_in1k": {},
    "efficientnet_b3.ra2_in1k": {},
    "convnext_tiny.in12k_ft_in1k": {},
    "swin_tiny_patch4_window7_224.ms_in1k": dict(img_size=(256, 448)),
    "vit_small_patch14_dinov2.lvd142m": dict(dynamic_img_size=True),    # 448 and 252 are multiples of 14: no padding
    "vit_base_patch16_224.augreg2_in21k_ft_in1k": VIT,
    "vit_base_patch16_clip_224.openai": VIT,
}
REFERENCE = "efficientnet_b0.ra_in1k"


def create(name, n_classes, dev, pretrained=True):
    import timm
    net = timm.create_model(name, pretrained=pretrained, num_classes=n_classes, **MODELS[name]).to(dev)
    cfg = timm.data.resolve_data_config({}, model=net)
    mean = torch.tensor(cfg["mean"], device=dev).view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"], device=dev).view(1, 3, 1, 1)
    pad = "swin" in name

    def prep(x):
        x = (x - mean) / std
        return Fnn.pad(x, (0, 0, 2, 2)) if pad else x          # 252 -> 256 rows
    return net, prep


def to_batch(X, idx, dev):
    """uint8 frames (N, H, W, 3) in memory -> float batch (N, 3, H, W) in [0, 1] on the device."""
    return torch.from_numpy(np.ascontiguousarray(X[idx])).to(dev).permute(0, 3, 1, 2).float() / 255.0


def augment(x):
    B, _, H, W = x.shape
    # horizontal flip, drawn per image
    flip = torch.rand(B, device=x.device) < 0.5
    x = torch.where(flip.view(B, 1, 1, 1), x.flip(3), x)
    # ONE crop for the whole batch (85-100 % of each side), stretched back to full size
    s = float(np.random.uniform(0.85, 1.0))
    h, w = int(H * s), int(W * s)
    i, j = np.random.randint(0, H - h + 1), np.random.randint(0, W - w + 1)
    x = Fnn.interpolate(x[:, :, i:i + h, j:j + w], size=(H, W), mode="bilinear", align_corners=False)
    # brightness and contrast, per image; contrast is taken around the mean of the image
    bri = torch.empty(B, 1, 1, 1, device=x.device).uniform_(0.85, 1.15)
    con = torch.empty(B, 1, 1, 1, device=x.device).uniform_(0.85, 1.15)
    m = x.mean((1, 2, 3), keepdim=True)
    return ((x - m) * con + m * bri).clamp(0, 1)


@torch.no_grad()
def predict(net, prep, X, idx, dev, output=lambda o: o.float().softmax(1)):
    net.eval()
    out = []
    for k in range(0, len(idx), 32):
        o = net(prep(to_batch(X, idx[k:k + 32], dev)))          # fp32: in fp16 the features overflow (NaN)
        out.append(output(o).float().cpu().numpy())
    return np.concatenate(out)


def finetune(name, X, y, tr, dev, epochs, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net, prep = create(name, 3, dev)
    # the new 3-class layer learns ten times faster than the pretrained body
    head = list(net.get_classifier().parameters())
    ids = {id(p) for p in head}
    body = [p for p in net.parameters() if id(p) not in ids]
    opt = torch.optim.AdamW([{"params": body, "lr": 1e-4}, {"params": head, "lr": 1e-3}], weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * int(np.ceil(len(tr) / BATCH)))
    # class weights: inverse frequency, worth 1 on average over the training frames
    cnt = np.bincount(y[tr], minlength=3)
    weights = torch.tensor(len(tr) / (3 * np.maximum(cnt, 1)), dtype=torch.float32, device=dev)
    scaler = torch.amp.GradScaler("cuda")
    skipped = 0
    net.train()
    for _ in range(epochs):
        perm = np.random.permutation(tr)
        for k in range(0, len(perm), BATCH):
            idx = perm[k:k + BATCH]
            if len(idx) < 2:            # a last batch of one image: skipped
                continue
            with torch.autocast("cuda", dtype=torch.float16):
                logits = net(prep(augment(to_batch(X, idx, dev))))
            loss = Fnn.cross_entropy(logits.float(), torch.from_numpy(y[idx]).to(dev), weight=weights)     # in fp32
            if not torch.isfinite(loss):            # fp16 overflow: drop the step, keep the schedule aligned, count it
                skipped += 1
                opt.zero_grad()
                sched.step()
                continue
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
    return net, prep, skipped


def latency(name, dev):
    """Milliseconds per frame (batch 1, fp32) and millions of parameters."""
    net, prep = create(name, 3, dev)
    net.eval()
    x = torch.rand(1, 3, 252, 448, device=dev)
    with torch.no_grad():
        for _ in range(10):             # warm-up
            net(prep(x))
        # CUDA calls return before the work is done: wait for the GPU before reading the clock
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(50):
            net(prep(x))
        torch.cuda.synchronize()
    n = sum(p.numel() for p in net.parameters())
    return round((time.time() - t0) / 50 * 1000, 2), round(n / 1e6, 2)
