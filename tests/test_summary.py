"""The numbers printed in the documents come out of the saved probabilities."""
import json
from pathlib import Path

import numpy as np
from data import make_labels
from metrics import balanced_accuracy, cast_auc
from summarize import v1_meta

RES = Path(__file__).resolve().parent.parent / "results"
NEW = json.loads((RES / "meta_public.json").read_text(encoding="utf-8"))
V1_META = v1_meta(NEW)
V1 = {"swin_tiny_patch4_window7_224": ([0.8628, 0.8086, 0.8216], 0.851), "regnety_016": ([0.8275, 0.8087, 0.8288], 0.836),
      "convnext_tiny": ([0.785, 0.753, 0.736], 0.796)}


def score(p, meta=V1_META):
    y = make_labels(meta)[1]
    s = y >= 0
    return balanced_accuracy(y[s], p[s].argmax(1))


def test_v1_leaky_benchmark():
    for name, (seeds, ensemble) in V1.items():
        P = [np.load(RES / "v1_leaky" / f"{name}_g{s}_proba_finetune.npy").astype(float) for s in range(3)]
        d = 4 if name != "convnext_tiny" else 3                 # ConvNeXt is written with 3 decimals above
        assert [round(score(p), d) for p in P] == seeds, name
        assert round(score(np.mean(P, 0)), 3) == ensemble, name


def test_json_and_probabilities_agree():
    for folder, meta in (("v1_leaky", V1_META), ("cv", NEW), ("hud_mask", NEW), ("hard_negatives", NEW)):
        for f in sorted((RES / folder).glob("*_g?.json")):
            r = json.loads(f.read_text(encoding="utf-8"))["finetune"]
            p = np.load(f.with_name(f.stem + "_proba_finetune.npy")).astype(float)
            assert abs(score(p, meta) - r["balanced_accuracy"]) < 1e-9, f.name
            assert abs(cast_auc(meta, p)[0] - r["cast_auc"]) < 1e-9, f.name


def test_early_steps():
    for name, v in (("step4_2025_model", 0.330), ("step5_finetuned_b0", 0.668)):
        assert round(score(np.load(RES / "early" / f"{name}_proba.npy")), 3) == v, name


def test_colour_leak_numbers():
    r = json.loads((RES / "colour_leak" / "test.json").read_text(encoding="utf-8"))
    assert len(r["rows"]) == r["all"]["n"] == 120
    for k in ("raw_route", "jpeg_route", "opposite_shift"):
        assert sum(x[k] == "IDLE" for x in r["rows"]) == r["all"][f"called_idle_{k}"]
