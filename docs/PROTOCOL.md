# Single test on game p10: frozen protocol

*Written on 24 December 2026, before any labelling of p10, before any retraining, and before looking at a single image
of p10. This is a translation; the original French file has SHA-256
`ab1dc860b9b5c904f1e9daf3de95ad1bc689b4cc6f14cee149a0a89c21f40b0b`. Parts replaced by [amendment 1](#amendment-1) are
marked (A1); [amendment 2](#amendment-2) also changes which frames are used.*

## Data
- p10 = the game of 23 December 2026 (71 clips, 168 IDLE frames), never used to train or to choose a model.
- Training: the 9 full games p01 to p09, training labels unchanged (`bench/data.py`, `make_labels`).

## Models (chosen before, on the cross-validation of 19 December) (A1)
1. **Main: Swin-Tiny**, ensemble (mean of the probabilities) of seeds 0, 1, 2.
2. **Second: RegNetY-016**, same ensemble.
3. Reference: EfficientNet-B0, same ensemble.

Recipe unchanged (12 epochs, AdamW 1e-4 / 1e-3, batch 8, 448x252, fp16). No tuning after reading p10.

## Labels of p10
- Automatic detector ("Light Binding" cast bar, "ROOTED" text), thresholds unchanged.
- `to_review` clips: two agents read the contact sheets independently, following `capture/LABELING_GUIDE.md`, without
  knowing the predictions of the models. A third one settles disagreements. `ambiguous` = excluded from the test, and
  counted.
- Labels not reviewed by the author: to be stated wherever the result is. If he corrects them later, both figures are
  published.

## Frames and metrics (same as steps 4 to 6)
- HIT = frame at impact; MISS = cast + 0.6 s; IDLE = all IDLE frames.
- Same reduction (bicubic 448x252, then JPEG quality 95, as in the cross-validation dataset).
- **Main metric: balanced accuracy of the main model (ensemble).** Also: recalls, confusion matrix, each seed alone,
  hit / miss AUC per cast (max of P(HIT) over 8 frames).
- 95 % CI: bootstrap over clips (HIT, MISS) and over blocks of 5 consecutive IDLE frames. It describes the uncertainty
  **inside this game**, not between games.
- Expected if the model generalises: a value close to the cross-validation (83 % for Swin-T, 82 % for RegNetY). (A1:
  those two figures are contaminated; the new cross-validation takes their place.)

## Control of the interface shortcut (secondary, cross-validation on p01 to p09)
The icon of the Q on cooldown and the cast bar are visible in the interface: a model could read them instead of the
spell. Swin-T and RegNetY (A1) are retrained (seeds 0, 1, 2, same 3 folds) with the HUD, the minimap, the chat and the
cast bar masked in training **and** in test. Zones in 448x252: y >= 205; x >= 358 and y >= 118; x < 156 and y >= 155;
190 <= x < 258 and y >= 170; y < 10. EfficientNet-B0 is also run again without mask with 3 seeds (one seed so far).

All results are published, whatever they are.

## Amendment 1

*Written in the evening of 24 December 2026. No model has been applied to p10 yet, and no result exists on the corrected
dataset. Translation; the original has SHA-256 `8057c2c841a1b36e7273411e2fd34c302469542a745a2dcd1c3bf87b84140268`.*

**Why.** IDLE frames were written by ffmpeg as JPEG, while HIT, MISS and series frames were read as raw rgb24. The same
instant does not have the same colours through the two routes (mean gap +1.7 / +2.1 / -0.8 on R / G / B, measured on
8 clips). The IDLE class could therefore be recognised by its colour. The benchmarks of 13 and 19 December are
contaminated, and so is the choice of the finalists. The final training started on 24 December at 17:43 was stopped and
is not used.

**What changes**
1. **A single route** for every frame, p10 included: ffmpeg `-ss`, JPEG `-q:v 2`, bicubic reduction, JPEG quality 95
   (`capture/extract.py`).
2. **The benchmark of the 11 models is run again in full** (probe and fine-tuning, seed 0), same recipe, same folds.
3. **Finalists chosen by a rule**: the 3 best fine-tuned balanced accuracies (seed 0) get seeds 1 and 2.
   EfficientNet-B0, the reference, gets them too. The final order is that of the mean over the 3 seeds
   (`bench/bench.py --next`).
4. **Test on p10**: main model = first of that order, second = the next one, plus EfficientNet-B0. Ensembles of 3 seeds
   trained on the 9 games. One pass only.
5. **Masked interface**: run again for the first two, 3 seeds.
6. **Added control**: `before_cast` frames (1.0 s before the cast), from the clips, never trained on. The share predicted
   IDLE is published.

**What does not change.** Metrics, labels, training windows, CI, blind labelling rule, publication of all results. The
old figures (83.1 % and 82.2 %) stay quoted, with their defect.

## Amendment 2

*Written in the evening of 24 December 2026, before any training on the corrected dataset and before any prediction on
p10. Translation; the original has SHA-256 `92fb82c5a0b5158c1eca19aca70d05e2fa94679fc0aeca2bfd1ee1fddef8239e`.*

**Finding.** IDLE instants fall on a regular grid. 38 % coincide with an H.264 key frame (one every 2 s), against 2 % of
HIT and MISS frames. A key frame is compressed differently. The effect is not proven, but it is a second difference tied
to the class.

**Decision.** IDLE frames that fall on a key frame get the role `idle_keyframe`. They leave the training set and the main
score, on p01-p09 as on p10. The share predicted IDLE is published apart for them.

**Frame type.** The video pattern is fixed (I BBP BBP ..., 60 fps). The other IDLE frames are therefore all P frames, while
the instants of HIT, MISS, series and `before_cast` frames fell on a B frame two times out of three. Each one is moved
to the nearest P frame (3 frames at most, 0.05 s). Labels are computed on the original instant and do not change.

**Control.** The share of `before_cast` frames predicted IDLE must be close to the IDLE recall.

**p10.** The two agents agree on the 51 clips: the third one was not needed. Two clips have no known cast time (q009,
q070): excluded, as in the training games.

**Hard negatives (secondary, decided before any result).** IDLE frames are taken far from any cast, hence in quiet
moments. A model may learn "fight on screen" instead of "Q on screen". For the first two models, a variant is added where
the `before_cast` frames of the training games are learned as IDLE: cross-validation (`hard`, 3 seeds) and final models
(`finalhard`, 3 seeds). The main model of the p10 test remains the one **without** this variant. Both are published.

---

# Amendment 3: two more test games (p11, p12)

*Written on 27 December 2026 at 21:50, before the two videos were cut, before any labelling and before any prediction.
No image of these two games had been looked at; only file metadata was read (duration, bitrate, markers).
Translation; the original has SHA-256 `9eea70dba8b0e58c4a5e23c1062feb2f78ac243ad3f2462910c00e8912f6df4f`.*

## Why
The safeguard of 13 December planned 2 or 3 new games. The test of 24 December had only one (p10: 18 misses, interval
81-95). Two more games were played on 27 December. They complete the test, they do not replace it.

## Data
- p11 = recording of 27 December, 18:39 (1,567 s, 2.5 Mbit/s, 73 chapters).
- p12 = recording of 27 December, 20:43 (2,489 s, **10 Mbit/s**, 116 chapters). The bitrate is four times that of every
  other game. Same frame structure (I BBP, a key frame every 2 s). This encoding gap is known before the test: p12 is not
  excluded for it, and the gap is reported with the result.
- Never used to train or to choose. No retraining.

## Models: the weights of 24 December, unchanged
The same `final_*.pt` and `finalhard_*.pt` files as for p10 (hashes recorded before the test). Main: RegNetY-016, ensemble
of seeds 0-1-2. Second: ResNet-50. Reference: EfficientNet-B0. The "hard negatives" variant is published apart. No
threshold, no tuning.

## Labels
Same procedure as p10: detector (cast bar, ROOTED text), thresholds unchanged; `to_check` clips read by two agents
separately, following the labelling guide, without knowing the predictions; a third one settles the disagreements;
`ambiguous` clips and clips without a cast time are excluded and counted. Labels frozen (hashes) before the first
prediction.

## Frames
Same code as for p10 (same ffmpeg route, alignment on P frames, IDLE on key frames kept apart, JPEG quality 95).

## Indicators, decided now
1. **Main: balanced accuracy of RegNetY (ensemble) on p11 + p12 together**, the two games nobody has seen yet. 95 %
   interval: bootstrap over clips (HIT, MISS) and blocks of 5 IDLE frames, inside the games.
2. **The three test games together (p10 + p11 + p12)**: same computation. This is the figure of the complete test. p10
   enters with its predictions of 24 December, nothing recomputed.
3. Each game alone, with its counts. With three games the spread between games cannot be estimated by bootstrap: the three
   values are given.
4. As for p10: recalls, confusion, each seed, cast AUC, `before_cast` frames, IDLE on key frames, champion and minion hits
   apart. Same figures for ResNet-50, B0 and the variants.

## What will be written
All the figures above, whatever they are, including if they are lower than the 88.4 % of p10. The 88.4 % of p10 stays
quoted as it is. The headline figure becomes that of the three games together, with the three per-game values next to it.
If p12 departs clearly, the bitrate gap is given as a possible explanation, not as an excuse.
