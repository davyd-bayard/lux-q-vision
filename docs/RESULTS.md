# Log of the results, failures included

Balanced accuracy = mean of the three recalls (HIT, IDLE, MISS). Unless stated otherwise, brackets are 95 % bootstrap
intervals. Figures come from the JSON files and probability arrays in `results/`; the few that do not are marked
"document only".

| Step | Date (2026) | Question | Outcome |
|---|---|---|---|
| 1 | 30 Nov | Is the 81 % of the 2025 notebook real? | No: 66 % when tested on blocks of time |
| 2 | 1 Dec | What is limiting on the 2025 images? | Resolution and features; frozen EfficientNet-B0 reaches 80 % |
| 3 | 2-13 Dec | Label 9 real games | 424 clips, 372 labelled casts |
| 4 | 13 Dec | Does the step 2 model, trained on the 2025 images, work in real games? | No: 33 % balanced accuracy, chance level |
| 5 | 13 Dec | And after fine-tuning on real games? | 66.8 % (colour leak) |
| 6 | 13-19 Dec | Which backbone? | Swin-T 83.1 %, RegNetY 82.2 %, a tie (colour leak) |
| 7 | 24 Dec | Check before the final test | The colour leak is found; everything is run again: RegNetY 78.2 % |
| 8 | 24 Dec | Single test on a tenth game | RegNetY 88.4 % [81-95], ResNet-50 82.9 %, EfficientNet-B0 59.5 % |
| 9 | 27 Dec | Two more held-out games, same weights | RegNetY 88.6 % [82-94] on the two; 88.5 % [84-93] on the three |

## Step 1. The 81 % that did not reproduce

The 2025 notebook announced 81 % on 27 test images. All 271 images (87 HIT, 129 IDLE, 55 MISS) come from one evening in
the practice tool, 21:30 to 22:50 on 11 November 2025, so many are near duplicates: grouping images less than 4 s apart
leaves 204 bursts.

- Same split as the notebook, 3 seeds: 63.0, 66.7 and 70.4 %. The 81 % was not found again. 10 of the 27 test images
  had a burst twin in training.
- Same recipe, accuracy by splitting rule: random 5-fold 77.1 % [71.5-82.7]; bursts kept together 71.2 % [64.2-77.8];
  contiguous blocks of time 65.7 % [58.9-72.2], macro-F1 0.60, MISS recall 29 %. Always answering IDLE gives 47.6 %.
- **66 % is the reference**, not 81 %.

(`early_study/honest_evaluation.py`, `results/early/step1_*.json`)

## Step 2. Frozen features on the 2025 images

60 combinations of backbone, resolution and pooling, logistic regression on top, validation by blocks of time.

- Average accuracy by resolution (224 / 448 / 672 / 896): 66.9 / 72.3 / 71.4 / 72.4 %.
- Average by backbone: EfficientNet-B0 76.9, ResNet-50 74.3, MobileNetV2 72.1, ConvNeXt-T 65.3, DINOv2-S 65.2 %.
- Kept: EfficientNet-B0, 448x252, average + max pooling: 80.1 % [73.9-85.8], MISS recall 45 %. As the best of 60, it is
  optimistic.
- Fine-tuning the same network gave 74.9 % (document only: the script wrote its results at the very end and was stopped
  during its second seed; the version in this repository saves after each seed).

(`early_study/probe_grid.py`, `results/early/step2_probe_grid.json`)

## Step 3. Nine real games

The games were played between 2 and 12 December 2026. 424 clips: 140 hits on a champion, 120 hits on a minion or monster, 112 misses, 48 key presses without a cast,
4 still ambiguous. The automatic detector settled 169 clips and AI agents reading contact sheets settled 188. They left 67 as
ambiguous, settled by the author: 50 misses, 12 hits, 1 without cast, 4 still ambiguous.
Blind check by the author on 30 of the settled clips, stratified by verdict: 8 of 8 agree for the detector, 20 of 22 for the
agents (91 %, Wilson interval 72-97). The author's verdict replaces the original on those 30, so the label files read
161 detector, 166 agents, 97 author (67 + 30).

## Step 4. The model trained on the 2025 images, in real games

This is the model of step 2 (frozen EfficientNet-B0 and logistic regression, 80.1 % plain accuracy on the 2025 images), not the
MobileNetV2 notebook of step 1, which was never run on real games.

33.0 % balanced accuracy [31.9-34.0], chance level for three classes (33.5 % [32.7-34.4] on the corrected frames, the
figure quoted elsewhere, with recalls HIT 8.1, IDLE 91.6, MISS 0.9 % and a plain accuracy of 61 %, against 65 % for always
answering IDLE; `results/early/step7_2025_model_clean_frames.json`). It answers IDLE nearly always (recalls: HIT 5.7,
IDLE 92.4, MISS 0.9 %). A logistic regression on the same frozen features, trained on 8 real games and tested on the
ninth, gives 60.6 %: the data changed, not only the difficulty. (That last figure is affected by the colour leak.)

## Steps 5 and 6. Fine-tuning and benchmark: figures with the colour leak

Three folds of three whole games: a game is never in training and test at once. **These figures are not valid
estimates**, see step 7. `python bench/summarize.py --v1` recomputes them.

| Model (19 Dec) | Seeds 0 / 1 / 2 | Mean +- sd | HIT / IDLE / MISS recall | Cast AUC | Ensemble of 3 seeds |
|---|---|---|---|---|---|
| Swin-T | 86.3 / 80.9 / 82.2 | 83.1 +- 2.8 | 88.3 / 98.6 / 62.5 | 0.874 | 85.1 [82.2-87.7] |
| RegNetY-016 | 82.8 / 80.9 / 82.9 | 82.2 +- 1.1 | 91.1 / 99.0 / 56.5 | 0.875 | 83.6 [81.5-85.4] |
| ConvNeXt-T | 78.5 / 75.3 / 73.6 | 75.8 +- 2.5 | 79.0 / 95.6 / 52.9 | 0.839 | 79.6 [74.3-84.2] |
| MobileNetV3-L | 71.4 | one seed | 78.5 / 99.6 / 36.0 | 0.678 | |
| EfficientNet-B0 (13 Dec, local) | 66.8 | one seed | 77.7 / 99.3 / 23.4 | 0.680 | |

Swin-T minus RegNetY (ensembles): +1.5 points, interval [-0.95; +3.5]. A tie. The 86.3 % of the first run was partly luck:
the next two seeds gave 80.9 and 82.2 %.

First run of 13 December, 11 models, one seed (document only, balanced accuracy after fine-tuning, frozen probe in
brackets): Swin-T 86.3 (66.5), RegNetY 82.8 (56.0), ConvNeXt-T 78.5 (64.0), ResNet-50 75.0 (64.2), ViT-B in21k 70.7 (66.5),
ResNet-18 64.8 (58.5), EfficientNet-B0 63.5 (63.6), DINOv2-S 61.4 (60.2), CLIP ViT-B 61.4 (71.4), EfficientNet-B3 51.1
(62.6), MobileNetV3 failed.

What went wrong on the way:
- **Lost outputs.** The Kaggle session restarted and the files of 13 December were wiped; only the table copied by hand
  is left. Results are now also printed in the log (`RESJSON` lines).
- **MobileNetV3 bug.** Features were stored in an array of size `num_features` (960), while the network outputs 1280
  values. The real output size is now used.
- **EfficientNet-B0 overflows in fp16** at inference (NaN): prediction runs in fp32.
- The recipe was set for a CNN, which handicaps the ViTs. The low score of EfficientNet-B3 is unexplained.
- EfficientNet-B0 scored 66.8 % locally and 63.5 % on Kaggle. The two runs also differ in precision (fp32 / fp16) and in
  frame compression, so the gap is not only noise.

## Step 7. The colour leak

**The defect.** IDLE frames were written to disk by ffmpeg as JPEG when a game was cut. HIT, MISS and series frames were
read later from the clips, as raw RGB. The video is BT.709; ffmpeg keeps that matrix inside the JPEG, and JPEG readers
assume BT.601. The same instant therefore has slightly different colours through the two routes: about 2 levels out of
255, invisible to the eye, but perfectly tied to the class.

**The test** (`tools/check_colour_path.py`, raw output in `results/colour_leak/test.json`). 120 instants without any
IDLE frame among them (72 HIT, 48 MISS, 40 per fold), scored by the EfficientNet-B0 models of step 5 on games they had
not seen:

| Same 120 frames (72 HIT, 48 MISS) | Called IDLE |
|---|---|
| Raw route, as in the first dataset | 15 (12.5 %) |
| ffmpeg JPEG route, as IDLE frames were | 115 (95.8 %) |
| Same colour shift, opposite direction | 0 (0 %) |

Same pictures, same models: only the route of the pixels changes. Mean colour gap on these 120 frames: +1.5 / +1.8 / -0.8 on
R / G / B (the +1.7 / +2.1 / -0.8 of amendment 1 was measured on 8 clips).

**What it means.** Models had learned the colour route as a feature of IDLE. All balanced accuracies of steps 5 and 6
include an IDLE recall (about 99 %) that is too easy to reach, and errors that a clean model would make differently. The
test was run on EfficientNet-B0 only:
the weights of the other models had not been kept. Hit against miss (cast AUC) compares frames of the same route, so
it is not directly affected. Masking the interface would not have shown the problem.

**The fix.** One function extracts every frame (`capture/extract.py`), a test checks that one instant gives identical
pixels whatever its class (`tests/test_extraction.py`), and a control was added: `before_cast` frames, 1.0 s before the
cast, come from the clips and should be called IDLE. The search for similar defects led to two more changes (see "Known
data issues"). All 11 models are trained again.

### Benchmark on the corrected dataset
Balanced accuracy in %, seed 0 for all 11 models, seeds 1 and 2 for the three best and the reference (rule of amendment 1).

| Model | Frozen probe | Fine-tuned, seeds 0 / 1 / 2 | Mean +- sd | HIT / IDLE / MISS recall | Cast AUC | Ensemble of 3 seeds | `before_cast` called IDLE |
|---|---|---|---|---|---|---|---|
| RegNetY-1.6GF | 52.1 | 81.7 / 76.4 / 76.6 | 78.2 +- 3.0 | 85.6 / 97.8 / 51.4 | 0.840 | 79.6 [78.0-81.2] | 95 % |
| ResNet-50 | 53.9 | 73.2 / 74.7 / 71.2 | 73.0 +- 1.8 | 92.6 / 94.6 / 31.8 | 0.781 | 74.0 [69.0-79.3] | 97 % |
| ConvNeXt-T | 55.5 | 72.4 / 71.4 / 68.4 | 70.7 +- 2.1 | 72.5 / 88.0 / 51.7 | 0.842 | 73.2 [62.8-82.6] | 77 % |
| Swin-T | 54.8 | 71.4 | one seed | 79.4 / 87.9 / 46.8 | 0.832 | | 74 % |
| ViT-B/16 | 55.0 | 67.2 | one seed | 72.5 / 84.2 / 45.0 | 0.808 | | 67 % |
| MobileNetV3-L | 54.6 | 57.9 | one seed | 58.3 / 88.3 / 27.0 | 0.679 | | 78 % |
| ResNet-18 | 50.7 | 56.6 | one seed | 72.1 / 87.7 / 9.9 | 0.739 | | 74 % |
| EfficientNet-B0 | 52.1 | 54.4 / 54.3 / 60.8 | 56.5 +- 3.7 | 54.9 / 89.7 / 24.9 | 0.671 | 57.0 [50.4-64.0] | 83 % |
| DINOv2 ViT-S/14 | 50.5 | 52.6 | one seed | 50.2 / 80.5 / 27.0 | 0.585 | | 66 % |
| EfficientNet-B3 | 54.5 | 51.7 | one seed | 38.1 / 91.0 / 26.1 | 0.665 | | 83 % |
| CLIP ViT-B/16 | 57.0 | 50.8 | one seed | 34.8 / 74.2 / 43.2 | 0.534 | | 53 % |

- RegNetY minus ResNet-50 (ensembles): +5.6 points [1.1-9.5].
- Against the leaky version, same seed 0: Swin-T 86.3 -> 71.4, RegNetY 82.8 -> 81.7, ConvNeXt-T 78.5 -> 72.4, ResNet-50
  75.0 -> 73.2, CLIP 61.4 -> 50.8. The new dataset differs by the colour route, the key frames and the frame type at once, so the drop cannot be
  attributed to the colours alone.
- The frozen probes go from 56-71 % to 50-57 %. They read the pooled output only, which dilutes a small object.
- Fine-tuning gains 12 to 30 points for five models, moves five others by -3 to +6 points, close to seed noise, and costs CLIP 6.
- EfficientNets and MobileNetV3: no training step was skipped for a non-finite loss (`skipped_steps`), but training ran in fp16
  with a batch of 8 and was not repeated in fp32. Their low rank may come from the recipe.
- Swin-T missed the top three by one point and got no extra seed. The order between ranks 2 and 4 is not established.

### Masked interface
Trained and tested with the interface painted gray, 3 seeds.

| Model | Full image | Interface masked | Difference (ensembles) | Cast AUC, full / masked |
|---|---|---|---|---|
| RegNetY-1.6GF | 78.2 +- 3.0 | 71.8 +- 0.9 | -6.6 [-12.3; -0.2] | 0.840 / 0.840 |
| ResNet-50 | 73.0 +- 1.8 | 62.6 +- 0.7 | -9.7 [-15.6; -3.9] | 0.781 / 0.800 |

The loss is mostly on IDLE against the rest (RegNetY ensemble: 50 IDLE frames called HIT instead of 5). HIT and MISS stay as
separable (cast AUC), but recalls fall too: HIT 85.6 to 82.3 %, MISS 51.4 to 44.4 % (RegNetY, mean of 3 seeds).
The masked frames still show the "ROOTED" text. It only appears above champions, yet the RegNetY ensemble finds 120 of 133
champion hits and 102 of 114 minion or monster hits: about the same share. The word is not necessary; whether it helps on
champions is untested, since the two groups also differ in how their frames were dated.

Occlusion check (RegNetY, seed 0, the 280 HIT and MISS test frames it gets right, 56-pixel grey square, step 28): the most
influential square is in the scene for 206 frames, on the spell bar for 71, over the chat for 3
(`results/occlusion_stats.txt`).

### Before-cast frames learned as IDLE
| Model | Without | With | `before_cast` called IDLE, without / with |
|---|---|---|---|
| RegNetY-1.6GF | 78.2 +- 3.0 | 79.1 +- 1.0 | 95.0 / 99.8 % |
| ResNet-50 | 73.0 +- 1.8 | 76.0 +- 0.9 | 96.5 / 99.9 % |

Difference between ensembles: RegNetY +0.3 [-1.9; +3.1], ResNet-50 +3.5 [0.0; +5.7]. On the held-out games below, this variant
is 2 to 3 points lower for RegNetY (96 hits found instead of 106 over three games). Harmless rather than free.

### Single test on game p10
Ensembles of 3 seeds trained on the 9 games, one pass (protocol: [PROTOCOL.md](PROTOCOL.md)). 43 HIT, 18 MISS, 111 IDLE.

| Model | Balanced accuracy | Each seed | HIT / MISS / IDLE found | Cast AUC | `before_cast` called IDLE |
|---|---|---|---|---|---|
| **RegNetY-1.6GF (main)** | **88.4** [81.0-95.0] | 87.6 / 85.3 / 84.2 | 38 / 14 / 110 | 0.912 | 61 of 61 |
| ResNet-50 (second) | 82.9 [75.0-91.0] | 82.3 / 76.2 / 83.2 | 40 / 10 / 111 | 0.899 | 60 of 61 |
| EfficientNet-B0 (reference) | 59.5 [50.3-68.3] | 58.9 / 59.0 / 62.4 | 13 / 9 / 109 | 0.594 | 60 of 61 |
| RegNetY, hard negatives | 85.3 [77.4-92.6] | 85.3 / 86.6 / 81.7 | 34 / 14 / 110 | 0.875 | 61 of 61 |
| ResNet-50, hard negatives | 84.4 [76.5-92.3] | 75.6 / 79.6 / 82.9 | 38 / 12 / 109 | 0.897 | 61 of 61 |

The score is above the cross-validation (79.6 %). With 18 misses, one image is worth 1.9 points, and the interval says
nothing about other games. The final models also trained on 9 games instead of 6. The order of RegNetY and ResNet-50 is not
established by this test: they differ on 9 frames of 172 (RegNetY alone right on 5, ResNet-50 alone on 4).
Of the 71 clips, 8 have no cast and 2 no known cast time, none is ambiguous: 61 are scored.

### Two more held-out games, p11 and p12 (27 December)
The plan of 13 December asked for two or three test games; only one had been played by 24 December. Two more were
played on 27 December. Amendment 3 of [PROTOCOL.md](PROTOCOL.md) was written before the videos were cut: same weights, no
retraining, same labelling procedure, main figure = RegNetY ensemble on p11 + p12, then the three games pooled. The score of
p10 was already known when they were played. Saved probabilities: `results/holdout/`; report: `bench/holdout_three_games.py`.

| Model | p11 + p12 (main) | p10 + p11 + p12 | p10 / p11 / p12 | HIT / MISS / IDLE found, 3 games | Cast AUC, 3 games | `before_cast` called IDLE |
|---|---|---|---|---|---|---|
| **RegNetY-1.6GF (main)** | **88.6** [82.0-94.3] | **88.5** [83.8-92.8] | 88.4 / 90.5 / 88.1 | 106 / 33 / 299 | 0.895 | 161 of 163 |
| ResNet-50 (second) | 82.2 [75.1-89.2] | 82.5 [77.3-87.8] | 82.9 / 83.7 / 80.7 | 113 / 23 / 299 | 0.898 | 160 of 163 |
| EfficientNet-B0 (reference) | 71.2 [63.8-78.3] | 66.9 [61.1-72.9] | 59.5 / 75.8 / 70.3 | 61 / 22 / 295 | 0.649 | 154 of 163 |
| RegNetY, hard negatives | 87.6 [81.5-92.9] | 86.7 [81.9-91.3] | 85.3 / 85.7 / 89.9 | 96 / 34 / 300 | 0.876 | 163 of 163 |
| ResNet-50, hard negatives | 86.3 [79.5-92.7] | 85.6 [80.5-90.6] | 84.4 / 90.5 / 82.8 | 110 / 28 / 299 | 0.883 | 163 of 163 |

Three games: 121 HIT, 42 MISS, 301 IDLE. p11: 28 / 12 / 81. p12: 50 / 12 / 109. Intervals: bootstrap over clips and blocks
of 5 IDLE frames inside the games given; they say nothing about other games or other players.

- **The first game was not a lucky draw.** The two new games give the same score as p10, each within 2.5 points.
- **Still above cross-validation (79.6 %).** Two likely reasons. The final models trained on 9 games instead of 6. And the
  test leaves out unclear casts (see labels below), where the training games had them settled by the author, mostly as
  misses. The test is a little easier.
- **Order of the finalists.** RegNetY minus ResNet-50 on the three games: +6.0 points [0.8; 11.4] (paired bootstrap, not
  planned in the protocol). They differ on 27 frames of 464. Hard negatives: -1.9 [-6.0; +2.3] for RegNetY (96 hits found
  instead of 106, 34 misses instead of 33), +3.1 for ResNet-50.
- **Champion hits are the remaining weak spot on HIT.** RegNetY finds 46 champion hits of 56 and 60 minion or monster hits
  of 65; 9 of the 10 missed champion hits are called MISS.
- **Bitrate.** p12 was recorded at 10 Mbit/s, all other games at 2.5 Mbit/s (same frame structure). Known before the test,
  not excluded. RegNetY scores 88.1 % on it.

Labels of p11 and p12, made before any prediction. p11: 56 clips; the detector settles 28 (15 champion hits, 13 without
cast); two agents read the other 28 separately and agree on 26; the third settles 2. p12: 93 clips; detector 38 (15 and
23); agents agree on 49 of 55; the third settles 6. The 8 disagreements are all "miss" against "ambiguous": the third agent,
with a denser contact sheet, says miss 3 times and ambiguous 5 times. 11 casts are left out as ambiguous (3 in p11, 8 in
p12): the projectile leaves the screen, the target is hidden, or the cast falls at the very end of the clip.
Scored casts: 40 in p11, 62 in p12. Not reviewed by the author yet. One practical note: two agents shared a temporary
folder for an image cropping script and one overwrote the other's; that script holds no verdict.

## Known data issues

**Other differences between IDLE frames and the rest**, looked for after the colour leak (games p01 to p09;
`results/idle_context.json` gives the time of each IDLE frame):
- *Key frames.* The recordings have one H.264 key frame every 2 s, and IDLE frames, one every 12 s of quiet play, fall on a grid
  of 0.5 s: 401 of 1,053 fall on a key frame (38 %), against 7 of 358 HIT and MISS test frames (2 %). In the first version, IDLE
  errors were rarer on key frames in 9 runs out of 10. On 45 pairs of neighbouring frames, the key frame was only
  0.5 % sharper (median), and in 28 pairs out of 45: no clear effect of compression shown. **Fixed as a precaution**: these frames are now
  a separate role, `idle_keyframe`, out of training and of the main score (652 IDLE frames are left).
- *B frames.* For the same reason, IDLE frames were never B frames, while two thirds of the other instants were.
  **Fixed**: every other frame is moved to the nearest P frame (0.05 s at most).
- *Quiet moments.* IDLE frames are taken at least 2 s before and 5 s after any press of the Q key, so they show less fighting.
  **Not fixed, measured**: by the `before_cast` control, and by a variant trained with those frames (see above).
- *Q on cooldown.* 30 % of the IDLE frames are within 8 s of the last press, the others later: the state of the Q icon differs between
  classes. **Measured** by the masked interface.

**Labels and frame selection**
- 13 of the 260 hits have no impact time, so they give no HIT test frame (247). All 13 were judged by the author, and 12
  of them were formerly ambiguous, while the 50 formerly ambiguous misses stay in the test. HIT is thus slightly easier
  than it should be. One miss has no cast time (111 of 112).
- 120 of the 133 champion hits in the test were dated by the detector of the "ROOTED" text, at the first frame where the
  text shows. A model can read that text; the HUD mask does not hide it, since it is drawn in the scene. Minion and
  monster hits do not show it.
- The HUD mask leaves out the panel of the selected target (top left).
- IDLE frames include everything that is not a cast: walking, shop, death.
- The impact of a hit is dated on the original recording; the frame shown to the model can be up to 0.05 s away.
- The random crop is drawn once per batch, not per image (kept as is, to stay comparable).
- One player, one champion, one screen resolution, one interface setting.
