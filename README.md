# lux-q-vision

Did Lux's Q hit? This project classifies single League of Legends screenshots into three classes:

- **HIT**: Light Binding (the Q) has just touched a champion, a minion or a monster;
- **MISS**: the Q is in flight and will touch nothing;
- **IDLE**: no Q on screen.

It starts from a 2025 notebook on practice tool images and ends with a benchmark of 11 pretrained vision
models on 9 real games, validated by whole games, plus 3 more games kept for a blind test, each predicted once. A good part of the
work was finding out which numbers could not be trusted.

**Status, 27 December 2026.** A colour leak was found in the first version of the dataset (see
[The bug I found](#the-bug-i-found)). The dataset was rebuilt, the whole benchmark was run again, and a held-out game was
predicted once on 24 December. Two more held-out games were played and predicted on 27 December, with the same weights.

<!-- series:start -->
## The series

The story of this project is told in four parts, published one at a time. Each part is added here when it comes out.

| Part | Title | Read |
|---|---|---|
| 1 | My Model Scored 80%. In Real Games, It Did No Better Than Chance | [here](articles/part-1.md) · [Medium](https://medium.com/p/54bdb475a937) |
| 2 | The 83% That Came From a Tint of Colour | to come |
| 3 | 11 Vision Models, and the Small One Wins | to come |
| 4 | Three Games the Model Had Never Seen | to come |
<!-- series:end -->

## Results

Balanced accuracy = mean of the recalls of HIT, IDLE and MISS (chance = 33.3 %).

| Corrected dataset | Cross-validation, 9 games | 3 held-out games (p10 / p11 / p12) | Interface masked |
|---|---|---|---|
| RegNetY-1.6GF (main model, chosen by rule) | 78.2 % +- 3.0 (ensemble 79.6 [78.0-81.2]) | **88.5 %** [84-93] (88.4 / 90.5 / 88.1) | 71.8 % +- 0.9 |
| ResNet-50 (second) | 73.0 % +- 1.8 (ensemble 74.0 [69.0-79.3]) | 82.5 % [77-88] (82.9 / 83.7 / 80.7) | 62.6 % +- 0.7 |
| ConvNeXt-T (third) | 70.7 % +- 2.1 (ensemble 73.2 [62.8-82.6]) | not planned | not planned |
| EfficientNet-B0 (reference) | 56.5 % +- 3.7 (ensemble 57.0 [50.4-64.0]) | 66.9 % [61-73] (59.5 / 75.8 / 70.3) | not planned |

Mean +- standard deviation over 3 training seeds. The held-out column is the 3-seed ensemble trained on the 9 games, to be
compared with the ensemble in brackets; its
interval describes those three games (121 HIT, 42 MISS, 301 IDLE), not other games. The first game (p10) gave 88.4 %
[81-95] on 24 December; the two games added on 27 December give 88.6 % [82-94] together. The held-out score is above
cross-validation for two likely reasons: the final models trained on 9 games instead of 6, and the test leaves out 11 casts
whose ending nobody could see, where the training games had such cases settled by the author, mostly as misses. **Expect
between 80 % and 88 % on a new game of the same player.** RegNetY leads ResNet-50 by 5.6 points in cross-validation
[1.1-9.5] and by 6.0 points on the three held-out games [0.8-11.4] (the second comparison was not planned). MISS stays the
weak class in cross-validation (51 % recall for the best model); on the held-out games RegNetY finds 33 misses of 42.

Control: share of the frames taken one second before the cast that are called IDLE, as they should be: 95 % for RegNetY,
97 % for ResNet-50 (cross-validation, mean of 3 seeds), and 99.8 % for RegNetY once such frames are added to the training set.
Adding them changes the RegNetY score by less than the noise in cross-validation (79.1 %), and gives 86.7 % instead of 88.5 %
on the three held-out games.

Without the interface, RegNetY confuses casts with quiet moments more often (MISS recall falls from 51 to 44 %), but ranks
hits above misses as well as before (AUC per cast 0.84 in both cases): the interface mostly tells that a Q was cast, not
whether it landed.

Figures that do not depend on the bug, or that are kept for the record:

| | Balanced accuracy | Status |
|---|---|---|
| Model trained on the 2025 images, applied as is to 9 real games | 33.5 % (corrected frames) | valid as a failure: chance level |
| Swin-T, fine-tuned, 3 seeds | 83.1 % +- 2.8 | **v1_leaky**: contaminated, do not quote alone |
| RegNetY-016, fine-tuned, 3 seeds | 82.2 % +- 1.1 | **v1_leaky**: contaminated, do not quote alone |

On the 2025 images themselves, the notebook (MobileNetV2) announced 81 % plain accuracy. Tested on contiguous blocks of time,
the same recipe gives 66 %. That notebook model was never run on real games. The one that was, in the table above, is the
best model built on the same images: a frozen EfficientNet-B0 with a logistic regression, 80 % plain accuracy in the lab,
61 % on the real games (always answering IDLE: 65 %). The full log, failures included, is in [docs/RESULTS.md](docs/RESULTS.md).

## The bug I found

IDLE frames were saved by ffmpeg as JPEG. HIT and MISS frames were read from the clips as raw pixels. The two routes do
not decode colours in the same way: about 2 levels out of 255 of difference, invisible to the eye, but perfectly tied to
the class.

To see whether a model used it, I took 120 HIT and MISS instants, extracted each one through both routes, and asked an
EfficientNet-B0 trained on the contaminated frames of the other games:

| Same 120 frames (72 HIT, 48 MISS) | Called IDLE |
|---|---|
| Raw route, as in the first dataset | 15 (12.5 %) |
| ffmpeg JPEG route, as IDLE frames were | 115 (95.8 %) |
| Same colour shift, opposite direction | 0 (0 %) |

Same pictures, same model. A small change of colour is enough to turn nearly every cast into "nothing happens". Cross-validation by game
could not see it, because the defect is present in every game.

Script: [tools/check_colour_path.py](tools/check_colour_path.py). Raw output, one row per frame:
[results/colour_leak/test.json](results/colour_leak/test.json). The fix: a single function extracts every frame, a test
checks that one instant gives the same pixels whatever its class, and control frames taken one second before the cast
must come out as IDLE. The old results stay in `results/v1_leaky/`.

Looking for similar defects turned up a second one: IDLE frames fell on video key frames 38 % of the time, HIT and MISS
frames 2 % of the time. Its effect was not proven, but the new dataset removes that difference too
([details](docs/RESULTS.md#known-data-issues)).

## Method

1. **Capture.** Games are recorded with OBS, which writes a chapter marker at each press of the Q key. `cut_game.py` cuts one
   clip per cast, without re-encoding, and samples IDLE frames far from any cast.
2. **Labels.** A detector reads the "Light Binding" cast bar and the "ROOTED" text. AI agents read contact sheets for
   what it cannot decide, and the author settles the rest. Of 424 clips: 169 for the detector, 188 for the agents, 67 for the
   author. Blind check by the author on 30 settled clips: 8 of 8 agree for the detector, 20 of 22 for the agents (95 % interval
   72-97).
3. **Frames.** One frame per cast: at impact (HIT) or 0.6 s after the cast (MISS), reduced to 448x252.
4. **Models.** 11 pretrained backbones from timm, each as a frozen feature extractor and fine-tuned with one fixed
   recipe.
5. **Validation.** 3 folds of 3 whole games. Intervals resample games, not frames. The best models get 3 seeds.
6. **Final test.** One pass on game p10, with a [protocol](docs/PROTOCOL.md) written before looking at it and amended twice
   (the bug above) before any prediction on it. A third amendment, written before the videos were cut, adds games p11 and
   p12: same weights, one pass each.

| Folder | Content |
|---|---|
| `capture/` | recording to labelled clips |
| `bench/` | dataset, models, training, metrics, summary, held-out test, prediction |
| `early_study/` | 2025 images: honest evaluation, probes, first fine-tuning; steps 4 and 5 |
| `results/` | JSON results and probabilities, enough to recompute the figures |
| `tools/` | colour check, sample maker, import of the original result files |
| `sample/` | 48 masked frames with labels |
| `docs/`, `tests/` | log, protocol, tests |

The scripts are English translations of the ones that ran. The experiments themselves used the original versions.

## How to reproduce

```
pip install -r requirements.txt
python tests/run_all.py              # or pytest; the extraction test needs ffmpeg
python bench/summarize.py            # current results, from the saved probabilities
python bench/summarize.py --v1       # first version, with the colour leak
```

With your own recordings (ffmpeg on PATH or in `FFMPEG_DIR`, games in `LUX_Q_GAMES`):

```
python capture/cut_game.py game.mp4 p01_first_game
python capture/auto_labels.py ...    # then contact_sheets.py, LABELING_GUIDE.md, merge_labels.py
python bench/frames.py --out dataset
python bench/bench.py --data dataset --out results/cv
python bench/bench.py --out results/cv --next      # which jobs the selection rule asks for next
python bench/predict.py --model efficientnet_b0.ra_in1k --weights model.pt sample/images
```

Training needs a CUDA GPU (the benchmark ran on two Kaggle T4). Weights are not included.

## Data availability

The full dataset (4,766 frames from 9 games) is private: it shows other players. Public here: the labels, timestamps and model
outputs (`results/`), and 48 frames (`sample/`), 16 per class, with the chat, the top band
and the top-left corner painted gray. Frames where a player name could still be read were replaced; if you see one that
was missed, please open an issue. Game p01 is left out of the
sample because it displays player names above the champions.

## Limitations

- One player, one champion, nine games, one resolution. Nothing here shows that it works for someone else.
- MISS is the weak class (51 % recall for the best model). Many misses are near hits, hard to tell on one still image.
- For 120 of the 133 champion hits, the frame is the first one where the "ROOTED" text shows, and a model can read that
  text. It is not necessary (minion and monster hits, which never show it, are found as often), but nothing here tests
  whether it helps.
- The EfficientNets and MobileNetV3 may rank low because of the shared recipe (mixed precision, batch of 8), not of their
  design. Ranks below the top three, reference aside, rest on one seed.
- The interface (Q on cooldown, cast bar) can also give the answer away: that is what the masking test measures.
- Labels were partly made by AI agents (22 of their clips were checked blind), and the held-out labels have not been
  reviewed by the author.
- The remaining differences between IDLE and the other frames are listed in [docs/RESULTS.md](docs/RESULTS.md#known-data-issues).

## AI assistance

I designed the project, played and recorded the games, settled the ambiguous labels and checked a sample of the others.
AI agents (Claude, by Anthropic) wrote much of the code, made part of the labels, including those of the three test games,
searched the literature, and helped me draft and review the articles of the series. Their work was only partly checked by
hand. The colour leak was found by an agent while preparing this repository.

## Licence and disclaimer

Code: MIT, see [LICENSE](LICENSE). The licence does **not** cover the game images in `sample/` nor the two small
templates in `capture/text_templates/`, which belong to Riot Games.

lux-q-vision was created under Riot Games' "Legal Jibber Jabber" policy using assets owned by Riot Games. It isn't endorsed by Riot Games and doesn't reflect the views or opinions of Riot Games or anyone officially
involved in producing or managing Riot Games properties. Riot Games, and all associated properties are trademarks or
registered trademarks of Riot Games, Inc.
