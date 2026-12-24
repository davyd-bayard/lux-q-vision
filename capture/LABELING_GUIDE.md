# Visual labelling guide (clips marked `to_review`)

Goal: decide whether Lux's Q (League of Legends, "Light Binding") hits or misses. Each clip contains one Q cast by
the player. The easy cases ("ROOTED" text above an enemy champion) have already been settled automatically. These
are the remaining ones.

## The contact sheet

`<game>/sheets_tight/qNNN.jpg`: 8 frames in a grid of 2 columns x 4 rows, read left to right, then top to bottom.
Each frame carries its time offset in yellow (+0.00s, +0.20s ... +1.40s).
**+0.00s = the moment the "Light Binding" bar appears at the bottom centre**, that is, when the Q leaves.
(On a few sheets the bar was not detected properly: there, +0.00s = the key press, and the cast may come a little
later, or not at all.)

## What the Q looks like

- Lux is the champion with the **yellow health bar** and the "Lux" tag.
- The Q is a **bright projectile in a straight line** (a ball or trail of light) that leaves Lux, travels for about
  1 second and covers about half a screen. Its colour depends on the skin (purple, pink, gold, white...).
- **Hit**: the projectile **stops on a unit**; a burst of light and **rings of light** surround the unit (it is
  rooted), and damage numbers appear on it. It can hit up to two units.
- **Miss**: the projectile **goes on to the end of its range and fades out** without stopping on anyone.

## Other spells, not to be confused with it

- **Lux E**: a large bright sphere or zone placed on the ground, which bursts after a while.
- **Lux R**: a huge laser across the whole screen.
- **Lux W**: a wand that goes out and comes back (boomerang) and gives shields.
- Other champions' spells (shields, hooks, "STUNNED" effects) do not count.
- Health bars: **red = enemy**, **blue = ally**, yellow = Lux.

## Possible verdicts

| verdict | when |
|---|---|
| `hit_champion` | the Q stops on an **enemy champion** (red bar) |
| `hit_minion_monster` | the Q stops on a **minion** (small units in waves) or a **jungle monster** |
| `miss` | the Q leaves and stops on nothing |
| `no_cast` | no projectile leaves Lux ("This ability is not ready yet!" message, Lux dead and grey screen, etc.) |
| `ambiguous` | impossible to decide honestly (too many effects, invisible projectile, off screen) |

**Golden rule: do not guess.** If you really hesitate, answer `ambiguous`. The author settles those cases.
`confidence`: `high` (obvious), `medium` (likely, slight doubt), `low` (avoid it: prefer `ambiguous`).

`impact_s`: for a hit, the offset of the **first frame where the impact is visible** (e.g. 0.6); otherwise `null`.

## Output

One `<game>/labels_agent.json` file (UTF-8), a list with one object per sheet:

```json
[{"clip": "q004.mp4", "verdict": "miss", "confidence": "medium", "impact_s": null,
  "note": "the projectile passes next to Thresh and goes on"}]
```

`clip` = name of the sheet with `.mp4` instead of `.jpg`. The `note` is short (one sentence).
