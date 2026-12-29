"""Automatic pre-labelling of the clips, from two cues displayed by the game itself.

1. "Light Binding": the cast bar of the Q, always at the same place, appears when the spell LEAVES
   (the OBS marker is set when the key is pressed, often earlier when the player holds the key to aim).
   -> exact cast time, and key presses without a cast (Q on cooldown).
2. "ROOTED": text shown above an immobilised unit. We keep only the one placed on a RED health bar (enemy) - an
   ally (blue) or Lux herself (yellow) can be immobilised by the opponents - and only if it appears at a NEW place
   within about a second and a half of the cast.

This script never decides "miss": a clip without ROOTED can be a Q that hit a minion or a monster, or a miss.
Those clips are checked by eye.

Two steps:
  python auto_labels.py series   <game_folder> [...]   (slow: decodes the clips, caches series/qNNN.npz)
  python auto_labels.py classify <game_folder> [...]   (fast: reads the cache -> labels_auto.json)
"""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from settings import FFMPEG

HERE = Path(__file__).resolve().parent
TPL_BAR = cv2.imread(str(HERE / "text_templates" / "light_binding.png"), cv2.IMREAD_GRAYSCALE)
TPL_ROOT = cv2.imread(str(HERE / "text_templates" / "rooted.png"), cv2.IMREAD_GRAYSCALE)
FPS = 30                                # decoding rate; the recordings are 60 fps, one frame out of two is enough here
W, H = 1920, 1080                       # the only resolution recorded so far: every area below is in these pixels
BAR_AREA = (740, 840, 840, 1080)        # y0, y1, x0, x1: search window of the cast bar
ROOT_AREA_Y = 900                       # below this line: HUD, ignored
RAW_ROOT_THRESHOLD = 0.65               # detection threshold kept in the cache
BAR_THRESHOLD, BAR_DOUBT_THRESHOLD = 0.55, 0.45
ROOT_THRESHOLD = 0.70
HIT_WINDOW = (0.05, 1.6)                # ROOTED expected between cast + 0.05 s and cast + 1.6 s
SIDES = ["enemy", "ally", "lux", "?"]


def frames(clip):
    """(time, BGR frame) for each decoded frame of the clip, read from an ffmpeg pipe."""
    p = subprocess.Popen([FFMPEG, "-v", "error", "-i", str(clip), "-vf", f"fps={FPS}",
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    i, n = 0, W * H * 3
    while True:
        buf = p.stdout.read(n)
        if len(buf) < n:                # short read: end of the clip
            break
        yield i / FPS, np.frombuffer(buf, np.uint8).reshape(H, W, 3)
        i += 1
    p.wait()


def badge(bgr, x, y):
    """Median colour of the level badge, left of the health bar under the ROOTED text.
    Measured: enemy = dark red (about 10, 10, 50), ally = blue (about 47, 33, 13), Lux = gold (about 15, 46, 54).
    The health bar itself is not enough: an almost dead enemy has no red left, only its blue mana."""
    z = bgr[y + 20:y + 38, max(0, x - 40):max(1, x - 22)].reshape(-1, 3)
    return np.median(z, axis=0) if len(z) else np.array([0.0, 0.0, 0.0])


def side(bb, bg, br):
    """Index in SIDES, from the median colour of the level badge (blue, green, red: OpenCV order)."""
    if br > 30 and br > 1.6 * bg and br > 1.6 * bb:
        return 0                                        # enemy
    if bb > br + 10:
        return 1                                        # ally
    if br > 30 and bg > 0.7 * br and bb < 0.5 * br:
        return 2                                        # Lux
    return 3


def root_positions(gray, bgr):
    s = cv2.matchTemplate(gray[:ROOT_AREA_Y], TPL_ROOT, cv2.TM_CCOEFF_NORMED)
    ys, xs = np.where(s >= RAW_ROOT_THRESHOLD)
    pts = []
    # best scores first; a match within 40 px across and 20 px down of one already kept is the same text
    for y, x in sorted(zip(ys, xs), key=lambda p: -s[p[0], p[1]]):
        if all(abs(x - p[0]) > 40 or abs(y - p[1]) > 20 for p in pts):
            pts.append((int(x), int(y), float(s[y, x]), *badge(bgr, int(x), int(y))))
    return pts


def series(clip, cache):
    y0, y1, x0, x1 = BAR_AREA
    t, bar, roots = [], [], []
    for ti, bgr in frames(clip):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        t.append(ti)
        bar.append(float(cv2.matchTemplate(gray[y0:y1, x0:x1], TPL_BAR, cv2.TM_CCOEFF_NORMED).max()))
        roots += [(ti, *p) for p in root_positions(gray, bgr)]
    np.savez_compressed(cache, t=np.array(t), bar=np.array(bar),
                        roots=np.array(roots, dtype=float).reshape(-1, 7))   # t, x, y, score, badge B, G, R


def classify(cache, presses):
    z = np.load(cache)
    t, bar, roots = z["t"], z["bar"], z["roots"]
    t_min = presses[0] - 0.1            # 0.1 s of slack on the marker time
    after = t >= t_min
    i = np.flatnonzero(after & (bar >= BAR_THRESHOLD))
    cast = float(t[i[0]]) if len(i) else None
    res = {"cast_clip": None if cast is None else round(cast, 3),
           "bar_max": round(float(bar[after].max()), 3),
           "rooted_clip": None, "rooted_pos": None, "rooted_score": None, "rooted_others": []}
    if cast is None:
        res["auto"] = "no_cast" if res["bar_max"] < BAR_DOUBT_THRESHOLD else "to_review"
        return res

    r = roots[roots[:, 3] >= ROOT_THRESHOLD] if len(roots) else roots
    before = r[(r[:, 0] >= cast - 0.5) & (r[:, 0] <= cast)] if len(r) else r
    window = r[(r[:, 0] >= cast + HIT_WINDOW[0]) & (r[:, 0] <= cast + HIT_WINDOW[1])] if len(r) else r
    # a ROOTED text that was already there in the half second before the cast (60 px around) is not due to this Q
    new = [p for p in window if all(abs(p[1] - a[1]) > 60 or abs(p[2] - a[2]) > 60 for a in before)]
    enemies = [p for p in new if side(*p[4:7]) == 0]
    res["rooted_others"] = sorted({SIDES[side(*p[4:7])] for p in new if side(*p[4:7]) != 0})
    if enemies:
        p = min(enemies, key=lambda p: p[0])            # the earliest one dates the impact
        res.update(rooted_clip=round(float(p[0]), 3), rooted_pos=[int(p[1]), int(p[2])],
                   rooted_score=round(float(p[3]), 3))
    res["auto"] = "hit_champion" if res["rooted_clip"] is not None else "to_review"
    return res


def main(mode, folders):
    for d in map(Path, folders):
        m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        (d / "series").mkdir(exist_ok=True)
        out = []
        for c in m["clips"]:
            cache = d / "series" / c["clip"].replace(".mp4", ".npz")
            if mode == "series" and not cache.exists():
                series(d / "clips" / c["clip"], cache)
            if mode == "classify":
                out.append({"clip": c["clip"], "presses_clip": c["presses_clip"], **classify(cache, c["presses_clip"])})
        if mode == "classify":
            (d / "labels_auto.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
            count = {k: sum(s["auto"] == k for s in out) for k in ("hit_champion", "to_review", "no_cast")}
            print(d.name, count, flush=True)
        else:
            print(d.name, "series OK", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
