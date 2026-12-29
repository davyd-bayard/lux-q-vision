"""Finds which moments of an OBS recording are actually "in game".

Idea: during play, the minimap always fills the same corner, at the bottom right. We decode the keyframes only
(one every 2 s, very fast), crop that corner, and compare it with the median of the video (which is the minimap,
since most of the video is play). Desktop, champion select, loading screen and end screen do not look like it.

Standalone usage:  python in_game.py <video.mp4> [...]
"""
import subprocess
import sys
from pathlib import Path

import numpy as np

from cut_game import FFMPEG, keyframes

# Bottom-right corner of a 1920x1080 recording (320x320 from x = 1590, y = 750), shrunk to 48x48 in gray.
CORNER = "crop=320:320:1590:750,scale=48:48,format=gray"
THRESHOLD = 0.5         # correlation with the median corner above which a keyframe counts as "in game"


def minimap_score(video):
    keys = keyframes(video)
    raw = subprocess.run([FFMPEG, "-v", "error", "-skip_frame", "nokey", "-i", video, "-vf", CORNER,
                          "-fps_mode", "passthrough", "-f", "rawvideo", "-"],
                         capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.uint8).reshape(-1, 48 * 48).astype(np.float32)
    n = min(len(x), len(keys))                  # keep the common length of the two lists
    x, t = x[:n], np.array(keys[:n])
    ref = np.median(x, axis=0)
    # Pearson correlation between each corner and the median one
    xc = x - x.mean(1, keepdims=True)
    rc = ref - ref.mean()
    s = (xc @ rc) / (np.linalg.norm(xc, axis=1) * np.linalg.norm(rc) + 1e-6)
    return t, s


def bounds(t, s, threshold=THRESHOLD):
    """Longest continuous in-game span (tolerates gaps of 3 keyframes: menus, death, scoreboard)."""
    on = s >= threshold
    idx = np.flatnonzero(on)
    if len(idx) == 0:
        return None
    spans, start = [], idx[0]
    for a, b in zip(idx[:-1], idx[1:]):
        if b - a > 4:                   # more than 3 keyframes out of game in a row: the span stops here
            spans.append((start, a))
            start = b
    spans.append((start, idx[-1]))
    d, f = max(spans, key=lambda p: t[p[1]] - t[p[0]])      # first and last keyframe of the longest span (in seconds)
    return float(t[d]), float(t[f])


if __name__ == "__main__":
    for v in sys.argv[1:]:
        t, s = minimap_score(v)
        b = bounds(t, s)
        hist = np.histogram(s, bins=[-1, 0, .2, .4, .5, .6, .8, 1.01])[0]
        print(f"{Path(v).name}  {len(t)} keyframes  hist {hist.tolist()}  "
              f"in game {b}  out of game in between {int(((s < THRESHOLD) & (t > b[0]) & (t < b[1])).sum()) if b else '-'}")
