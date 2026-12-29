"""Cuts a game recorded with OBS (hybrid MP4, one chapter marker per press of the Q key) into:
  - clips/qNNN.mp4 : one clip per cast (or group of close key presses), stream copy, no re-encoding;
  - idle/iNNN.jpg  : IDLE frames sampled far from any press of the Q key;
  - manifest.json  : timestamps of everything, used for labelling.

Usage:
  python cut_game.py <video.mp4> <game_name> --game-start 3 --game-end 1765
(--game-start / --game-end: bounds, in seconds of video, between which the game is running. By default they are
detected from the minimap, see in_game.py.)
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from extract import extract_jpeg
from settings import FFMPEG, FFPROBE, GAMES

BEFORE, AFTER = 1.0, 3.0       # window around a group of presses (s)
GROUP = 2.0                    # presses less than 2 s apart belong to the same group
IDLE_MARGIN_BEFORE, IDLE_MARGIN_AFTER = 2.0, 5.0
IDLE_STEP = 12.0               # one IDLE frame every 12 s of available game time
# This grid often falls on a key frame of the video; bench/frames.py sets those frames apart (role idle_keyframe).
# Titles OBS gives to manual chapter markers: English and French versions of the software.
MARKER_TITLES = ("Unnamed", "Sans nom")


def probe(video):
    out = subprocess.run([FFPROBE, "-v", "error", "-show_chapters", "-show_format", "-of", "json", video],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def keyframes(video):
    out = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-skip_frame", "nokey",
                          "-show_entries", "frame=pts_time", "-of", "csv=p=0", video],
                         capture_output=True, text=True, check=True).stdout
    return [float(x) for x in out.split()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("name")
    ap.add_argument("--game-start", type=float, help="default: detected from the minimap")
    ap.add_argument("--game-end", type=float, help="default: detected from the minimap")
    a = ap.parse_args()

    from in_game import THRESHOLD, minimap_score      # imported here: in_game imports this module
    t_key, score = minimap_score(a.video)
    in_game = score >= THRESHOLD
    if a.game_start is None:
        a.game_start = float(t_key[in_game][0])
    if a.game_end is None:
        a.game_end = float(t_key[in_game][-1]) + 2.0      # a keyframe stands for the 2 s that follow it

    def playing_at(t):
        """True if both keyframes around t are in game."""
        i = np.searchsorted(t_key, t, side="right") - 1
        return bool(in_game[max(i, 0)] and in_game[min(i + 1, len(t_key) - 1)])

    info = probe(a.video)
    duration = float(info["format"]["duration"])
    chapters = info["chapters"]
    # OBS adds a "start" chapter and a final one: keep only the markers set by the Q key.
    presses = [float(c["start_time"]) for c in chapters
               if c.get("tags", {}).get("title", "").startswith(MARKER_TITLES)]
    presses = [t for t in presses if a.game_start <= t <= a.game_end]

    # presses less than GROUP seconds apart end up in the same clip
    groups = []
    for t in presses:
        if groups and t - groups[-1][-1] < GROUP:
            groups[-1].append(t)
        else:
            groups.append([t])

    keys = keyframes(a.video)
    folder = GAMES / a.name
    (folder / "clips").mkdir(parents=True, exist_ok=True)
    (folder / "idle").mkdir(parents=True, exist_ok=True)

    clips = []
    for i, g in enumerate(groups, 1):
        wanted = max(0.0, g[0] - BEFORE)
        start = max([k for k in keys if k <= wanted + 1e-6], default=0.0)   # stream copy starts on a keyframe
        end = min(duration, g[-1] + AFTER)
        name = f"q{i:03d}.mp4"
        subprocess.run([FFMPEG, "-v", "error", "-y", "-ss", f"{start:.3f}", "-i", a.video,
                        "-t", f"{end - start:.3f}", "-map", "0:v:0", "-c", "copy", "-an",
                        str(folder / "clips" / name)], check=True)
        clips.append({"clip": name, "start_video": round(start, 3), "end_video": round(end, 3),
                      "presses_video": [round(t, 3) for t in g],
                      "presses_clip": [round(t - start, 3) for t in g],
                      "in_game": all(playing_at(t) for t in g)})

    # IDLE: moments of play far from any press of the Q key
    forbidden = [(t - IDLE_MARGIN_BEFORE, t + IDLE_MARGIN_AFTER) for t in presses]
    idle, t, n = [], a.game_start, 0
    while t <= a.game_end:
        if playing_at(t) and not any(lo <= t <= hi for lo, hi in forbidden):
            n += 1
            name = f"i{n:03d}.jpg"
            (folder / "idle" / name).write_bytes(extract_jpeg(a.video, t))
            idle.append({"image": name, "t_video": round(t, 3)})
            t += IDLE_STEP
        else:
            t += 0.5                # out of game or too close to a press: try again half a second later

    manifest = {"source_video": Path(a.video).name, "duration": duration,
                "game_start": a.game_start, "game_end": a.game_end,
                "n_presses": len(presses), "n_clips": len(clips), "n_idle": len(idle),
                "n_clips_out_of_game": sum(not c["in_game"] for c in clips),
                "share_in_game": round(float(in_game.mean()), 3),
                "settings": {"before": BEFORE, "after": AFTER, "group": GROUP, "idle_step": IDLE_STEP,
                             "idle_margins": [IDLE_MARGIN_BEFORE, IDLE_MARGIN_AFTER]},
                "clips": clips, "idle": idle}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    size = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()) / 1e6
    print(f"{len(presses)} presses -> {len(clips)} clips, {len(idle)} IDLE frames, {size:.0f} MB in {folder}")


if __name__ == "__main__":
    main()
