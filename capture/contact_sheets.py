"""Makes one contact sheet per clip, for labelling (by an AI agent or by a person).

Sheet = 8 frames in a grid of 2 columns x 4 rows, each one stamped with its time offset.

Usage:
  python contact_sheets.py <game_folder>                     from the key press to +2.2 s -> sheets/qNNN.jpg
  python contact_sheets.py <game_folder> tight [verdict...]  from the detected cast to +1.4 s, every 0.2 s
                                                             -> sheets_tight/qNNN.jpg (default: to_review clips)
For a group of close key presses, the wide window starts at the first press and ends at the last one + 2.2 s.
The font is read from the environment variable SHEET_FONT (default: Arial on Windows).
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from settings import FFMPEG

# drawtext is picky about paths: forward slashes, and the colon of the drive letter escaped
FONT = os.environ.get("SHEET_FONT", "C:/Windows/Fonts/arial.ttf").replace("\\", "/").replace(":", "\\:")
N = 8


def sheet(clip, t0, t1, output, width=960):
    times = np.linspace(t0, t1, N)
    filters, inputs = [], []
    # the clip is opened N times, each with its own seek; trim keeps the first frame decoded after it
    for i, t in enumerate(times):
        inputs += ["-ss", f"{t:.3f}", "-i", str(clip)]
        filters.append(f"[{i}:v]trim=end_frame=1,scale={width}:-1,"
                       f"drawtext=fontfile='{FONT}':text='+{t - t0:.2f}s':x=8:y=8:fontsize={width // 32}:"
                       f"fontcolor=yellow:box=1:boxcolor=black@0.7[v{i}]")
    stack = "".join(f"[v{i}]" for i in range(N))
    # xstack wants the top-left corner of each tile as x_y: 2 columns, 16:9 tiles
    layout = "|".join(f"{(i % 2) * width}_{(i // 2) * (width * 9 // 16)}" for i in range(N))
    graph = ";".join(filters) + f";{stack}xstack=inputs={N}:layout={layout}[out]"
    subprocess.run([FFMPEG, "-v", "error", "-y", *inputs, "-filter_complex", graph, "-map", "[out]",
                    "-frames:v", "1", "-q:v", "3", str(output)], check=True)
    return [round(float(t - t0), 3) for t in times]


def wide(folder):
    folder = Path(folder)
    m = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    (folder / "sheets").mkdir(exist_ok=True)
    for c in m["clips"]:
        a = c["presses_clip"]
        # stop 0.05 s before the end of the clip, where there is still a frame to read
        t0, t1 = a[0], min(a[-1] + 2.2, c["end_video"] - c["start_video"] - 0.05)
        sheet(folder / "clips" / c["clip"], t0, t1, folder / "sheets" / c["clip"].replace(".mp4", ".jpg"))
    print(f"{len(m['clips'])} sheets in {folder / 'sheets'}")


def tight(folder, keep=("to_review",)):
    """Sheets aligned on the detected CAST ("Light Binding" bar): from +0 to +1.4 s, every 0.2 s."""
    folder = Path(folder)
    m = {c["clip"]: c for c in json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["clips"]}
    labels = json.loads((folder / "labels_auto.json").read_text(encoding="utf-8"))
    (folder / "sheets_tight").mkdir(exist_ok=True)
    n = 0
    for l in labels:
        if l["auto"] not in keep:
            continue
        c = m[l["clip"]]
        duration = c["end_video"] - c["start_video"]
        t0 = l["cast_clip"] if l["cast_clip"] is not None else l["presses_clip"][0]
        sheet(folder / "clips" / l["clip"], t0, min(t0 + 1.4, duration - 0.05),
              folder / "sheets_tight" / l["clip"].replace(".mp4", ".jpg"), width=768)
        n += 1
    print(f"{n} tight sheets in {folder / 'sheets_tight'}")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "tight":
        tight(sys.argv[1], tuple(sys.argv[3:]) or ("to_review",))
    else:
        wide(sys.argv[1])
