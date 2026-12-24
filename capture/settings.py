"""Shared paths and external tools.

FFMPEG_DIR   folder that holds ffmpeg and ffprobe (default: whatever is on PATH)
LUX_Q_GAMES  folder with one sub-folder per recorded game (default: <repo>/games)
"""
import os
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
GAMES = Path(os.environ.get("LUX_Q_GAMES", REPO / "games"))


def _tool(name):
    folder = os.environ.get("FFMPEG_DIR")
    return shutil.which(name, path=folder) or name if folder else shutil.which(name) or name


FFMPEG, FFPROBE = _tool("ffmpeg"), _tool("ffprobe")
