"""Guards against the colour leak: one instant must give the same pixels whatever the class of the frame.
A small synthetic BT.709 video stands in for a recording. Needs ffmpeg (PATH or FFMPEG_DIR)."""
import json
import subprocess
from pathlib import Path

import numpy as np
from extract import extract_jpeg, nearest_p_frame, on_key_frame
from frames import game_frames
from settings import FFMPEG

REPO = Path(__file__).resolve().parent.parent


def fake_game(tmp):
    """One 6 s video; a clip cut by stream copy at the 2 s key frame, as in cut_game.py; the same instant (1.7 s in the
    clip, 3.7 s in the video) used as an IDLE, a HIT (dated 10 ms off), a MISS and a before_cast frame."""
    game = tmp / "p01_test"
    (game / "clips").mkdir(parents=True)
    (game / "idle").mkdir()
    video = tmp / "video.mp4"
    subprocess.run([FFMPEG, "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=60:duration=6",
                    "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-colorspace", "bt709",
                    "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
                    "-c:v", "libx264", "-preset", "ultrafast", "-g", "120", str(video)], check=True)
    labels = []
    for name, verdict, cast, impact in (("q001.mp4", "hit_champion", 1.5, 1.71), ("q002.mp4", "miss", 1.1, None),
                                        ("q003.mp4", "miss", 2.7, None)):
        subprocess.run([FFMPEG, "-v", "error", "-ss", "2.000", "-i", str(video), "-map", "0:v:0", "-c", "copy", "-an",
                        str(game / "clips" / name)], check=True)
        labels.append({"clip": name, "verdict": verdict, "cast_clip": cast, "impact_clip": impact})
    (game / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
    (game / "manifest.json").write_text(json.dumps({"idle": [{"image": "i001.jpg", "t_video": 3.7}]}), encoding="utf-8")
    (game / "idle" / "i001.jpg").write_bytes(extract_jpeg(video, 3.7))       # what cut_game.py does
    return game


def test_same_instant_same_pixels_for_every_class(tmp_path):
    X, meta, _ = game_frames(fake_game(tmp_path), "p01")
    same = {}
    for im, m in zip(X, meta):
        if m["role"] == "idle" or abs(m["t_image"] - 1.7) < 1e-6:
            same.setdefault(m["role"], im)
    assert {"idle", "impact", "miss", "before_cast", "series_0.2", "series_0.6"} <= set(same), sorted(same)
    for role, im in same.items():
        assert np.array_equal(im, same["idle"]), role


def test_frame_types():
    for i in range(6000):
        t = i / 1000
        p = nearest_p_frame(t)
        f = round(p * 60)                  # frame number, pattern I BBP BBP ..., key frame every 120
        assert abs(p * 60 - f) < 1e-9 and f % 3 == 0 and f % 120 and not on_key_frame(p), t
        assert abs(p - t) <= 0.05 + 1e-9, t
    assert on_key_frame(30.0) and not on_key_frame(30.5) and not on_key_frame(31.0)


def test_only_one_extraction_route():
    for f in ("bench/frames.py", "bench/holdout.py", "capture/cut_game.py"):
        assert "rawvideo" not in (REPO / f).read_text(encoding="utf-8"), f
    assert "write_bytes(extract_jpeg(" in (REPO / "capture/cut_game.py").read_text(encoding="utf-8")
