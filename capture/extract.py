"""The only way a frame leaves a video in this project.

IDLE frames come from the full recording and HIT / MISS / series / before frames from the clips, but they all go
through extract_jpeg(): same seek, same ffmpeg JPEG encoder, same settings. Before 24 December 2026 HIT and MISS
frames were read as raw RGB instead: colours then differed slightly between classes, and models learned that
difference (docs/RESULTS.md, "The colour leak"). tests/test_extraction.py guards against it.

Frame type. The recordings are H.264 at 60 fps with a fixed pattern: I BBP BBP ..., one key frame (I) every 2 s. IDLE
instants are multiples of 0.5 s, so they are all I or P frames, while two thirds of the other instants were B frames.
The three kinds are compressed differently. So IDLE frames on a key frame are set apart, and every other instant is
moved to the nearest P frame (0.05 s at most).
"""
import subprocess
from pathlib import Path

from settings import FFMPEG


def nearest_p_frame(t):
    """Instant of the nearest P frame. Holds for the fixed pattern above only: P frames every 0.05 s, except key frames."""
    k = max(1, round(t * 20))                           # slot on the 0.05 s grid; slot 0 is the first key frame
    k += (k % 40 == 0) * (1 if t * 20 >= k else -1)     # every 40th slot (2 s) is a key frame: step to the side of t
    return k / 20


def on_key_frame(t):
    # within 8 ms of a multiple of 2 s, that is half a frame at 60 fps
    return abs(t / 2 - round(t / 2)) < 0.004


def extract_jpeg(video, t):
    """Full-resolution frame at time t (s), as JPEG bytes. Empty past the end of the video (ffmpeg then fails)."""
    if not Path(video).exists():
        raise FileNotFoundError(video)
    # -ss before -i: ffmpeg jumps to the key frame before t and decodes from there up to t.
    # -q:v 2 is on ffmpeg's own JPEG scale (2 = high quality). The image comes back through a pipe, no file is written.
    return subprocess.run([FFMPEG, "-v", "error", "-threads", "1", "-ss", f"{max(t, 0):.3f}", "-i", str(video),
                           "-frames:v", "1", "-q:v", "2", "-f", "image2pipe", "-c:v", "mjpeg", "-"],
                          capture_output=True).stdout
