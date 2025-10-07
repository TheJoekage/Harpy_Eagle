from __future__ import annotations
from typing import Iterable, Optional
from pathlib import Path
import numpy as np
import ffmpeg
import time

def _guess_size(frame: np.ndarray):
    h, w = frame.shape[:2]
    return w, h

def write_clip(pre_frames: Iterable[np.ndarray],
               post_frames: Iterable[np.ndarray],
               out_dir: str,
               fps: int = 20,
               prefix: str = "event") -> str:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d-%H%M%S")
    tmp_mp4 = Path(out_dir) / f"{prefix}-{ts}.tmp.mp4"
    final_mp4 = Path(out_dir) / f"{prefix}-{ts}.mp4"

    # flatten frames
    frames = list(pre_frames) + list(post_frames)
    if not frames:
        # nothing to write
        return str(final_mp4)

    w, h = _guess_size(frames[0])

    # Use ffmpeg pipe
    process = (
        ffmpeg
        .input('pipe:', format='rawvideo', pix_fmt='bgr24', s=f"{w}x{h}", r=fps)
        .output(str(tmp_mp4), vcodec='libx264', pix_fmt='yuv420p', r=fps, movflags='faststart')
        .overwrite_output()
        .run_async(pipe_stdin=True, quiet=True)
    )

    for f in frames:
        process.stdin.write(f.astype(np.uint8).tobytes())
    process.stdin.close()
    process.wait()

    Path(tmp_mp4).rename(final_mp4)
    return str(final_mp4)
