import numpy as np
from engine.clip_writer import write_clip
from pathlib import Path

def test_write_clip(tmp_path: Path):
    frames = [np.zeros((240,320,3), dtype=np.uint8) for _ in range(10)]
    out = write_clip(frames, frames, out_dir=str(tmp_path), fps=10, prefix="t")
    assert Path(out).exists()
