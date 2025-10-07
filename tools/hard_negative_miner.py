#!/usr/bin/env python
from pathlib import Path
import shutil

def main(events_dir: str, out_dir: str):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for mp4 in Path(events_dir).glob("*.mp4"):
        # simple copy; you’ll label them as negative later
        dst = Path(out_dir) / mp4.name
        shutil.copy2(mp4, dst)
        print("Copied hard-neg:", dst)

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--events", default="runs/events")
    p.add_argument("--out", default="datasets/harpy3/hard_negatives")
    args = p.parse_args()
    main(args.events, args.out)
