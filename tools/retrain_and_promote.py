#!/usr/bin/env python
from __future__ import annotations
import argparse, json, os, subprocess, sys
from pathlib import Path

ULTRA = "ultralytics"  # ultralytics CLI

def run(cmd: list[str]):
    print(">>", " ".join(cmd))
    r = subprocess.run(cmd, check=False, text=True, capture_output=True)
    if r.returncode != 0:
        print(r.stdout)
        print(r.stderr)
        raise SystemExit(r.returncode)
    return r.stdout

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="datasets/harpy3/data.yaml")
    p.add_argument("--base", default="yolov8s.pt")  # start with s on your 5080
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="0")
    p.add_argument("--current_model", default="models/harpy3.pt")
    p.add_argument("--outdir", default="runs/train")
    args = p.parse_args()

    Path(args.outdir).mkdir(parents=True, exist_ok=True)

    # Count new samples since last train (very naive: just count files)
    train_imgs = list(Path("datasets/harpy3/images/train").glob("*.jpg"))
    if len(train_imgs) < 1:
        print("No training images found; aborting.")
        sys.exit(0)

    # Train a new candidate model
    name = "harpy_autotrain"
    run([ULTRA, "train",
         f"model={args.base}",
         f"data={args.data}",
         f"epochs={args.epochs}",
         f"imgsz={args.imgsz}",
         f"device={args.device}",
         f"project={args.outdir}",
         f"name={name}",
         "optimizer=auto"])

    # Evaluate candidate (ultralytics saves results.json)
    results_json = Path(args.outdir) / name / "results.json"
    if not results_json.exists():
        print("No results.json from train; cannot evaluate.")
        sys.exit(1)
    cand = json.loads(results_json.read_text(encoding="utf-8"))

    # Evaluate current model for comparison
    run([ULTRA, "val",
         f"model={args.current_model}",
         f"data={args.data}",
         f"imgsz={args.imgsz}",
         f"device={args.device}",
         f"project=runs/val",
         f"name=current_eval"])
    cur_json = Path("runs/val/current_eval/results.json")
    if not cur_json.exists():
        print("No results.json for current model; promoting candidate by default.")
        better = True
    else:
        cur = json.loads(cur_json.read_text(encoding="utf-8"))
        cand_map = float(cand.get("metrics/mAP50-95(B)", 0.0))
        cur_map = float(cur.get("metrics/mAP50-95(B)", 0.0))
        better = cand_map > cur_map + 1e-6
        print(f"Current mAP: {cur_map:.4f}  Candidate mAP: {cand_map:.4f}")

    if better:
        best_pt = Path(args.outdir) / name / "weights" / "best.pt"
        dest = Path(args.current_model)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(best_pt.read_bytes())
        print("✅ Promoted new model to:", dest)
    else:
        print("⚠️ Candidate did not improve mAP; not promoting.")

if __name__ == "__main__":
    main()
