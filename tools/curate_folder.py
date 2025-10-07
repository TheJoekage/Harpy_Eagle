#!/usr/bin/env python
from __future__ import annotations
import argparse, json, glob
from pathlib import Path
from engine.config_loader import load_and_validate
from engine.detector import Detector
from engine.active_learning import ActiveCurator, CuratorConfig

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.json")
    p.add_argument("--schema", default="config.schema.json")
    p.add_argument("--videos", default="data/ingest/*.mp4")
    p.add_argument("--dataset", default="datasets/harpy3")
    args = p.parse_args()

    appcfg = load_and_validate(args.config, args.schema)
    prof = appcfg.profile_cfg
    detector = Detector(model_path=prof["model"],
                        device=prof.get("device","cuda:0"),
                        imgsz=prof.get("imgsz",640),
                        half=prof.get("half",True),
                        conf_thresh=prof.get("conf",0.25))
    al_cfg = appcfg.raw.get("active_learning", {})
    curator = ActiveCurator(
        detector=detector,
        ds_root=args.dataset,
        cfg=CuratorConfig(
            sample_fps=al_cfg.get("sample_fps",1),
            frame_stride=al_cfg.get("frame_stride",1),
            max_frames_per_video=al_cfg.get("max_frames_per_video",800),
            auto_label=al_cfg.get("auto_label",{"police":0.9,"military":0.9,"rental_truck":0.9}),
            auto_negative_conf=al_cfg.get("auto_negative_conf",0.10),
        ),
    )

    stats = []
    for v in glob.glob(args.videos):
        s = curator.curate_video(v)
        s["video"] = v
        print(v, "->", s)
        stats.append(s)
    Path("runs/curation_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
