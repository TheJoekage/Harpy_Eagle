import argparse, time, cv2, json
from pathlib import Path
from engine.detector import Detector
from engine.decision import DecisionGate
from engine.alerter import Alerter
from engine.tracker import IoUTracker
from engine.ringbuffer import FrameRing
from engine.clip_writer import write_clip
from engine.config_loader import load_and_validate
from engine.selfcheck import run_selfcheck
from engine.sources.webcam import open_camera_by_index, read_frame

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.example.json")
    p.add_argument("--schema", default="config.schema.json")
    p.add_argument("--model", default=None)
    p.add_argument("--dry", action="store_true")
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--pre", type=float, default=3.0, help="seconds of pre-event buffer")
    p.add_argument("--post", type=float, default=4.0, help="seconds of post-event capture")
    p.add_argument("--outdir", default="runs/events")
    args = p.parse_args()

    appcfg = load_and_validate(args.config, args.schema)
    prof = appcfg.profile_cfg
    model_path = args.model or prof["model"]
    ok, msg = run_selfcheck(model_path, appcfg.notifiers, 0)
    print("[SELF-CHECK]", msg)
    if not ok:
        print("Starting in SAFE MODE: alerts disabled.")
        args.dry = True  # force dry

    detector = Detector(model_path=model_path,
                        device=prof.get("device","cuda:0"),
                        imgsz=prof.get("imgsz",640),
                        half=prof.get("half", True),
                        conf_thresh=prof.get("conf",0.25))
    gate = DecisionGate(appcfg.alert_rules)
    alerter = Alerter(appcfg.raw, dry_run=args.dry)
    tracker = IoUTracker(iou_thresh=0.4, max_miss=10)
    ring = FrameRing(maxlen_seconds=args.pre, fps=args.fps)

    cap = open_camera_by_index(0, width=1280, height=720)
    last_event_ts = 0.0
    collecting_post = 0  # frames remaining to collect

    try:
        while True:
            frame = read_frame(cap)
            if frame is None:
                time.sleep(0.01)
                continue

            ring.push(frame)

            dets = detector.run(frame)
            tracks = tracker.update(dets)
            # draw
            for t in tracks:
                x1,y1,x2,y2 = t.bbox
                cv2.rectangle(frame, (x1,y1),(x2,y2),(0,255,0),2)
                cv2.putText(frame, f"ID{t.tid}:{t.cls} {t.conf:.2f}", (x1,y1-6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255),2)

            events = gate.update(dets)
            if events:
                # fire alert + start post buffer capture window
                for e in events:
                    clip_path = None
                    # capture post frames for args.post seconds
                    collecting_post = int(args.post * args.fps)
                    # fire immediately (clip will be None; we’ll replace once saved)
                    alerter.fire(e, clip_path=None)
                    last_event_ts = time.time()
                # note: actual mp4 write happens after we collect post frames below

            if collecting_post > 0:
                collecting_post -= 1
                if collecting_post == 0:
                    # finalize clip
                    post_frames = [frame]  # include current
                    # a quick mini-queue for the remaining post frames already in ring (approx)
                    clip = write_clip(ring.frames(), post_frames, out_dir=args.outdir, fps=args.fps, prefix="alert")
                    print("Saved clip:", clip)

            cv2.imshow("Harpy-Live", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
