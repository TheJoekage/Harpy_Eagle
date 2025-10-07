#!/usr/bin/env python
from __future__ import annotations
import argparse, subprocess, sys, shutil
from pathlib import Path
import json
import yt_dlp

OUT_DIR = Path("data/ingest")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def download_video(url: str, outdir: Path) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    # Template creates a unique filename
    tpl = str(outdir / "%(uploader)s-%(id)s-%(title).200B.%(ext)s")
    ydl_opts = {
        "outtmpl": tpl,
        "format": "mp4/bestaudio/best",  # prefer mp4
        "quiet": True,
        "noprogress": True
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        fname = ydl.prepare_filename(info)
        # normalize to .mp4 if needed by re-mux
        return Path(fname)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--urls", default="tools/url_queue.txt", help="file with one URL per line")
    p.add_argument("--out", default=str(OUT_DIR))
    args = p.parse_args()

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    qfile = Path(args.urls)
    if not qfile.exists():
        print(f"No URL file: {qfile}")
        sys.exit(0)

    urls = [u.strip() for u in qfile.read_text(encoding="utf-8").splitlines() if u.strip()]
    done = []
    for u in urls:
        try:
            f = download_video(u, outdir)
            print("Downloaded:", f)
            done.append(u)
        except Exception as e:
            print("Failed:", u, e)

    # write a simple log of completed URLs
    if done:
        Path("tools/url_done.txt").write_text("\n".join(done), encoding="utf-8")

if __name__ == "__main__":
    main()
