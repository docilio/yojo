#!/usr/bin/env python3
"""
night_sharp.py -- at night, choose the SHARPEST frames around each known sign instead of a fixed 0.5 s grid.
Extracts every window of night_sign_windows_driveF.csv at --fps (default 10) from the full-resolution video,
scores each frame's sharpness locally (variance of the Laplacian, ~1 ms per frame, no API), and keeps the
--keep sharpest frames per second (default 2, so the number of typed calls equals the 0.5 s grid).
  python3 night_sharp.py --video GX_1475_full.MP4 --out d4sharp_full
  python3 drive_probe.py ask --out d4sharp_full --workers 4 --max-calls 1000 --generic
  python3 drive_probe.py report --out d4sharp_full --smooth-s 1 ; python3 drive_probe.py ocr --out d4sharp_full
"""
import argparse, csv, subprocess, tempfile
from pathlib import Path
import cv2, numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--video", required=True); ap.add_argument("--out", default="d4sharp_full")
ap.add_argument("--windows", default="night_sign_windows_driveF.csv"); ap.add_argument("--fps", type=float, default=10)
ap.add_argument("--keep", type=int, default=2); ap.add_argument("--max-px", type=int, default=1568)
a = ap.parse_args()
out = Path(a.out); (out / "frames").mkdir(parents=True, exist_ok=True)
rows, scores = [], []
for w in csv.DictReader(open(a.windows)):
    s, e = float(w["start_s"]), float(w["end_s"])
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["ffmpeg", "-v", "error", "-ss", str(s), "-t", str(e - s), "-i", a.video,
                        "-vf", f"fps={a.fps},scale='min({a.max_px},iw)':-2", "-q:v", "2", f"{tmp}/f_%04d.jpg"], check=True)
        fs = sorted(Path(tmp).glob("f_*.jpg")); per = {}
        for k, f in enumerate(fs):
            t = s + k / a.fps; g = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
            h = g.shape[0]; roi = g[: int(h * 0.7)]                       # signs sit above the bonnet line
            sharp = float(cv2.Laplacian(roi, cv2.CV_64F).var())
            per.setdefault(int(t), []).append((sharp, t, f))
        for sec, lst in per.items():
            for sharp, t, f in sorted(lst, reverse=True)[: a.keep]:
                name = f"sh_{t:07.1f}".replace(".", "_"); dst = out / "frames" / f"{name}.jpg"
                dst.write_bytes(f.read_bytes()); rows.append([name, round(t, 2), str(dst)]); scores.append([name, round(t, 2), round(sharp, 1)])
with open(out / "frames.csv", "w", newline="") as f:
    w_ = csv.writer(f); w_.writerow(["frame", "t_s", "path"]); w_.writerows(sorted(rows, key=lambda r: r[1]))
with open(out / "sharpness.csv", "w", newline="") as f:
    w_ = csv.writer(f); w_.writerow(["frame", "t_s", "laplacian_var"]); w_.writerows(sorted(scores, key=lambda r: r[1]))
print(f"{len(rows)} sharpest frames from {a.fps:g} fps -> {out}/frames.csv (sharpness in {out}/sharpness.csv)")
