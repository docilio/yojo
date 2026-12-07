#!/usr/bin/env python3
"""sign_frames.py -- make a small run folder with only the speed-sign frames of an existing run (plus one frame either
side), so they can be asked again with other options without touching the original run.
  python3 sign_frames.py --run gp1_full --out gp1_signs        (reads gp1_full/answers.csv, ocr.csv, frames.csv)
  python3 drive_probe.py ask    --out gp1_signs --speeds 10 20 25 30 40 50 60 80 100 120 140 --workers 4
  python3 drive_probe.py report --out gp1_signs ; python3 drive_probe.py ocr --out gp1_signs"""
import argparse, csv
from pathlib import Path
import pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--p", type=float, default=0.5); ap.add_argument("--pad", type=int, default=1)
a = ap.parse_args(); run = Path(a.run)
ans = pd.read_csv(run / "answers.csv"); fr = pd.read_csv(run / "frames.csv")
sel = set(ans.loc[ans.p_speed_sign_visible > a.p, "frame"])
if (run / "ocr.csv").exists():
    o = pd.read_csv(run / "ocr.csv"); o = o[(o.box == "speed_sign_box") & o.text.fillna("").str.contains(r"\d{2,3}")]
    sel |= set(o.frame)
idx = {f: i for i, f in enumerate(fr.frame)}
keep = sorted({j for f in sel if f in idx for j in range(idx[f] - a.pad, idx[f] + a.pad + 1) if 0 <= j < len(fr)})
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
fr.iloc[keep].to_csv(out / "frames.csv", index=False)
print(f"{len(sel)} sign frames (+{a.pad} either side) -> {len(keep)} frames in {out}/frames.csv")
