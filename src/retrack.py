#!/usr/bin/env python3
"""retrack.py -- shift a drive's video-to-GPS sync by a few seconds without re-extracting frames or re-asking.
Rewrites lat, lon, speed_kmh and heading_deg of every frame in candidates.csv from the GPX, at video time + offset.
  python3 retrack.py --candidates d4lrv/candidates.csv --gpx 20261120-233044.gpx --shift 2.0
--shift is added to the drive's current offset (read from the first row of candidates.csv); the old file is kept as .bak"""
import argparse, math, shutil, sys
from datetime import datetime
import numpy as np, pandas as pd
sys.path.insert(0, "."); from gpx_sync import read_gpx, bearing
ap = argparse.ArgumentParser(); ap.add_argument("--candidates", required=True); ap.add_argument("--gpx", required=True)
ap.add_argument("--shift", type=float, required=True); ap.add_argument("--track", help="optional *_track.csv to read the current offset from")
a = ap.parse_args()
t0, T, lat, lon, v = read_gpx(a.gpx)
c = pd.read_csv(a.candidates)
# current offset: the GPS time of the first frame with a position, minus its video time
first = c.dropna(subset=["lat"]).iloc[0]
d = np.hypot((lat - first.lat) * 111000, (lon - first.lon) * 101000)
cand = np.where(d < 3)[0]
off = (T[cand[0]] if len(cand) else T[int(np.argmin(d))]) - first.t_s
if a.track:
    tr = pd.read_csv(a.track); off = (datetime.fromisoformat(tr.utc.iloc[0].replace("Z", "+00:00")) - t0).total_seconds() - tr.video_s.iloc[0]
new = off + a.shift
print(f"current offset {off:+.2f} s, new offset {new:+.2f} s")
shutil.copy(a.candidates, a.candidates + ".bak")
tg = c.t_s.values + new; ok = (tg >= T[0]) & (tg <= T[-1])
c["lat"] = np.where(ok, np.interp(tg, T, lat), np.nan); c["lon"] = np.where(ok, np.interp(tg, T, lon), np.nan)
c["speed_kmh"] = np.where(ok, np.interp(tg, T, v) * 3.6, np.nan).round(1)
i = np.clip(np.searchsorted(T, tg), 1, len(T) - 1)
c["heading_deg"] = [round(bearing((lat[k - 1], lon[k - 1]), (lat[k], lon[k])), 1) if o else np.nan for k, o in zip(i, ok)]
c.to_csv(a.candidates, index=False); print(f"-> {a.candidates} rewritten ({int(ok.sum())} frames with a position); old copy in .bak")
