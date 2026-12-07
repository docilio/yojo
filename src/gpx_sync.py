#!/usr/bin/env python3
"""
gpx_sync.py -- align a phone GPX track with a GoPro video, then give every frame a position and a speed.

Why it works without a clap or a timestamp on screen: the car's speed is visible in the video itself.
When the car stops, the image stops moving; when it accelerates, the image moves faster. The script
measures how much the image moves every second (dense optical flow in the lower part of the frame,
where the road is), and slides the GPS speed curve over it until the two match best. Stops at lights
and roundabouts make the match sharp, typically to within one second.

  pip install opencv-python numpy pandas matplotlib --break-system-packages   (if needed)
  python3 gpx_sync.py --video GX010123.MP4 --gpx 20261115-124222.gpx
  python3 gpx_sync.py --video GX010123.MP4 --gpx 20261115-124222.gpx --offset 37.0   # skip the search

Outputs, next to the video (prefix = video name):
  <video>_sync.png      GPS speed and video motion on one time axis, before and after alignment
  <video>_track.csv     one row per second of video (or per --every frames): video time, UTC, lat, lon, speed, heading
  <video>.srt           subtitles with UTC time and GPS speed: open the video in VLC and check that the speed
                        drops to 0 exactly when the car stops (VLC: Subtitle > Add Subtitle File)
  prints the offset: video time t corresponds to GPS time  t0_video + offset
"""
import argparse, json, math, subprocess, sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


# ------------------------------------------------------------------------------- inputs
def read_gpx(path):
    root = ET.parse(path).getroot(); ns = {"g": root.tag.split("}")[0].strip("{")}
    rows = []
    for e in root.findall(".//g:trkpt", ns):
        t = e.find("g:time", ns)
        if t is None: continue
        sp = e.find("g:speed", ns)
        rows.append((datetime.fromisoformat(t.text.replace("Z", "+00:00")), float(e.get("lat")), float(e.get("lon")),
                     float(sp.text) if sp is not None and sp.text else float("nan")))
    rows.sort()
    t0 = rows[0][0]
    T = np.array([(r[0] - t0).total_seconds() for r in rows]); lat = np.array([r[1] for r in rows]); lon = np.array([r[2] for r in rows])
    v = np.array([r[3] for r in rows])
    # speed from positions where the logger gave none
    dist = np.r_[0, [hav((lat[i], lon[i]), (lat[i + 1], lon[i + 1])) for i in range(len(T) - 1)]]
    vpos = np.r_[0, dist[1:] / np.maximum(np.diff(T), 1e-3)]
    v = np.where(np.isfinite(v), v, vpos)
    return t0, T, lat, lon, v


def hav(a, b):
    R = 6371000.0; p1, p2 = math.radians(a[0]), math.radians(b[0]); dl = math.radians(b[1] - a[1]); dp = p2 - p1
    return 2 * R * math.asin(math.sqrt(math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2))


def bearing(a, b):
    p1, p2 = math.radians(a[0]), math.radians(b[0]); dl = math.radians(b[1] - a[1])
    x = math.sin(dl) * math.cos(p2); y = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(x, y)) + 360) % 360


def video_info(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
                         capture_output=True, text=True)
    j = json.loads(out.stdout); vs = next(s for s in j["streams"] if s["codec_type"] == "video")
    num, den = vs["r_frame_rate"].split("/"); fps = float(num) / float(den)
    dur = float(j["format"]["duration"])
    ct = (j["format"].get("tags", {}) or {}).get("creation_time") or (vs.get("tags", {}) or {}).get("creation_time")
    ct = datetime.fromisoformat(ct.replace("Z", "+00:00")) if ct else None
    return fps, dur, ct, int(vs["width"]), int(vs["height"])


def motion_signal(path, fps, dur, step_s=0.5, width=320):
    """mean optical-flow magnitude in the lower half of the frame, sampled every step_s seconds"""
    import cv2
    cap = cv2.VideoCapture(str(path)); step = max(1, int(round(fps * step_s)))
    times, mags, prev, idx = [], [], None, 0
    while True:
        ok = cap.grab()
        if not ok: break
        if idx % step == 0:
            ok, fr = cap.retrieve()
            if not ok: break
            h, w = fr.shape[:2]; s = width / w
            g = cv2.cvtColor(cv2.resize(fr, (width, int(h * s))), cv2.COLOR_BGR2GRAY)
            g = g[g.shape[0] // 2:, :]                       # road half: the sky and the dashboard move little
            if prev is not None:
                f = cv2.calcOpticalFlowFarneback(prev, g, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                mags.append(float(np.median(np.hypot(f[..., 0], f[..., 1])))); times.append(idx / fps)
            prev = g
        idx += 1
        if idx % int(fps * 60) == 0: print(f"  motion: {idx/fps/60:.0f} of {dur/60:.0f} min", flush=True)
    cap.release()
    return np.array(times), np.array(mags)


# ------------------------------------------------------------------------------- alignment
def best_offset(tv, mv, T, v, lo, hi, res=0.25, stop_kmh=3.0):
    """offset (s) such that video time t corresponds to GPS time t + offset.
    The match is made on STOPS, not on the speed curve: on smooth asphalt the image of the road barely moves even
    at speed, so the amount of motion is a poor speed gauge, but a stopped car gives an unmistakably still image.
    The video is 'stopped' where its motion is below a threshold halfway (in log scale) between its quietest
    level and its median; the GPS is 'stopped' below stop_kmh. The score is the phi correlation of the two."""
    lm = np.log(mv + 1e-3); thr = 0.5 * (np.percentile(lm, 3) + np.median(lm))
    sv = (lm < thr).astype(float)
    gstop = (v * 3.6 < stop_kmh).astype(float)
    best = (-2, None); curve = []
    for off in np.arange(lo, hi + res, res):
        tg = tv + off; ok = (tg >= T[0]) & (tg <= T[-1])
        if ok.sum() < 0.5 * len(tv): curve.append((off, np.nan)); continue
        g = np.interp(tg[ok], T, gstop) > 0.5; s = sv[ok] > 0.5
        if g.std() == 0 or s.std() == 0: curve.append((off, np.nan)); continue
        r = float(np.corrcoef(s, g)[0, 1]); curve.append((off, r))
        if r > best[0]: best = (r, off)
    return best[1], best[0], np.array(curve)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True); ap.add_argument("--gpx", required=True)
    ap.add_argument("--offset", type=float, help="known offset in seconds (GPS time of video t=0, from the GPX start); skips the search")
    ap.add_argument("--search", type=float, default=900, help="search window in seconds around the first guess (default 15 min)")
    ap.add_argument("--every", type=float, default=1.0, help="seconds between rows of the output table")
    a = ap.parse_args()
    vid = Path(a.video); t0, T, lat, lon, v = read_gpx(a.gpx)
    fps, dur, ct, W, H = video_info(vid)
    print(f"video {vid.name}: {dur:.1f} s, {fps:.2f} fps, {W}x{H}, creation_time {ct}")
    print(f"gpx: {len(T)} points from {t0:%H:%M:%S} UTC, {T[-1]:.0f} s, max speed {np.nanmax(v)*3.6:.0f} km/h")
    if a.offset is not None:
        off, r = a.offset, float("nan"); curve = None
    else:
        guess = (ct - t0).total_seconds() if ct else (T[-1] - dur) / 2
        # GoPro creation_time is often the END of the recording, or in local time; try those readings too
        cands = [guess, guess - dur, guess - 4 * 3600, guess - 4 * 3600 - dur]
        cands = [c for c in cands if -a.search <= c <= T[-1] + a.search] or [(T[-1] - dur) / 2]
        print("measuring motion in the video (a few minutes)...")
        tv, mv = motion_signal(vid, fps, dur)
        lo = min(cands) - a.search; hi = max(cands) + a.search
        lo = max(lo, -dur + 30); hi = min(hi, T[-1] - 30)
        off, r, curve = best_offset(tv, mv, T, v, lo, hi)
        print(f"best offset {off:+.2f} s (correlation {r:.2f}); first guess from creation_time {guess:+.0f} s")
        if r < 0.5: print("  WARNING: weak match. Check the plot; if needed give --offset by hand (e.g. from a stop you can see).")
        try:
            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            fig, ax = plt.subplots(2, 1, figsize=(10, 5.5))
            ax[0].plot(curve[:, 0], curve[:, 1]); ax[0].axvline(off, color="r"); ax[0].set_xlabel("offset (s)"); ax[0].set_ylabel("stop agreement (phi)")
            ax[1].plot(tv, (mv - mv.mean()) / mv.std(), label="video motion (z)", lw=.8)
            g = np.interp(tv + off, T, v); ax[1].plot(tv, (g - g.mean()) / g.std(), label="GPS speed (z), aligned", lw=.8)
            ax[1].set_xlabel("video time (s)"); ax[1].legend(); fig.tight_layout(); fig.savefig(vid.with_name(vid.stem + "_sync.png"), dpi=120)
        except Exception as e:
            print("plot skipped:", e)
    # ---- per-row table and subtitles
    rows = []; srt = []
    for k, t in enumerate(np.arange(0, dur, a.every)):
        tg = t + off
        if tg < T[0] or tg > T[-1]: continue
        la, lo_ = float(np.interp(tg, T, lat)), float(np.interp(tg, T, lon))
        i = int(np.clip(np.searchsorted(T, tg), 1, len(T) - 1))
        hd = bearing((lat[i - 1], lon[i - 1]), (lat[i], lon[i])) if (lat[i] != lat[i - 1] or lon[i] != lon[i - 1]) else float("nan")
        sp = float(np.interp(tg, T, v)) * 3.6; utc = t0 + timedelta(seconds=float(tg))
        rows.append((round(t, 3), int(round(t * fps)), utc.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z", round(la, 7), round(lo_, 7), round(sp, 1), round(hd, 1) if hd == hd else ""))
        def ts(x): return f"{int(x//3600):02d}:{int(x%3600//60):02d}:{int(x%60):02d},{int((x%1)*1000):03d}"
        srt.append(f"{len(srt)+1}\n{ts(t)} --> {ts(t + a.every)}\n{utc:%H:%M:%S} UTC   {sp:5.1f} km/h\n")
    import csv
    with open(vid.with_name(vid.stem + "_track.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["video_s", "frame", "utc", "lat", "lon", "speed_kmh", "heading_deg"]); w.writerows(rows)
    vid.with_name(vid.stem + ".srt").write_text("\n".join(srt))
    cover = len(rows) * a.every
    print(f"offset {off:+.2f} s: video t=0 is {t0 + timedelta(seconds=off):%H:%M:%S} UTC; {cover:.0f} of {dur:.0f} s of video covered by the GPS track")
    print(f"-> {vid.stem}_track.csv, {vid.stem}.srt" + ("" if a.offset is not None else f", {vid.stem}_sync.png"))


if __name__ == "__main__":
    main()
