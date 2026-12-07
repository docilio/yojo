#!/usr/bin/env python3
"""
release_videos.py -- make the public copies of the own drives: cut out every part inside a privacy zone
(the residential community, by default), strip what the camera hides inside the file, and write contact
sheets so a person can check each clip for anything confidential before it is published.

What is removed, and why:
  - every second whose GPS position (from gpx_sync.py's <video>_track.csv) is inside a privacy zone, plus a
    margin (--pad), so the release starts and ends outside the community gate;
  - the audio (talk inside the car), unless --keep-audio;
  - the GoPro telemetry stream (GPMF: GPS, accelerometer, camera serial) and every metadata tag
    (creation time, device, location); the clip is re-encoded, so no frame from inside a zone survives in
    a key-frame or an edit list;
  - seconds with no GPS position at the start or end of a video (position unknown, so treated as private).

Kept: the picture, and a trimmed track (<clip>_track.csv) with video time restarting at 0 for each clip.

  python3 release_videos.py --zone 24.4801,54.6012,450 --out ../release  GX010123.MP4 GX010124.MP4
  python3 release_videos.py --zone 24.4801,54.6012,450 --out ../release  --dry-run  *.MP4      # plan only

Outputs in --out:
  <video>_c<k>.mp4            each kept stretch (k = 1, 2, ... when a drive passes a zone in the middle)
  <video>_c<k>_track.csv      its track: video_s, frame, utc, lat, lon, speed_kmh, heading_deg
  review/<video>_c<k>_<n>.jpg contact sheets: one thumbnail every --sheet-every seconds, 6 x 5 per sheet
  manifest.csv                source, clip, source start/end, duration, sha256, streams left in the file
Needs ffmpeg and ffprobe on the PATH (brew install ffmpeg).
"""
import argparse, csv, hashlib, json, math, subprocess, sys
from pathlib import Path


def hav(lat1, lon1, lat2, lon2):
    p = math.pi / 180
    a = math.sin((lat2 - lat1) * p / 2) ** 2 + math.cos(lat1 * p) * math.cos(lat2 * p) * math.sin((lon2 - lon1) * p / 2) ** 2
    return 2 * 6371000 * math.asin(math.sqrt(a))


def read_track(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            try:
                lat, lon = float(r["lat"]), float(r["lon"])
            except (ValueError, TypeError):
                lat = lon = float("nan")
            rows.append({**r, "_t": float(r["video_s"]), "_lat": lat, "_lon": lon})
    return rows


def keep_segments(rows, zones, pad, min_len, duration):
    """Stretches [t0, t1] of video time to keep: outside every zone, at least pad s from any private second."""
    if not rows:
        return []
    step = rows[1]["_t"] - rows[0]["_t"] if len(rows) > 1 else 1.0
    private = []
    for r in rows:
        if math.isnan(r["_lat"]):
            private.append(None)  # unknown: decided below
        else:
            private.append(any(hav(r["_lat"], r["_lon"], la, lo) <= rad for la, lo, rad in zones))
    # unknown positions at the ends are private; unknown in the middle take the value of the nearest known second
    known = [i for i, p in enumerate(private) if p is not None]
    if not known:
        return []
    for i in range(len(private)):
        if private[i] is None:
            if i < known[0] or i > known[-1]:
                private[i] = True
            else:
                j = min(known, key=lambda k: abs(k - i)); private[i] = private[j]
    priv_t = [r["_t"] for r, p in zip(rows, private) if p]
    segs, start = [], None
    for r, p in zip(rows, private):
        t = r["_t"]
        if not p and start is None:
            start = t
        if p and start is not None:
            segs.append([start, t - step]); start = None
    if start is not None:
        segs.append([start, rows[-1]["_t"]])
    out = []
    for a, b in segs:
        before = [t for t in priv_t if t < a]
        after = [t for t in priv_t if t > b]
        a2 = before[-1] + pad if before else a      # pad measured from the last private second
        b2 = after[0] - pad if after else b
        a2, b2 = max(a2, rows[0]["_t"]), min(b2, duration, rows[-1]["_t"])
        if b2 - a2 >= min_len:
            out.append((round(a2, 2), round(b2, 2)))
    return out


def probe(path):
    js = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
                        capture_output=True, text=True, check=True).stdout
    return json.loads(js)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+", help="GoPro .MP4 files; each needs <video>_track.csv beside it (gpx_sync.py)")
    ap.add_argument("--zone", action="append", required=True, metavar="LAT,LON,RADIUS_M",
                    help="privacy zone (repeatable): the community, and any other place to leave out")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pad", type=float, default=10.0, help="seconds also cut on the outside of each zone (default 10)")
    ap.add_argument("--min-len", type=float, default=20.0, help="drop kept stretches shorter than this (s)")
    ap.add_argument("--height", type=int, default=1080, help="output height in pixels (0 = as recorded)")
    ap.add_argument("--crf", type=int, default=23)
    ap.add_argument("--keep-audio", action="store_true")
    ap.add_argument("--sheet-every", type=float, default=5.0, help="seconds between contact-sheet thumbnails")
    ap.add_argument("--dry-run", action="store_true", help="print the plan, write nothing")
    a = ap.parse_args()

    zones = []
    for z in a.zone:
        la, lo, r = (float(v) for v in z.split(","))
        zones.append((la, lo, r))
    out = Path(a.out); review = out / "review"
    if not a.dry_run:
        review.mkdir(parents=True, exist_ok=True)
    man_rows = []
    for v in map(Path, a.videos):
        tr = v.with_name(v.stem + "_track.csv")
        if not tr.exists():
            print(f"skip {v.name}: no {tr.name} (run gpx_sync.py first)"); continue
        dur = float(probe(v)["format"]["duration"])
        rows = read_track(tr)
        segs = keep_segments(rows, zones, a.pad, a.min_len, dur)
        cut = dur - sum(b - x for x, b in segs)
        print(f"{v.name}: {dur:.0f} s, keep {len(segs)} stretch(es) "
              + ", ".join(f"{x:.0f}-{b:.0f}s" for x, b in segs) + f"; {cut:.0f} s left out")
        for k, (t0, t1) in enumerate(segs, 1):
            name = f"{v.stem}_c{k}"
            clip = out / f"{name}.mp4"
            if a.dry_run:
                continue
            vf = [f"scale=-2:{a.height}"] if a.height else []
            cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{t0}", "-to", f"{t1}", "-i", str(v),
                   "-map", "0:v:0", "-dn", "-sn", "-map_metadata", "-1", "-map_chapters", "-1",
                   "-c:v", "libx264", "-preset", "veryfast", "-crf", str(a.crf), "-pix_fmt", "yuv420p",
                   "-movflags", "+faststart", "-metadata", "creation_time=1970-01-01T00:00:00Z"]
            if vf:
                cmd += ["-vf", ",".join(vf)]
            if a.keep_audio:
                cmd[cmd.index("-dn"):cmd.index("-dn")] = ["-map", "0:a:0?"]
                cmd += ["-c:a", "aac", "-b:a", "128k"]
            else:
                cmd += ["-an"]
            cmd += [str(clip)]
            subprocess.run(cmd, check=True)
            # trimmed track, video time restarting at 0
            with open(out / f"{name}_track.csv", "w", newline="") as f:
                w = csv.writer(f); w.writerow(["video_s", "frame", "utc", "lat", "lon", "speed_kmh", "heading_deg"])
                for r in rows:
                    if t0 <= r["_t"] <= t1:
                        w.writerow([f"{r['_t'] - t0:.2f}", r["frame"], r["utc"], r["lat"], r["lon"], r["speed_kmh"], r["heading_deg"]])
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(clip), "-vf",
                            f"fps=1/{a.sheet_every},scale=320:-2,drawtext=text='%{{pts\\:hms}}':x=4:y=4:fontsize=18:"
                            "fontcolor=white:box=1:boxcolor=black@0.5,tile=6x5", "-q:v", "4",
                            str(review / f"{name}_%02d.jpg")], check=True)
            info = probe(clip)
            kinds = [s["codec_type"] for s in info["streams"]]
            tags = info["format"].get("tags", {})
            leftover = {k: v for k, v in tags.items() if k.lower() not in ("major_brand", "minor_version", "compatible_brands", "encoder", "creation_time")}
            man_rows.append([v.name, clip.name, t0, t1, round(t1 - t0, 1), sha256(clip), "+".join(kinds),
                             json.dumps(leftover) if leftover else ""])
            if "data" in kinds or leftover:
                print(f"  WARNING {clip.name}: streams {kinds}, tags {leftover}")
    if not a.dry_run and man_rows:
        new = not (out / "manifest.csv").exists()
        with open(out / "manifest.csv", "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["source", "clip", "source_start_s", "source_end_s", "duration_s", "sha256", "streams", "other_tags"])
            w.writerows(man_rows)
        print(f"-> {len(man_rows)} clip(s) in {out}; check every sheet in {review} before publishing")


if __name__ == "__main__":
    main()
