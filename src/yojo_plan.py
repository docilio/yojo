#!/usr/bin/env python3
"""
yojo_plan.py -- decide WHICH frames of a drive are worth a typed call, using the GPS track and a local
detector, and measure how many calls that saves at the same event recall. For the YoJo article (own GoPro
drives) and thesis Appendix E.

Stages
  extract  candidate frames from the video at a base rate (default 2 fps), each joined with the synced GPS
           row from gpx_sync.py (lat, lon, speed, heading)                                -> OUT/candidates.csv
  detect   YOLOv8n on every candidate (local, ~3-10 ms per frame): traffic lights with their colour (red / amber /
           green from the HSV of the box), stop signs, people, vehicles; plus a cheap red-ring detector for
           circular regulatory signs (speed limits)                                       -> OUT/detections_local.csv
  plan     choose the frames to ask, with the reason for each:
             distance   ask every --every-m metres travelled (attributes belong to the road, not to time)
             stopped    while the car is stopped (GPS speed < --stop-kmh) ask once, then nothing until the
                        light seen by YOLO changes colour or the car moves again (no calls while waiting at red)
             trigger    ask when YOLO sees something new: a traffic light, a stop sign, a red-ring sign, a person
             edge       (optional, --graph) ask at least once on every edge of the map-matched route
           writes OUT/frames/ + OUT/frames.csv in the drive_probe format, so the next step is simply
             python3 drive_probe.py ask --out OUT ; python3 drive_probe.py report --out OUT
  replay   needs one FULL run (every candidate asked once, see below). Replays uniform sampling and the GPS/YOLO
           policies on its events, at several budgets, and reports calls per minute and event recall
                                                                                           -> OUT/replay.csv, replay.png

Typical session (one 5-10 min clip; the full run costs about 600-1,200 calls at 1-2 fps, well under 0.50 USD)
  python3 gpx_sync.py  --video GX010123.MP4 --gpx 20261115-124222.gpx          # -> GX010123_track.csv
  python3 yojo_plan.py extract --video GX010123.MP4 --track GX010123_track.csv --out gp1 --fps 2
  python3 yojo_plan.py detect  --out gp1
  # (a) full reference run, once: every candidate frame
  python3 yojo_plan.py plan --out gp1 --policy all --dest gp1_full
  python3 drive_probe.py ask --out gp1_full --workers 4 ; python3 drive_probe.py report --out gp1_full --smooth-s 1
  # (b) the gated policy actually proposed for YoJo
  python3 yojo_plan.py plan --out gp1 --policy gps_yolo --every-m 25 --dest gp1_gated
  # (c) the comparison for the article, no further calls
  python3 yojo_plan.py replay --out gp1 --full gp1_full
"""
import argparse, csv, json, math, shutil, subprocess, sys
from pathlib import Path

import numpy as np

# ------------------------------------------------------------------------------- helpers
def hav(a, b):
    R = 6371000.0; p1, p2 = math.radians(a[0]), math.radians(b[0]); dl = math.radians(b[1] - a[1]); dp = p2 - p1
    return 2 * R * math.asin(math.sqrt(math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2))


def read_csv(p):
    with open(p, newline="") as f: return list(csv.DictReader(f))


def write_csv(p, header, rows):
    with open(p, "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


# ------------------------------------------------------------------------------- extract
def stage_extract(a):
    out = Path(a.out); (out / "candidates").mkdir(parents=True, exist_ok=True)
    track = read_csv(a.track); tt = np.array([float(r["video_s"]) for r in track])
    cols = {k: np.array([float(r[k]) if r[k] not in ("", None) else np.nan for r in track]) for k in ("lat", "lon", "speed_kmh", "heading_deg")}
    vf = f"fps={a.fps},scale='min({a.max_px},iw)':-2"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", a.video, "-vf", vf, "-q:v", "2", str(out / "candidates" / "c_%06d.jpg")], check=True)
    files = sorted((out / "candidates").glob("c_*.jpg")); rows = []
    for i, p in enumerate(files):
        t = i / a.fps
        if t < tt[0] or t > tt[-1]: gps = {k: "" for k in cols}
        else: gps = {k: round(float(np.interp(t, tt, cols[k])), 7 if k in ("lat", "lon") else 1) for k in cols}
        rows.append([p.stem, round(t, 3), str(p), gps["lat"], gps["lon"], gps["speed_kmh"], gps["heading_deg"]])
    write_csv(out / "candidates.csv", ["frame", "t_s", "path", "lat", "lon", "speed_kmh", "heading_deg"], rows)
    (out / "extract.json").write_text(json.dumps({"video": a.video, "fps": a.fps, "max_px": a.max_px, "track": a.track}))
    with_gps = sum(1 for r in rows if r[3] != "")
    print(f"{len(rows)} candidate frames at {a.fps} fps, {with_gps} with a GPS position -> {out/'candidates.csv'}")


# ------------------------------------------------------------------------------- detect
def light_colour(crop):
    import cv2
    if crop.size == 0: return ""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV); bright = hsv[..., 2] > 150; sat = hsv[..., 1] > 90; m = bright & sat
    if m.sum() < 6: return "off"
    h = hsv[..., 0][m]
    red = ((h < 10) | (h > 165)).sum(); amber = ((h >= 10) & (h < 30)).sum(); green = ((h >= 45) & (h < 100)).sum()
    return ["red", "amber", "green"][int(np.argmax([red, amber, green]))]


def red_rings(img):
    """count circular red-ring blobs (regulatory signs, e.g. speed limits) in the upper two thirds of the frame"""
    import cv2
    h, w = img.shape[:2]; roi = img[: int(h * 0.66)]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (0, 110, 70), (10, 255, 255)) | cv2.inRange(hsv, (165, 110, 70), (180, 255, 255))
    m = cv2.medianBlur(m, 5)
    c = cv2.HoughCircles(m, cv2.HOUGH_GRADIENT, dp=1.2, minDist=30, param1=100, param2=18, minRadius=max(6, w // 120), maxRadius=w // 12)
    return 0 if c is None else int(c.shape[1])


def stage_detect(a):
    import cv2
    from ultralytics import YOLO
    out = Path(a.out); cand = read_csv(out / "candidates.csv"); model = YOLO(a.yolo)
    names = {0: "person", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck", 9: "traffic_light", 11: "stop_sign"}
    rows = []
    for k, r in enumerate(cand):
        img = cv2.imread(r["path"]); res = model.predict(img, verbose=False, conf=a.conf, classes=list(names))[0]
        n = {v: 0 for v in names.values()}; colours = []
        for b, c, cf in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy().astype(int), res.boxes.conf.cpu().numpy()):
            n[names[c]] += 1
            if names[c] == "traffic_light":
                x0, y0, x1, y1 = b.astype(int); colours.append((float(cf), light_colour(img[max(0, y0):y1, max(0, x0):x1])))
        col = max(colours)[1] if colours else ""
        rows.append([r["frame"], r["t_s"], n["traffic_light"], col, n["stop_sign"], red_rings(img), n["person"],
                     n["car"] + n["bus"] + n["truck"] + n["motorcycle"]])
        if (k + 1) % 200 == 0: print(f"  {k+1}/{len(cand)}", flush=True)
    write_csv(out / "detections_local.csv", ["frame", "t_s", "lights", "light_colour", "stop_signs", "red_rings", "persons", "vehicles"], rows)
    print(f"-> {out/'detections_local.csv'} ({len(rows)} frames)")


# ------------------------------------------------------------------------------- map matching (optional)
def load_graph(path):
    g = read_csv(path)
    return [((float(r["lat_u"]), float(r["lon_u"])), (float(r["lat_v"]), float(r["lon_v"])), f"{r['u']}-{r['v']}") for r in g]


def nearest_edge(p, edges, heading):
    lat0 = math.radians(p[0]); kx, ky = 111320 * math.cos(lat0), 110540
    P = np.array([p[1] * kx, p[0] * ky]); best = (1e18, None)
    for a_, b_, eid in edges:
        A = np.array([a_[1] * kx, a_[0] * ky]); B = np.array([b_[1] * kx, b_[0] * ky]); AB = B - A
        t = float(np.clip(np.dot(P - A, AB) / (np.dot(AB, AB) + 1e-9), 0, 1)); d = float(np.linalg.norm(A + t * AB - P))
        if heading == heading and np.linalg.norm(AB) > 5:                       # penalise the opposite direction
            eb = (math.degrees(math.atan2(AB[0], AB[1])) + 360) % 360; dh = abs((eb - heading + 180) % 360 - 180)
            d += 0.5 * dh
        if d < best[0]: best = (d, eid)
    return best[1] if best[0] < 60 else ""


# ------------------------------------------------------------------------------- plan
def choose(cand, det, policy, every_m, stop_kmh, graph=None, every_s=None):
    """returns list of (index, reason)"""
    sel = []; dist_since = 1e9; last_xy = None; stopped = False; stop_colour = None; pending = None; seen_prev = set(); last_edge = None
    for i, r in enumerate(cand):
        d = det[i] if det else {}
        lat, lon = (float(r["lat"]), float(r["lon"])) if r["lat"] not in ("", None) else (None, None)
        v = float(r["speed_kmh"]) if r["speed_kmh"] not in ("", None) else None
        if policy == "all": sel.append((i, "all")); continue
        if policy == "uniform":
            if i % max(1, int(every_s)) == 0: sel.append((i, "uniform"))
            continue
        step = hav(last_xy, (lat, lon)) if (last_xy and lat is not None) else 0.0
        if lat is not None: last_xy = (lat, lon)
        dist_since += step
        reason = None
        now_stopped = v is not None and v < stop_kmh
        if now_stopped:
            col = d.get("light_colour", "") or ""
            if col == "off": col = ""                     # LED lights flicker between frames: "off" carries no information
            if not stopped: reason = "stop"; stop_colour = col; pending = None
            elif policy == "gps_yolo" and col:
                if not stop_colour: stop_colour = col
                elif col != stop_colour:                  # a change must hold on two consecutive frames (debounce)
                    if pending == col: reason = "light_change"; stop_colour = col; pending = None
                    else: pending = col
                else: pending = None
            stopped = True
        else:
            if stopped: reason = "moving_again"; dist_since = 0.0
            stopped = False
            if dist_since >= every_m: reason = reason or "distance"
            if policy == "gps_yolo":
                now = set()
                if int(d.get("lights", 0)): now.add("light")
                if int(d.get("stop_signs", 0)): now.add("stop_sign")
                if int(d.get("red_rings", 0)): now.add("ring")
                if int(d.get("persons", 0)): now.add("person")
                new = now - seen_prev; seen_prev = now
                if new and not reason: reason = "trigger:" + "+".join(sorted(new))
            if graph and lat is not None:
                e = nearest_edge((lat, lon), graph, float(r["heading_deg"]) if r["heading_deg"] not in ("", None) else float("nan"))
                if e and e != last_edge:
                    last_edge = e
                    if not reason: reason = "edge"
        if reason:
            sel.append((i, reason))
            if not now_stopped: dist_since = 0.0
    return sel


def stage_plan(a):
    out = Path(a.out); cand = read_csv(out / "candidates.csv")
    det = read_csv(out / "detections_local.csv") if (out / "detections_local.csv").exists() else None
    if a.policy == "gps_yolo" and det is None: sys.exit("run 'detect' first (or use --policy gps)")
    graph = load_graph(a.graph) if a.graph else None
    sel = choose(cand, det, a.policy, a.every_m, a.stop_kmh, graph, a.every_s)
    dest = Path(a.dest or (str(out) + "_" + a.policy)); (dest / "frames").mkdir(parents=True, exist_ok=True)
    rows = []; reasons = {}
    for i, why in sel:
        r = cand[i]; src = Path(r["path"]); dst = dest / "frames" / (src.stem + src.suffix)
        if not dst.exists(): shutil.copy2(src, dst)
        rows.append([src.stem, r["t_s"], str(dst)]); reasons[why.split(":")[0]] = reasons.get(why.split(":")[0], 0) + 1
    write_csv(dest / "frames.csv", ["frame", "t_s", "path"], rows)
    write_csv(dest / "plan.csv", ["frame", "t_s", "reason", "lat", "lon", "speed_kmh"],
              [[cand[i]["frame"], cand[i]["t_s"], why, cand[i]["lat"], cand[i]["lon"], cand[i]["speed_kmh"]] for i, why in sel])
    dur = float(cand[-1]["t_s"]) - float(cand[0]["t_s"]) if len(cand) > 1 else 1
    stopped_s = sum(1 for r in cand if r["speed_kmh"] not in ("", None) and float(r["speed_kmh"]) < a.stop_kmh) / max(1e-9, float(json.loads((out / "extract.json").read_text())["fps"]))
    print(f"policy {a.policy}: {len(sel)} of {len(cand)} candidate frames ({100*len(sel)/len(cand):.0f}%), {60*len(sel)/dur:.1f} calls per minute; "
          f"car stopped {stopped_s:.0f} s of {dur:.0f} s")
    print("  reasons:", reasons)
    print(f"-> {dest}/frames.csv (drive_probe format). Next: python3 drive_probe.py ask --out {dest}")


# ------------------------------------------------------------------------------- replay
def stage_replay(a):
    """events come from the FULL run (drive_probe report on every candidate); a policy keeps an event if it asks
    at least one frame inside it"""
    out = Path(a.out); full = Path(a.full); cand = read_csv(out / "candidates.csv")
    det = read_csv(out / "detections_local.csv") if (out / "detections_local.csv").exists() else None
    ev = read_csv(full / "detections.csv"); ev = [e for e in ev if e.get("event")]
    fps = float(json.loads((out / "extract.json").read_text())["fps"]); dur = len(cand) / fps
    t = np.array([float(r["t_s"]) for r in cand])
    graph = load_graph(a.graph) if a.graph else None
    def recall(sel):
        ts = np.array([t[i] for i, _ in sel]); kept = 0; bycls = {}
        for e in ev:
            t0, t1 = float(e["t_start"]), float(e["t_end"]) + 1.0 / fps
            hit = bool(((ts >= t0) & (ts <= t1)).any()); kept += hit
            c = e["event"]; k, n = bycls.get(c, (0, 0)); bycls[c] = (k + hit, n + 1)
        return kept / max(1, len(ev)), bycls
    rows = []
    for k in (1, 2, 3, 4, 6, 8, 12):
        s = choose(cand, None, "uniform", 0, 0, None, k); r, _ = recall(s); rows.append(["uniform", f"every {k}", len(s), 60 * len(s) / dur, r])
    for m in (10, 15, 25, 40, 60):
        s = choose(cand, None, "gps", m, a.stop_kmh); r, _ = recall(s); rows.append(["gps", f"{m} m", len(s), 60 * len(s) / dur, r])
        if det:
            s = choose(cand, det, "gps_yolo", m, a.stop_kmh); r, by = recall(s); rows.append(["gps_yolo", f"{m} m", len(s), 60 * len(s) / dur, r])
        if graph:
            s = choose(cand, det, "gps_yolo" if det else "gps", m, a.stop_kmh, graph); r, _ = recall(s); rows.append(["gps_yolo_edge", f"{m} m", len(s), 60 * len(s) / dur, r])
    write_csv(out / "replay.csv", ["policy", "setting", "calls", "calls_per_min", "event_recall"], [[p, s, c, round(cpm, 1), round(r, 3)] for p, s, c, cpm, r in rows])
    print(f"{len(ev)} events in the full run ({len(cand)} frames, {dur/60:.1f} min)")
    for p, s, c, cpm, r in rows: print(f"  {p:14s} {s:9s} {c:5d} calls  {cpm:5.1f}/min  recall {100*r:5.1f}%")
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 3.2))
        for p, mk in (("uniform", "o-"), ("gps", "s-"), ("gps_yolo", "^-"), ("gps_yolo_edge", "d-")):
            pts = sorted([(cpm, 100 * r) for q, _, _, cpm, r in rows if q == p])
            if pts: ax.plot(*zip(*pts), mk, ms=4, label=p)
        ax.set_xlabel("typed calls per minute"); ax.set_ylabel("event recall (%)"); ax.legend(fontsize=7, frameon=False); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(out / "replay.png", dpi=200); print(f"-> {out/'replay.csv'}, {out/'replay.png'}")
    except Exception as e:
        print("plot skipped:", e)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["extract", "detect", "plan", "replay"])
    ap.add_argument("--out", required=True); ap.add_argument("--video"); ap.add_argument("--track")
    ap.add_argument("--fps", type=float, default=2.0, help="candidate frame rate"); ap.add_argument("--max-px", type=int, default=1568)
    ap.add_argument("--yolo", default="yolov8n.pt"); ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--policy", choices=["all", "uniform", "gps", "gps_yolo"], default="gps_yolo")
    ap.add_argument("--every-m", type=float, default=25.0); ap.add_argument("--every-s", type=float, default=2, help="uniform: every k-th candidate")
    ap.add_argument("--stop-kmh", type=float, default=3.0); ap.add_argument("--graph", help="optional graph CSV from rev_collect.py build (edge trigger)")
    ap.add_argument("--dest"); ap.add_argument("--full", help="replay: folder of the full reference run (drive_probe report done)")
    a = ap.parse_args()
    {"extract": stage_extract, "detect": stage_detect, "plan": stage_plan, "replay": stage_replay}[a.stage](a)


if __name__ == "__main__":
    main()
