#!/usr/bin/env python3
"""
speed_probe2.py -- speed over time on short windows at 30 fps, three methods on the same frames.

  extract : cut windows from the video at 30 fps (default: 0-20 s highway, 60-70 s car park), rotation
            applied, long side <= 1568 px. Writes <out>/<window>/frames.csv
  flow    : sparse Lucas-Kanade on corners found in the lane-marking region (rows 50-80 % of the
            image, centre 40 % of the width; the bonnet, bottom 15 %, is masked). Median downward
            velocity of tracked points, px/s, per consecutive pair. No API.
  ask     : Jev on frame pairs at a given gap (1 = 1/30 s, 2 = 1/15 s, 6 = 1/5 s):
              speed_bin, moving, speed_conf       (typed estimate, both frames in the state)
              dash_a, dash_b                      (same nearest dash in both frames)
              next_dash_a                         (the dash ahead of it, in the first frame: dash pitch ruler)
              dash_visible
  report  : speed.csv per window and gap, three curves on one timeline, correlations, and the two
            dash rulers (own length, --dash-m; pitch to the next dash, --pitch-m).

Usage
  python3 speed_probe2.py extract --video yas.mp4 --out sp2 --windows highway:0:20 parking:60:70
  python3 speed_probe2.py flow    --out sp2
  python3 speed_probe2.py ask     --out sp2 --gaps 1 2 6 --workers 8        # ~ (600+300) x 3 pairs
  python3 speed_probe2.py report  --out sp2 --dash-m 3.0 --pitch-m 12.0
  python3 speed_probe2.py ask     --out sp2 --gaps 2 --mock                 # offline test
"""
from __future__ import annotations

import argparse, base64, csv, hashlib, json, os, random, subprocess, sys, time, uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

JEV_URL = os.environ.get("TYPESAFE_BASE_URL", "https://api.typesafe.ai") + "/v1/systemone"
USD_PER_MTOK = 0.042
FPS = 30
BINS = {"0": (0, 0), "0-10": (0, 10), "10-30": (10, 30), "30-50": (30, 50), "50-70": (50, 70),
        "70-90": (70, 90), "90-110": (90, 110), "110-130": (110, 130), "130+": (130, 150)}
BIN_MID = {k: (a + b) / 2 for k, (a, b) in BINS.items()}

QUESTIONS = {
    "moving": {"type": "noul", "instructions": "Is the camera vehicle moving between `frames.before` and `frames.after`, taken `frames.dt_s` seconds apart?"},
    "speed_bin": {"type": "choice",
                  "instructions": "Estimate the speed of the camera vehicle from how far the road markings and roadside objects moved "
                                  "between `frames.before` and `frames.after`, taken `frames.dt_s` seconds apart. A highway lane dash is about "
                                  "3 m long and the dashes repeat about every 12 m. Do not use the road type alone.",
                  "criteria": {k: (f"{k} km/h." if k != "0" else "Stopped.") for k in BINS}},
    "speed_conf": {"type": "score", "instructions": "How clearly can the motion between `frames.before` and `frames.after` be judged?",
                   "criteria": ["Not at all.", "Roughly: something moved.", "Well: the same markings or objects are identifiable in both frames and clearly displaced."]},
    "dash_visible": {"type": "noul", "instructions": "Is a dashed lane marking in the camera's own lane visible in both `frames.before` and `frames.after`?"},
    "dash_a": {"type": "box", "instructions": "The nearest complete dashed lane-marking segment in the camera's own lane in `frames.before`."},
    "dash_b": {"type": "box", "instructions": "The same dashed segment as the nearest complete one in `frames.before`, as it appears in `frames.after`."},
    "next_dash_a": {"type": "box", "instructions": "The dashed lane-marking segment immediately ahead of the nearest complete one, in the camera's own lane, in `frames.before`."},
}
PROMPT_VERSION = hashlib.sha256(json.dumps(QUESTIONS, sort_keys=True).encode()).hexdigest()[:12]


def read_frames(wdir: Path):
    return list(csv.DictReader((wdir / "frames.csv").open()))


def windows_of(out: Path):
    return sorted(p for p in out.iterdir() if p.is_dir() and (p / "frames.csv").exists())


# ----------------------------------------------------------------------------- extract
def stage_extract(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    scale = "scale='if(gt(iw,ih),min(1568,iw),-2)':'if(gt(iw,ih),-2,min(1568,ih))'"
    for spec in a.windows:
        name, t0, t1 = spec.split(":"); t0, t1 = float(t0), float(t1)
        wdir = out / name; (wdir / "frames").mkdir(parents=True, exist_ok=True)
        vf = f"fps={FPS},{scale}" if not a.transpose else f"transpose={a.transpose},fps={FPS},{scale}"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(t0), "-t", str(t1 - t0), "-i", a.video, "-vf", vf, "-q:v", "2",
                        str(wdir / "frames" / "f_%05d.jpg")], check=True)
        frames = sorted((wdir / "frames").glob("f_*.jpg"))
        with (wdir / "frames.csv").open("w", newline="") as f:
            w = csv.writer(f); w.writerow(["frame", "t_s", "path"])
            for i, p in enumerate(frames):
                w.writerow([p.stem, round(t0 + i / FPS, 4), str(p)])
        print(f"{name}: {len(frames)} frames, {t0}-{t1} s at {FPS} fps")


# ----------------------------------------------------------------------------- flow (sparse LK)
def stage_flow(a):
    import cv2
    out = Path(a.out)
    for wdir in windows_of(out):
        fr = read_frames(wdir); rows = []
        g_prev = None
        for i in range(len(fr) - 1):
            g0 = g_prev if g_prev is not None else cv2.cvtColor(cv2.imread(fr[i]["path"]), cv2.COLOR_BGR2GRAY)
            g1 = cv2.cvtColor(cv2.imread(fr[i + 1]["path"]), cv2.COLOR_BGR2GRAY)
            H, W = g0.shape
            mask = np.zeros_like(g0); mask[int(H * a.roi_top):int(H * a.roi_bottom), int(W * 0.30):int(W * 0.70)] = 255
            pts = cv2.goodFeaturesToTrack(g0, maxCorners=200, qualityLevel=0.01, minDistance=5, mask=mask, blockSize=5)
            v_med = v_p75 = np.nan; n_ok = 0
            if pts is not None and len(pts) >= 5:
                nxt, st, err = cv2.calcOpticalFlowPyrLK(g0, g1, pts, None, winSize=(21, 21), maxLevel=3,
                                                        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
                ok = st.reshape(-1) == 1
                d = (nxt - pts).reshape(-1, 2)[ok]
                # keep points whose motion is mostly downward (forward driving) and not wild
                dy = d[:, 1]; dx = d[:, 0]
                keep = (dy > 0) & (np.abs(dx) < 0.6 * dy + 2)
                if keep.sum() >= 5:
                    dy = dy[keep]; n_ok = int(keep.sum())
                    dt = float(fr[i + 1]["t_s"]) - float(fr[i]["t_s"])
                    v_med, v_p75 = float(np.median(dy)) / dt, float(np.percentile(dy, 75)) / dt
            rows.append({"frame_a": fr[i]["frame"], "t_s": float(fr[i]["t_s"]), "flow_px_s": v_med, "flow_p75_px_s": v_p75, "tracked": n_ok})
            g_prev = g1
        with (wdir / "speed_flow.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
        good = sum(1 for r in rows if r["tracked"] >= 5)
        print(f"{wdir.name}: {len(rows)} pairs, {good} with >=5 tracked points -> {wdir/'speed_flow.csv'}")


# ----------------------------------------------------------------------------- ask
def mock(rng, t, dt):
    v = 85 if t < 30 else 15
    keys = list(BINS); p = np.array([np.exp(-((BIN_MID[k] - v) / 15) ** 2) for k in keys]); p /= p.sum()
    y = 0.62 + rng.random() * 0.1; L = 0.03; move = (v / 3.6) * dt * (L / 3.0)
    return {"moving": {"noul": 0.95}, "speed_bin": {"choice": keys[int(p.argmax())], "probabilities": {k: float(x) for k, x in zip(keys, p)}},
            "speed_conf": {"score": 1.6, "probabilities": [.1, .2, .7]}, "dash_visible": {"noul": 0.85},
            "dash_a": {"box": {"top": y, "bottom": y + L, "left": .46, "right": .5}, "confidence": .7},
            "dash_b": {"box": {"top": y + move, "bottom": y + L + move, "left": .46, "right": .5}, "confidence": .65},
            "next_dash_a": {"box": {"top": y - 4 * L, "bottom": y - 3 * L, "left": .47, "right": .5}, "confidence": .6}}


def one_call(f0, f1, model, key, use_mock, gap):
    import requests
    d0, d1 = Path(f0["path"]).read_bytes(), Path(f1["path"]).read_bytes()
    r0, r1 = str(uuid.uuid4()), str(uuid.uuid4()); dt = round(float(f1["t_s"]) - float(f0["t_s"]), 4)
    body = {"model": model, "state": {"frames": {"before": r0, "after": r1, "dt_s": dt}},
            "assets": {r0: {"type": "image", "format": "jpg", "data_base64": base64.b64encode(d0).decode()},
                       r1: {"type": "image", "format": "jpg", "data_base64": base64.b64encode(d1).decode()}},
            "questions": QUESTIONS}
    t0 = time.perf_counter()
    if use_mock:
        resp = {"model": model, "answers": mock(random.Random(f0["frame"]), float(f0["t_s"]), dt), "usage": {"input_tokens": 2900}}
    else:
        r = requests.post(JEV_URL, json=body, timeout=120, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "TypeSafe-Danger-Zone-Images": "true"})
        if r.status_code != 200:
            return {"frame_a": f0["frame"], "frame_b": f1["frame"], "gap": gap, "error": f"HTTP {r.status_code}: {r.text[:200]}"}
        resp = r.json()
    return {"frame_a": f0["frame"], "frame_b": f1["frame"], "gap": gap, "t_s": float(f0["t_s"]), "dt_s": dt, "model": model,
            "model_reported": resp.get("model"), "elapsed_s": round(time.perf_counter() - t0, 3), "usage": resp.get("usage"),
            "prompt": {"questions_version": PROMPT_VERSION, "img_a": hashlib.sha256(d0).hexdigest()[:12], "img_b": hashlib.sha256(d1).hexdigest()[:12], "dt_s": dt},
            "answers": resp["answers"]}


def stage_ask(a):
    out = Path(a.out); key = os.environ.get("TYPESAFE_API_KEY")
    if not a.mock and not key: sys.exit("set TYPESAFE_API_KEY or use --mock")
    for wdir in windows_of(out):
        fr = read_frames(wdir); led = wdir / "speed_ledger.jsonl"; done = set()
        if led.exists():
            for line in led.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    if "answers" in r and r["prompt"]["questions_version"] == PROMPT_VERSION and r["model"] == a.model:
                        done.add((r["frame_a"], r["gap"]))
        todo = []
        for gap in a.gaps:
            step = a.every if a.every else gap  # sample every `every` frames (default: non-overlapping pairs)
            for i in range(0, len(fr) - gap, step):
                if (fr[i]["frame"], gap) not in done: todo.append((fr[i], fr[i + gap], gap))
        todo = todo[: a.max_calls]
        print(f"{wdir.name}: asking {len(todo)} pairs (gaps {a.gaps}), {len(done)} already in ledger")
        ok = err = tok = 0
        with led.open("a") as lf, ThreadPoolExecutor(max_workers=a.workers) as ex:
            futs = [ex.submit(one_call, f0, f1, a.model, key, a.mock, g) for f0, f1, g in todo]
            for fut in as_completed(futs):
                rec = fut.result(); lf.write(json.dumps(rec, separators=(",", ":")) + "\n"); lf.flush()
                if "error" in rec: err += 1; print(rec["frame_a"], rec["error"], file=sys.stderr)
                else: ok += 1; tok += (rec.get("usage") or {}).get("input_tokens") or 0
        print(f"  done: {ok} ok, {err} errors, {tok} tokens (~{tok/1e6*USD_PER_MTOK:.4f} USD)")


# ----------------------------------------------------------------------------- report
def stage_report(a):
    import pandas as pd
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    out = Path(a.out); summary = {}
    wins = windows_of(out)
    fig, axes = plt.subplots(len(wins), 1, figsize=(11, 4.2 * len(wins)), squeeze=False)
    for ax, wdir in zip(axes[:, 0], wins):
        recs = [json.loads(l) for l in (wdir / "speed_ledger.jsonl").read_text().splitlines() if l.strip()] if (wdir / "speed_ledger.jsonl").exists() else []
        recs = [r for r in recs if "answers" in r and r["prompt"]["questions_version"] == PROMPT_VERSION]
        rows = []
        for r in recs:
            an = r["answers"]; p = an["speed_bin"]["probabilities"]; e_speed = sum(BIN_MID[k] * v for k, v in p.items())
            da, db, dn = (an[k].get("box") or {} for k in ("dash_a", "dash_b", "next_dash_a"))
            ca, cb, cn = (an[k].get("confidence", 0) for k in ("dash_a", "dash_b", "next_dash_a"))
            v_len = v_pitch = None
            if da and db and an["dash_visible"]["noul"] > 0.5 and min(ca, cb) >= a.box_conf:
                ya, yb = (da["top"] + da["bottom"]) / 2, (db["top"] + db["bottom"]) / 2
                disp = yb - ya; len_px = da["bottom"] - da["top"]
                if disp > 0 and len_px > 0.004:
                    v_len = disp / r["dt_s"] * (a.dash_m / len_px) * 3.6
                if dn and cn >= a.box_conf and disp > 0:
                    yn = (dn["top"] + dn["bottom"]) / 2; pitch_px = ya - yn   # next dash is further away = higher in the image
                    if pitch_px > 0.01:
                        v_pitch = disp / r["dt_s"] * (a.pitch_m / pitch_px) * 3.6
            rows.append({"t_s": r["t_s"], "gap": r["gap"], "dt_s": r["dt_s"], "speed_typed": e_speed, "speed_conf": an["speed_conf"]["score"],
                         "p_moving": an["moving"]["noul"], "p_dash": an["dash_visible"]["noul"], "dash_conf": min(ca, cb),
                         "speed_dash_len": v_len, "speed_dash_pitch": v_pitch, "input_tokens": (r.get("usage") or {}).get("input_tokens"), "elapsed_ms": int(r["elapsed_s"] * 1000)})
        df = pd.DataFrame(rows).sort_values(["gap", "t_s"]) if rows else pd.DataFrame()
        flow = pd.read_csv(wdir / "speed_flow.csv") if (wdir / "speed_flow.csv").exists() else None
        k = None
        if flow is not None and len(df):
            ref = df[df.gap == df.gap.min()].sort_values("t_s")
            m = pd.merge_asof(ref, flow[["t_s", "flow_px_s", "tracked"]].sort_values("t_s"), on="t_s", direction="nearest", tolerance=0.05)
            cal = m[(m.p_moving > .7) & (m.speed_conf >= 1.0) & (m.flow_px_s > 0)]
            if len(cal) >= 10:
                k = float((cal.speed_typed * cal.flow_px_s).sum() / (cal.flow_px_s ** 2).sum())
                flow["speed_flow_cal"] = flow.flow_px_s * k
        if len(df): df.to_csv(wdir / "speed.csv", index=False)
        sm = lambda s, w: s.rolling(w, center=True, min_periods=1).median()
        for gap, g in (df.groupby("gap") if len(df) else []):
            ax.plot(g.t_s, sm(g.speed_typed, max(1, int(15 / gap))), lw=1.5, label=f"typed, dt={gap/FPS:.3f} s")
            if g.speed_dash_len.notna().any(): ax.plot(g.t_s, g.speed_dash_len, "^", ms=4, alpha=.6, label=f"dash length ruler, dt={gap/FPS:.3f} s")
            if g.speed_dash_pitch.notna().any(): ax.plot(g.t_s, g.speed_dash_pitch, "v", ms=4, alpha=.6, label=f"dash pitch ruler, dt={gap/FPS:.3f} s")
        if flow is not None and k:
            ax.plot(flow.t_s, sm(flow.speed_flow_cal, 15), "b-", lw=1.2, alpha=.8, label=f"LK flow, calibrated k={k:.3f}")
        ax.set_ylim(0, 140); ax.set_ylabel("speed (km/h)"); ax.set_title(wdir.name, fontsize=10); ax.legend(fontsize=7, frameon=False, ncol=2); ax.grid(alpha=.3)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        ws = {"pairs": int(len(df)), "tokens": int(df.input_tokens.fillna(0).sum()) if len(df) else 0, "flow_k": k,
              "flow_tracked_median": float(flow.tracked.median()) if flow is not None else None}
        for gap, g in (df.groupby("gap") if len(df) else []):
            ws[f"gap{gap}"] = {"n": int(len(g)), "typed_mean": round(float(g.speed_typed.mean()), 1), "typed_sd": round(float(g.speed_typed.std()), 1),
                               "dash_len_n": int(g.speed_dash_len.notna().sum()), "dash_len_median": round(float(g.speed_dash_len.median()), 1) if g.speed_dash_len.notna().any() else None,
                               "dash_pitch_n": int(g.speed_dash_pitch.notna().sum()), "dash_pitch_median": round(float(g.speed_dash_pitch.median()), 1) if g.speed_dash_pitch.notna().any() else None,
                               "dash_conf_median": round(float(g.dash_conf.median()), 2)}
            if flow is not None:
                m = pd.merge_asof(g.sort_values("t_s"), flow[["t_s", "flow_px_s"]].sort_values("t_s"), on="t_s", direction="nearest", tolerance=0.05).dropna(subset=["flow_px_s"])
                ws[f"gap{gap}"]["typed_vs_flow_corr"] = round(float(m[["speed_typed", "flow_px_s"]].corr().iloc[0, 1]), 3) if len(m) > 5 else None
        summary[wdir.name] = ws
    axes[-1, 0].set_xlabel("time in clip (s)"); fig.tight_layout(); fig.savefig(out / "speed_timeline.png", dpi=120)
    (out / "speed_summary.json").write_text(json.dumps(summary, indent=2)); print(json.dumps(summary, indent=2))
    print(f"\n{out/'speed_timeline.png'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["extract", "flow", "ask", "report"]); ap.add_argument("--out", required=True)
    ap.add_argument("--video"); ap.add_argument("--windows", nargs="+", default=["highway:0:20", "parking:60:70"], help="name:start_s:end_s")
    ap.add_argument("--transpose", type=int, default=0)
    ap.add_argument("--roi-top", type=float, default=0.50); ap.add_argument("--roi-bottom", type=float, default=0.80)
    ap.add_argument("--model", default="jev-1.14.0"); ap.add_argument("--gaps", nargs="+", type=int, default=[1, 2, 6], help="frames between the pair at 30 fps")
    ap.add_argument("--every", type=int, default=0, help="sample a pair every N frames (default: pairs do not overlap)")
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--max-calls", type=int, default=3000); ap.add_argument("--mock", action="store_true")
    ap.add_argument("--dash-m", type=float, default=3.0); ap.add_argument("--pitch-m", type=float, default=12.0); ap.add_argument("--box-conf", type=float, default=0.4)
    a = ap.parse_args()
    if a.stage == "extract" and not a.video: sys.exit("extract needs --video")
    {"extract": stage_extract, "flow": stage_flow, "ask": stage_ask, "report": stage_report}[a.stage](a)


if __name__ == "__main__":
    main()
