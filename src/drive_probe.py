#!/usr/bin/env python3
"""
drive_probe.py (v4: yas2 tour, direction signs + OCR, subtitle mask) -- label a dashcam drive with Jev typed questions, frame by frame.

  extract : video -> frames at N fps (default 5), rotated upright, long side <= 1568 px, baseline JPEG
  ask     : one System One request per frame (all questions at once, incl. Box localisation),
            parallel workers, append-only ledger with the FULL prompt (state + questions), the image
            hash, model reported, latency and token usage
  report  : answers.csv (one row per frame), timeline.png, annotated/ frames with boxes drawn,
            detections.csv (sign/landmark events), summary.json (tokens, cost, latency, consistency)
  prompts : print the question set and its hash (what exactly is sent)

Usage
  export TYPESAFE_API_KEY=...
  python3 drive_probe.py extract --video yas.mp4 --out run5 --fps 5
  python3 drive_probe.py ask     --out run5 --model jev-1.14.0 --workers 8 --max-calls 500
  python3 drive_probe.py report  --out run5
  python3 drive_probe.py ask     --out run5 --mock      # fabricated answers, to test the report offline

Files in --out: frames/*.jpg, frames.csv, prompts.json, ledger.jsonl, answers.csv, detections.csv,
                timeline.png, annotated/*.jpg, summary.json
"""
from __future__ import annotations

import argparse, base64, csv, hashlib, json, os, random, subprocess, sys, time, uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

JEV_URL = os.environ.get("TYPESAFE_BASE_URL", "https://api.typesafe.ai") + "/v1/systemone"
USD_PER_MTOK = 0.042
SPEEDS = ["10", "20", "30", "40", "60", "80", "100", "120", "140"]   # 10-30 added after drive C (car parks)
LANES = ["1", "2", "3", "4+"]

# ----------------------------------------------------------------------------- the question set
# `frame` is the image reference in the state. Every question is answered in one request.
QUESTIONS = {
    # --- road and lanes
    "road_type": {"type": "choice", "instructions": "What kind of road is the camera on in `frame`?",
                  "criteria": {"motorway": "Multi-lane highway with a median or barrier and no junctions.",
                               "arterial": "Urban main road with junctions, signals or roundabouts.",
                               "service": "Access or service road to a mall, car park or building.",
                               "parking": "Inside a car park, parking aisle or under a parking shade.",
                               "ramp": "A slip road, on-ramp or off-ramp between a highway and another road."}},
    "lanes_dir": {"type": "choice",
                  "instructions": "How many marked lanes go in the camera's direction of travel in `frame`? "
                                  "Do not count the opposite carriageway, turn pockets, bus lanes or the shoulder.",
                  "criteria": {"1": "One lane.", "2": "Two lanes.", "3": "Three lanes.", "4+": "Four or more lanes."}},
    "divided": {"type": "noul", "instructions": "Is the carriageway in `frame` physically divided from oncoming traffic (median, barrier, separate roadway)?"},
    "lane_change_ok": {"type": "noul", "instructions": "Are the lane markings next to the camera's lane in `frame` dashed (lane change allowed)?"},
    "surface": {"type": "score", "instructions": "How good is the road surface in `frame`?",
                "criteria": ["Damaged, potholed or unpaved.", "Worn but drivable.", "Smooth asphalt in good condition."]},
    # --- speed limit
    "speed_limit": {"type": "choice",
                    "instructions": "What speed limit (km/h) applies to the road the camera is driving on in `frame`? Use a sign if one is visible; otherwise the road type.",
                    "criteria": {s: f"{s} km/h." for s in SPEEDS}},
    "speed_sign_visible": {"type": "noul", "instructions": "Is a circular speed-limit sign with a number readable in `frame`?"},
    "speed_sign_box": {"type": "box", "instructions": "The circular speed-limit sign in `frame`."},
    # --- other signs (one noul each so several can be true in one frame)
    "sign_main": {"type": "choice", "instructions": "What is the most prominent traffic sign in `frame`?",
                  "criteria": {"speed_limit": "Circular sign with a number.", "give_way": "Inverted white triangle with red border.",
                               "stop": "Red octagon.", "no_entry": "Red circle with a white bar.", "warning": "Upright triangle with a symbol.",
                               "direction": "Rectangular green or blue sign with place names or arrows.",
                               "parking": "Blue square with a P.", "pedestrian_crossing": "Blue square or triangle with a walking figure.",
                               "no_stopping": "Red circle with a diagonal cross or bar on blue: no stopping or no parking.",
                               "none": "No traffic sign visible."}},
    "sign_main_box": {"type": "box", "instructions": "The most prominent traffic sign in `frame`."},
    "has_give_way": {"type": "noul", "instructions": "Is there a give-way (inverted triangle) sign in `frame`?"},
    "has_stop": {"type": "noul", "instructions": "Is there a stop sign in `frame`?"},
    "has_direction_sign": {"type": "noul", "instructions": "Is there a green or blue direction sign with place names or arrows in `frame`?"},
    "has_warning_sign": {"type": "noul", "instructions": "Is there an upright triangular warning sign in `frame`?"},
    "has_parking_sign": {"type": "noul", "instructions": "Is there a parking (P) sign in `frame`?"},
    "has_no_stopping": {"type": "noul", "instructions": "Is there a no-stopping or no-parking sign (red circle on blue with a cross or bar) in `frame`?"},
    "has_speed_camera": {"type": "noul", "instructions": "Is there a speed camera in `frame`?",
                         "criteria": {"true": "A dark rectangular radar pillar at the roadside (Abu Dhabi style), a camera box on a pole or gantry, or a sign warning of a speed camera.",
                                      "false": "No camera: gantries, lamp posts, signs without a camera symbol, CCTV at a car park do not count."}},
    "sign_colour": {"type": "choice", "instructions": "What colour is the most prominent direction sign in `frame`?",
                    "criteria": {"blue": "Blue background (regular direction sign).", "green": "Green background (highway direction sign).",
                                 "brown": "Brown background (tourist destinations).", "white": "White background.", "none": "No direction sign."}},
    "dest_abu_dhabi": {"type": "noul", "instructions": "Does a direction sign in `frame` name Abu Dhabi?"},
    "dest_dubai": {"type": "noul", "instructions": "Does a direction sign in `frame` name Dubai?"},
    "dest_airport": {"type": "noul", "instructions": "Does a direction sign in `frame` name the Airport (or show an aircraft symbol)?"},
    "dest_yas_mall": {"type": "noul", "instructions": "Does a direction sign in `frame` name Yas Mall?"},
    "dest_ferrari_world": {"type": "noul", "instructions": "Does a direction sign in `frame` name Ferrari World?"},
    "dest_warner_bros": {"type": "noul", "instructions": "Does a direction sign in `frame` name Warner Bros. World?"},
    "dest_yas_waterworld": {"type": "noul", "instructions": "Does a direction sign in `frame` name Yas Waterworld?"},
    "dest_clymb": {"type": "noul", "instructions": "Does a direction sign in `frame` name CLYMB?"},
    "dest_yas_marina": {"type": "noul", "instructions": "Does a direction sign in `frame` name Yas Marina or Yas Marina Circuit?"},
    "dest_etihad_arena": {"type": "noul", "instructions": "Does a direction sign in `frame` name Etihad Arena?"},
    "dest_seaworld": {"type": "noul", "instructions": "Does a direction sign in `frame` name SeaWorld?"},
    "dest_saadiyat": {"type": "noul", "instructions": "Does a direction sign in `frame` name Saadiyat?"},
    "direction_sign_box": {"type": "box", "instructions": "The most prominent direction sign (place names or arrows) in `frame`."},
    "roundabout": {"type": "noul", "instructions": "Is there a roundabout ahead in `frame` (circular island or a roundabout sign)?"},
    "ped_crossing": {"type": "noul", "instructions": "Is there a zebra pedestrian crossing on the road ahead in `frame`?"},
    "traffic_light": {"type": "choice", "instructions": "What is the state of the traffic light facing the camera in `frame`?",
                      "criteria": {"none": "No traffic light facing the camera.", "red": "Red.", "amber": "Amber.", "green": "Green."}},
    # --- traffic and obstacles
    "traffic_density": {"type": "score", "instructions": "How dense is the traffic ahead of the camera in `frame`?",
                        "criteria": ["No vehicles ahead.", "A few vehicles, free flow.", "Many vehicles, slowed.", "Queued or stopped traffic."]},
    "vehicle_ahead": {"type": "noul", "instructions": "Is there a vehicle in the camera's own lane within about 50 m in `frame`?"},
    "vehicle_ahead_box": {"type": "box", "instructions": "The nearest vehicle in the camera's own lane in `frame`."},
    "pedestrians": {"type": "noul", "instructions": "Are there pedestrians on or next to the road in `frame`?"},
    "works_or_cones": {"type": "noul", "instructions": "Are there road works, cones or a closed lane in `frame`?",
                       "criteria": {"true": "Temporary cones, barriers or signs that close or narrow a lane.",
                                    "false": "Permanent bollards, kerbs, parking barriers and fences do not count."}},
    # --- conditions
    "daylight": {"type": "choice", "instructions": "What is the light in `frame`?",
                 "criteria": {"day": "Daylight.", "dusk": "Dawn or dusk.", "night": "Night."}},
    "weather": {"type": "choice", "instructions": "What is the weather in `frame`?",
                "criteria": {"clear": "Clear sky.", "hazy": "Haze or dust, washed-out sky.", "overcast": "Clouds.", "rain": "Rain or wet road."}},
    "visibility": {"type": "score", "instructions": "How far can the road ahead be seen in `frame`?",
                   "criteria": ["Under 50 m.", "50 to 200 m.", "Beyond 200 m."]},
    # --- location (Yas Island)
    "landmark": {"type": "choice", "instructions": "Which Yas Island landmark, if any, is visible in `frame`?",
                 "criteria": {"yas_mall": "Yas Mall: large grey and white striped facade, parking shades, a round multicolour logo.",
                              "ferrari_world": "Ferrari World: huge red curved roof.",
                              "warner_bros": "Warner Bros. World: dark box-shaped building with the WB shield.",
                              "yas_marina_circuit": "Yas Marina Circuit: grandstands, pit buildings, the Yas Hotel with its LED shell.",
                              "etihad_arena": "Etihad Arena: large white curved arena by the water.",
                              "seaworld": "SeaWorld: wave-shaped dome.",
                              "yas_links": "Golf course.",
                              "none": "No landmark visible."}},
    "yas_mall_text": {"type": "noul", "instructions": "Is the text or logo 'Yas Mall' readable in `frame`?"},
    "environment": {"type": "choice", "instructions": "What surrounds the road in `frame`?",
                    "criteria": {"open_highway": "Open land, highway, few buildings.", "commercial": "Large commercial buildings or a mall.",
                                 "residential": "Houses or apartment blocks.", "parking": "Car park.", "waterfront": "Water or marina visible."}},
    "landmark_box": {"type": "box", "instructions": "The most prominent building or landmark in `frame`."},
}
PROMPT_VERSION = hashlib.sha256(json.dumps(QUESTIONS, sort_keys=True).encode()).hexdigest()[:12]
BOXES = [k for k, q in QUESTIONS.items() if q["type"] == "box"]
BOX_GATE = {"speed_sign_box": "speed_sign_visible", "sign_main_box": None, "vehicle_ahead_box": "vehicle_ahead", "landmark_box": None,
            "direction_sign_box": "has_direction_sign"}
DESTS = [k for k in QUESTIONS if k.startswith("dest_")]


# ----------------------------------------------------------------------------- extract
def stage_extract(a):
    out = Path(a.out); (out / "frames").mkdir(parents=True, exist_ok=True)
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=width,height,r_frame_rate,duration:stream_side_data=rotation",
                            "-of", "json", a.video], capture_output=True, text=True, check=True).stdout
    info = json.loads(probe)["streams"][0]
    dur = float(info.get("duration") or subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                                        "-of", "csv=p=0", a.video], capture_output=True, text=True).stdout)
    scale = "scale='if(gt(iw,ih),min(1568,iw),-2)':'if(gt(iw,ih),-2,min(1568,ih))'"
    mask = ""
    if a.mask_bottom > 0:
        mask += f",drawbox=x=0:y=ih*(1-{a.mask_bottom}):w=iw:h=ih*{a.mask_bottom}:color=black@1:t=fill"
    if a.mask_corner > 0:
        mask += f",drawbox=x=iw*(1-{a.mask_corner}):y=0:w=iw*{a.mask_corner}:h=ih*0.07:color=black@1:t=fill"
    vf = f"fps={a.fps},{scale}{mask}" if not a.transpose else f"transpose={a.transpose},fps={a.fps},{scale}{mask}"
    cut = (["-ss", str(a.start)] if a.start else []) + (["-t", str(a.duration)] if a.duration else [])
    subprocess.run(["ffmpeg", "-v", "error", "-y"] + cut + ["-i", a.video, "-vf", vf, "-q:v", "2",
                    str(out / "frames" / "t_%05d.jpg")], check=True)
    frames = sorted((out / "frames").glob("t_*.jpg"))
    with (out / "frames.csv").open("w", newline="") as f:
        w = csv.writer(f); w.writerow(["frame", "t_s", "path"])
        for i, p in enumerate(frames):
            w.writerow([p.stem, round(a.start + i / a.fps, 3), str(p)])
    (out / "video_info.json").write_text(json.dumps({"video": a.video, "fps_extracted": a.fps, "duration_s": dur, "stream": info}, indent=2))
    print(f"{len(frames)} frames at {a.fps} fps from {dur:.1f} s ({info.get('width')}x{info.get('height')}, rotation {info.get('side_data_list', [{}])[0].get('rotation') if info.get('side_data_list') else 'none'})")


# ----------------------------------------------------------------------------- ask
def mock_answers(rng: random.Random) -> dict:
    ans = {}
    for k, q in QUESTIONS.items():
        if q["type"] == "noul":
            ans[k] = {"type": "noul", "noul": round(rng.random(), 3)}
        elif q["type"] == "choice":
            opts = list(q["criteria"]); p = np.array([rng.random() for _ in opts]) ** 3; p /= p.sum()
            ans[k] = {"type": "choice", "choice": opts[int(p.argmax())], "probabilities": {o: round(float(v), 3) for o, v in zip(opts, p)}, "confidence": float(p.max())}
        elif q["type"] == "score":
            n = len(q["criteria"]); p = np.array([rng.random() for _ in range(n)]); p /= p.sum()
            ans[k] = {"type": "score", "score": float((p * np.arange(n)).sum()), "probabilities": [round(float(v), 3) for v in p], "legend": q["criteria"]}
        else:
            t, l = rng.random() * .6, rng.random() * .6
            ans[k] = {"type": "box", "box": {"top": t, "left": l, "bottom": t + .2, "right": l + .2}, "confidence": round(rng.random(), 3)}
    return ans


def one_call(path: Path, model: str, key: str, mock: bool, rng_seed: int) -> dict:
    import requests
    data = path.read_bytes(); sha = hashlib.sha256(data).hexdigest()
    ref = str(uuid.uuid4())
    body = {"model": model, "state": {"frame": ref},
            "assets": {ref: {"type": "image", "format": "jpg", "data_base64": base64.b64encode(data).decode()}},
            "questions": QUESTIONS}
    prompt_record = {"model": model, "state": {"frame": f"<image sha256:{sha[:16]}>"}, "questions_version": PROMPT_VERSION,
                     "n_questions": len(QUESTIONS), "image_bytes": len(data)}
    t0 = time.perf_counter()
    if mock:
        time.sleep(0.01); d = {"model": model, "answers": mock_answers(random.Random(rng_seed)), "usage": {"input_tokens": 3000}}
        status = 200
    else:
        r = requests.post(JEV_URL, json=body, timeout=120,
                          headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "TypeSafe-Danger-Zone-Images": "true"})
        status = r.status_code
        if status != 200:
            return {"frame": path.stem, "error": f"HTTP {status}: {r.text[:300]}", "elapsed_s": time.perf_counter() - t0}
        d = r.json()
    el = time.perf_counter() - t0
    return {"frame": path.stem, "img_sha": sha, "model": model, "model_reported": d.get("model"), "status": status,
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "elapsed_s": round(el, 3),
            "usage": d.get("usage"), "prompt": prompt_record, "answers": d["answers"]}


def stage_ask(a):
    out = Path(a.out)
    frames = list(csv.DictReader((out / "frames.csv").open()))
    (out / "prompts.json").write_text(json.dumps({"version": PROMPT_VERSION, "model": a.model, "questions": QUESTIONS}, indent=2))
    ledger_path = out / "ledger.jsonl"
    done = {}
    if ledger_path.exists():
        for line in ledger_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if "answers" in r and r.get("prompt", {}).get("questions_version") == PROMPT_VERSION and r.get("model") == a.model:
                    done[r["frame"]] = r
    key = os.environ.get("TYPESAFE_API_KEY")
    if not a.mock and not key:
        sys.exit("set TYPESAFE_API_KEY or use --mock")
    todo = [f for f in frames if f["frame"] not in done][: a.max_calls]
    print(f"{len(frames)} frames, {len(done)} already in ledger for this prompt version, asking {len(todo)} "
          f"({len(QUESTIONS)} questions incl. {len(BOXES)} boxes per frame)")
    n_ok = n_err = 0; tok = 0
    with ledger_path.open("a") as lf, ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(one_call, Path(f["path"]), a.model, key, a.mock, i): f for i, f in enumerate(todo)}
        for fut in as_completed(futs):
            rec = fut.result()
            lf.write(json.dumps(rec, separators=(",", ":")) + "\n"); lf.flush()
            if "error" in rec:
                n_err += 1; print(rec["frame"], rec["error"], file=sys.stderr)
            else:
                n_ok += 1; tok += (rec.get("usage") or {}).get("input_tokens") or 0
    print(f"done: {n_ok} ok, {n_err} errors, {tok} input tokens (~{tok/1e6*USD_PER_MTOK:.4f} USD)")


# ----------------------------------------------------------------------------- report
def load_ledger(out: Path, model: str | None):
    recs = {}
    for line in (out / "ledger.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if "answers" not in r or r.get("prompt", {}).get("questions_version") != PROMPT_VERSION:
            continue
        if model and r.get("model") != model:
            continue
        recs[r["frame"]] = r  # last wins
    return recs


def flat_row(frame: str, t: float, r: dict) -> dict:
    a = r["answers"]
    row = {"frame": frame, "t_s": t, "elapsed_ms": int(r["elapsed_s"] * 1000), "input_tokens": (r.get("usage") or {}).get("input_tokens")}
    for k, q in QUESTIONS.items():
        ans = a.get(k)
        if not ans:
            continue
        if q["type"] == "noul":
            row[f"p_{k}"] = ans["noul"]
        elif q["type"] == "choice":
            row[k] = ans["choice"]; row[f"conf_{k}"] = max(ans["probabilities"].values())
            for o, p in ans["probabilities"].items():
                row[f"p_{k}_{o}"] = p
        elif q["type"] == "score":
            row[k] = ans["score"]
        else:
            b = ans.get("box") or {}
            row[f"{k}_conf"] = ans.get("confidence")
            for e in ("top", "left", "bottom", "right"):
                row[f"{k}_{e}"] = b.get(e)
    return row


def stage_report(a):
    import pandas as pd
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from PIL import Image, ImageDraw
    out = Path(a.out)
    frames = {f["frame"]: f for f in csv.DictReader((out / "frames.csv").open())}
    recs = load_ledger(out, a.model if a.model != "any" else None)
    rows = [flat_row(fr, float(frames[fr]["t_s"]), recs[fr]) for fr in sorted(recs) if fr in frames]
    df = pd.DataFrame(rows).sort_values("t_s").reset_index(drop=True); df.to_csv(out / "answers.csv", index=False)
    t = df.t_s.values
    # temporal smoothing (v3): rolling mean of probabilities, then argmax; raw values stay in answers.csv
    fps = 1.0 / max(1e-6, float(np.median(np.diff(t)))) if len(t) > 1 else 1.0
    w_fast, w_slow = max(1, int(round(a.smooth_s * fps))), max(1, int(round(2 * a.smooth_s * fps)))
    def smooth(cols, w):
        return df[cols].rolling(w, center=True, min_periods=1).mean()
    for k, q in QUESTIONS.items():
        if q["type"] == "noul":
            df[f"ps_{k}"] = smooth([f"p_{k}"], w_fast)[f"p_{k}"]
        elif q["type"] == "choice":
            cols = [f"p_{k}_{o}" for o in q["criteria"]]
            s = smooth(cols, w_slow if k in ("road_type", "environment", "landmark") else w_fast)
            df[f"{k}_s"] = [list(q["criteria"])[i] for i in s.values.argmax(1)]
            for c in cols: df[f"s{c}"] = s[c]
        elif q["type"] == "score":
            df[f"{k}_s"] = smooth([k], w_fast)[k]
    df.to_csv(out / "answers_smoothed.csv", index=False)

    # ---- expected values and consistency
    E_speed = sum(df[f"p_speed_limit_{s}"] * float(s) for s in SPEEDS)
    E_lanes = sum(df[f"p_lanes_dir_{l}"] * v for l, v in zip(LANES, [1, 2, 3, 4]))
    lane_arg = df.lanes_dir_s.values
    flips_raw = int((df.lanes_dir.values[1:] != df.lanes_dir.values[:-1]).sum())
    flips = int((lane_arg[1:] != lane_arg[:-1]).sum())
    road_runs = []
    for v in df.road_type_s.values:
        if not road_runs or road_runs[-1][0] != v: road_runs.append([v, 1])
        else: road_runs[-1][1] += 1

    # ---- detections: events where a noul exceeds 0.5 for >= 2 consecutive frames
    det = []
    for k in [c for c in df.columns if c.startswith("ps_has_") or c.startswith("ps_dest_") or c in ("ps_speed_sign_visible", "ps_yas_mall_text", "ps_works_or_cones", "ps_pedestrians", "ps_roundabout", "ps_ped_crossing")]:
        on = (df[k] > 0.5).values; i = 0
        while i < len(on):
            if on[i]:
                j = i
                while j + 1 < len(on) and on[j + 1]: j += 1
                if j - i + 1 >= a.min_frames:
                    det.append({"event": k[3:], "t_start": t[i], "t_end": t[j], "frames": j - i + 1, "p_max": float(df[k].values[i:j + 1].max())})
                i = j + 1
            else:
                i += 1
    for k in [x for x in ("landmark", "sign_main", "traffic_light") if x in QUESTIONS]:
        vals = df[f"{k}_s"].values; i = 0
        while i < len(vals):
            if vals[i] != "none":
                j = i
                while j + 1 < len(vals) and vals[j + 1] == vals[i]: j += 1
                if j - i + 1 >= a.min_frames:
                    det.append({"event": f"{k}={vals[i]}", "t_start": t[i], "t_end": t[j], "frames": j - i + 1, "p_max": float(df[f"conf_{k}"].values[i:j + 1].max())})
                i = j + 1
            else:
                i += 1
    pd.DataFrame(det).sort_values("t_start").to_csv(out / "detections.csv", index=False)

    # ---- annotated frames: draw boxes whose confidence (and gating noul) pass the threshold
    (out / "annotated").mkdir(exist_ok=True); n_ann = 0
    colors = {"speed_sign_box": "red", "sign_main_box": "orange", "vehicle_ahead_box": "cyan", "landmark_box": "lime", "direction_sign_box": "yellow"}
    for _, r in df.iterrows():
        draws = []
        for b in BOXES:
            conf = r.get(f"{b}_conf"); gate = BOX_GATE.get(b)
            if conf is None or conf < a.box_conf: continue
            if gate and r.get(f"p_{gate}", 0) < 0.5: continue
            if b == "sign_main_box" and r.get("sign_main") == "none": continue
            if b == "landmark_box" and r.get("landmark") == "none": continue
            draws.append((b, conf))
        if not draws: continue
        im = Image.open(frames[r.frame]["path"]).convert("RGB"); W, H = im.size; d = ImageDraw.Draw(im)
        for b, conf in draws:
            x0, y0, x1, y1 = r[f"{b}_left"] * W, r[f"{b}_top"] * H, r[f"{b}_right"] * W, r[f"{b}_bottom"] * H
            d.rectangle([x0, y0, x1, y1], outline=colors[b], width=3)
            lbl = {"speed_sign_box": f"speed {r.get('speed_limit')}", "sign_main_box": r.get("sign_main"), "vehicle_ahead_box": "vehicle", "landmark_box": r.get("landmark"),
                   "direction_sign_box": "dir " + ",".join(d[5:] for d in DESTS if r.get(f"p_{d}", 0) > 0.5)}[b]
            d.text((x0 + 3, max(0, y0 - 12)), f"{lbl} {conf:.2f}", fill=colors[b])
        im.save(out / "annotated" / f"{r.frame}.jpg", quality=88); n_ann += 1

    # ---- timeline figure
    fig, ax = plt.subplots(6, 1, figsize=(11, 12), sharex=True)
    ax[0].plot(t, E_speed, "k-", lw=1.4); ax[0].set_ylabel("E[speed limit]\n(km/h)"); ax[0].set_ylim(30, 130)
    ax[1].stackplot(t, [df[f"sp_lanes_dir_{l}"] for l in LANES], labels=LANES, colors=["#cfd8dc", "#90a4ae", "#546e7a", "#263238"]); ax[1].set_ylabel("p(lanes)"); ax[1].legend(ncol=4, fontsize=8, loc="upper right", frameon=False)
    rt = list(QUESTIONS["road_type"]["criteria"]); ax[2].stackplot(t, [df[f"sp_road_type_{o}"] for o in rt], labels=rt); ax[2].set_ylabel("p(road type)"); ax[2].legend(ncol=5, fontsize=7, loc="upper right", frameon=False)
    ax[3].plot(t, df.p_divided, "g-", label="divided"); ax[3].plot(t, df.traffic_density / 3, "b-", label="traffic density /3"); ax[3].plot(t, df.p_vehicle_ahead, "c-", lw=.8, label="vehicle ahead"); ax[3].set_ylim(0, 1); ax[3].legend(ncol=3, fontsize=8, frameon=False); ax[3].set_ylabel("p")
    sig = ["ps_speed_sign_visible", "ps_has_give_way", "ps_has_direction_sign", "ps_has_warning_sign", "ps_has_parking_sign", "ps_has_no_stopping"]
    for s in sig:
        ax[4].plot(t, df[s], lw=1, label=s[3:].replace("has_", ""))
    ax[4].set_ylim(0, 1); ax[4].legend(ncol=6, fontsize=7, frameon=False); ax[4].set_ylabel("p(sign)")
    lk = "landmark" if "landmark" in QUESTIONS else "environment"
    lm = list(QUESTIONS[lk]["criteria"]); ax[5].stackplot(t, [df[f"sp_{lk}_{o}"] for o in lm], labels=lm); ax[5].set_ylabel(f"p({lk})"); ax[5].legend(ncol=4, fontsize=7, loc="upper left", frameon=False); ax[5].set_xlabel("time in clip (s)")
    for x in ax:
        x.grid(alpha=.25)
        for s in ("top", "right"): x.spines[s].set_visible(False)
    fig.suptitle(f"{len(df)} frames, {a.model}, prompt {PROMPT_VERSION}", fontsize=10); fig.tight_layout(); fig.savefig(out / "timeline.png", dpi=120)

    # ---- summary
    tok = int(df.input_tokens.fillna(0).sum())
    summary = {"frames": int(len(df)), "model": a.model, "prompt_version": PROMPT_VERSION, "questions": len(QUESTIONS), "boxes": len(BOXES),
               "input_tokens_total": tok, "input_tokens_per_frame": round(tok / max(1, len(df))), "est_cost_usd": round(tok / 1e6 * USD_PER_MTOK, 4),
               "latency_ms_median": float(df.elapsed_ms.median()), "latency_ms_p95": float(df.elapsed_ms.quantile(.95)),
               "smoothing_s": a.smooth_s, "lane_argmax_flips_raw": flips_raw, "lane_argmax_flips_smoothed": flips,
               "lane_flips_per_min_smoothed": round(flips / max(1e-9, (t[-1] - t[0]) / 60), 2),
               "road_type_runs": [[v, n] for v, n in road_runs], "detections": len(det), "annotated_frames": n_ann,
               "speed_sign_frames_p>0.5": int((df.p_speed_sign_visible > 0.5).sum()),
               "mean_p": {k: round(float(df[k].mean()), 3) for k in df.columns if k.startswith("p_has_") or k in ("p_divided", "p_speed_sign_visible", "p_pedestrians", "p_works_or_cones")}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2)); print(json.dumps(summary, indent=2))
    print(f"\n{out/'answers.csv'}  {out/'detections.csv'}  {out/'timeline.png'}  {out/'annotated'}/ ({n_ann} frames)")


# ----------------------------------------------------------------------------- ocr (local, free)
def make_ocr(engine: str, lang: str):
    """Return read(PIL grayscale image) -> text, for one of: rapidocr (pip, onnx, no system package),
    easyocr (pip, uses torch on mps/cuda, has Arabic), tesseract (needs the tesseract binary)."""
    if engine == "rapidocr":
        try:
            from rapidocr_onnxruntime import RapidOCR
        except ImportError:
            sys.exit("pip install rapidocr-onnxruntime")
        eng = RapidOCR()
        def read(im):
            res, _ = eng(np.array(im.convert("RGB")))
            return " | ".join(r[1] for r in (res or []))
        return read
    if engine == "easyocr":
        try:
            import easyocr
        except ImportError:
            sys.exit("pip install easyocr")
        langs = [l.strip() for l in lang.replace("eng", "en").replace("ara", "ar").split(",")]
        rd = easyocr.Reader(langs, gpu=True, verbose=False)
        def read(im):
            return " | ".join(r[1] for r in rd.readtext(np.array(im.convert("RGB"))))
        return read
    try:
        import pytesseract
    except ImportError:
        sys.exit("pip install pytesseract and the tesseract binary, or use --ocr-engine rapidocr")
    def read(im):
        return pytesseract.image_to_string(im, lang=lang, config="--psm 6").strip().replace("\n", " | ")
    return read


def stage_ocr(a):
    """Crop the direction-sign and speed-sign boxes of confident frames, upscale, run tesseract; write ocr.csv
    with the text and the agreement with the destination Nouls. Needs: pip install pytesseract; tesseract binary."""
    import pandas as pd
    from PIL import Image, ImageOps
    read = make_ocr(a.ocr_engine, a.ocr_lang)
    out = Path(a.out); df = pd.read_csv(out / "answers.csv"); frames = {f["frame"]: f for f in csv.DictReader((out / "frames.csv").open())}
    (out / "crops").mkdir(exist_ok=True); rows = []
    keys = {"direction_sign_box": "has_direction_sign", "speed_sign_box": "speed_sign_visible", "sign_main_box": None}
    for _, r in df.iterrows():
        for b, gate in keys.items():
            if pd.isna(r.get(f"{b}_conf")) or r[f"{b}_conf"] < a.ocr_conf: continue
            if gate and r.get(f"p_{gate}", 0) < 0.5: continue
            im = Image.open(frames[r.frame]["path"]).convert("L"); W, H = im.size
            x0, y0, x1, y1 = r[f"{b}_left"] * W, r[f"{b}_top"] * H, r[f"{b}_right"] * W, r[f"{b}_bottom"] * H
            mx, my = 0.08 * (x1 - x0) + 2, 0.08 * (y1 - y0) + 2
            crop = im.crop((max(0, x0 - mx), max(0, y0 - my), min(W, x1 + mx), min(H, y1 + my)))
            if crop.size[0] < 8 or crop.size[1] < 8: continue
            crop = ImageOps.autocontrast(crop.resize((crop.size[0] * 3, crop.size[1] * 3), Image.LANCZOS))
            cp = out / "crops" / f"{r.frame}_{b}.png"; crop.save(cp)
            txt = read(crop)
            low = txt.lower()
            agree = {d: (r.get(f"p_{d}", 0) > 0.5) == (d[5:].replace("_", " ").split()[0] in low) for d in DESTS}
            rows.append({"frame": r.frame, "t_s": r.t_s, "box": b, "conf": r[f"{b}_conf"], "text": txt, "crop": str(cp),
                         "n_dest_noul_true": int(sum(r.get(f"p_{d}", 0) > 0.5 for d in DESTS)), "n_agree": int(sum(agree.values()))})
    pd.DataFrame(rows).to_csv(out / "ocr.csv", index=False)
    print(f"{len(rows)} crops OCR'd -> {out/'ocr.csv'}; non-empty text on {sum(1 for x in rows if x['text'])}")


# ----------------------------------------------------------------------------- main
LOCATION_SPECIFIC = [k for k in QUESTIONS if k.startswith("dest_")] + ["landmark", "yas_mall_text", "landmark_box"]


def select_questions(a):
    """--generic drops the location-specific questions; report/ocr reuse the set recorded in OUT/prompts.json"""
    global QUESTIONS, PROMPT_VERSION, BOXES, DESTS, SPEEDS
    saved = Path(a.out) / "prompts.json" if getattr(a, "out", None) else None
    if a.stage in ("report", "ocr") and saved and saved.exists():
        QUESTIONS = json.loads(saved.read_text())["questions"]
    else:
        if a.generic:
            QUESTIONS = {k: v for k, v in QUESTIONS.items() if k not in LOCATION_SPECIFIC}
        if a.speeds:                                   # e.g. --speeds 10 20 25 30 40 50 60 80 100 120 140
            QUESTIONS = dict(QUESTIONS); q = dict(QUESTIONS["speed_limit"])
            speeds = [x for s in a.speeds for x in str(s).replace(",", " ").split()]   # zsh passes "$S" as one word
            if not all(x.isdigit() for x in speeds): sys.exit(f"--speeds must be numbers, got {speeds}")
            q["criteria"] = {s: f"{s} km/h." for s in speeds}; QUESTIONS["speed_limit"] = q
    SPEEDS = list(QUESTIONS["speed_limit"]["criteria"])
    PROMPT_VERSION = hashlib.sha256(json.dumps(QUESTIONS, sort_keys=True).encode()).hexdigest()[:12]
    BOXES = [k for k, q in QUESTIONS.items() if q["type"] == "box"]
    DESTS = [k for k in QUESTIONS if k.startswith("dest_")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["extract", "ask", "report", "prompts", "ocr"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--video"); ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--start", type=float, default=0.0, help="start offset in seconds (timestamps stay aligned to the full video)")
    ap.add_argument("--duration", type=float, default=0.0, help="seconds to extract (0 = to the end)")
    ap.add_argument("--transpose", type=int, default=0, help="ffmpeg transpose (1 or 2) if the rotation flag is not applied")
    ap.add_argument("--mask-bottom", type=float, default=0.0, help="blank this fraction of the image height at the bottom (burned-in subtitles), e.g. 0.09")
    ap.add_argument("--mask-corner", type=float, default=0.0, help="blank this fraction of the width in the top-right corner (watermark), e.g. 0.18")
    ap.add_argument("--ocr-conf", type=float, default=0.5); ap.add_argument("--ocr-lang", default="eng", help="tesseract: eng, eng+ara; easyocr: en,ar")
    ap.add_argument("--ocr-engine", choices=["rapidocr", "easyocr", "tesseract"], default="rapidocr")
    ap.add_argument("--model", default="jev-1.14.0"); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-calls", type=int, default=2000); ap.add_argument("--mock", action="store_true")
    ap.add_argument("--box-conf", type=float, default=0.5); ap.add_argument("--min-frames", type=int, default=2)
    ap.add_argument("--smooth-s", type=float, default=1.0, help="smoothing window in seconds (road type, environment, landmark use 2x)")
    ap.add_argument("--speeds", nargs="*", help="speed-limit options to offer instead of the default, e.g. 10 20 25 30 40 50 60 80 100 120 140")
    ap.add_argument("--generic", action="store_true", help="ask only the 31 generic questions (drop the 15 Yas destinations and landmarks); "
                    "report and ocr pick the set up from OUT/prompts.json automatically")
    a = ap.parse_args()
    select_questions(a)
    if a.stage == "prompts":
        print(json.dumps({"version": PROMPT_VERSION, "questions": QUESTIONS}, indent=2)); return
    if a.stage == "extract" and not a.video:
        sys.exit("extract needs --video")
    {"extract": stage_extract, "ask": stage_ask, "report": stage_report, "ocr": stage_ocr}[a.stage](a)


if __name__ == "__main__":
    main()
