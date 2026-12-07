#!/usr/bin/env python3
"""
ollama_test.py -- ask a local Ollama vision model the road questions on one or more frames.
  ollama list                                         (shows the exact model name you downloaded)
  python3 ollama_test.py --model qwen2.5vl:7b d2lrv/candidates/c_002244.jpg
  python3 ollama_test.py --model qwen2.5vl:7b --full vlm_prompt_31q.txt d2lrv/candidates/c_002244.jpg gp1/candidates/c_000855.jpg
Prints the answers, the tokens Ollama reports (prompt and generated), and the time, per frame, and writes ollama_results.csv.
"""
import argparse, base64, csv, json, sys, time, urllib.request

SHORT = """You are labelling one dashcam frame for a road map. Return ONLY a JSON object, no other text.
For each key give {"answer": <one of the options>, "confidence": <number 0..1>}.

- speed_limit: What speed limit (km/h) applies to the road the camera is driving on? Use a sign if one is visible; otherwise the road type. Options: 10 | 20 | 25 | 30 | 40 | 50 | 60 | 80 | 100 | 120 | 140
- speed_sign_visible: Is a circular speed-limit sign with a number readable? Options: true | false
- road_type: What kind of road is the camera on? Options: motorway | arterial | service | parking | ramp
- lanes_dir: How many marked lanes go in the camera's direction of travel? Options: 1 | 2 | 3 | 4+
- traffic_light: State of the traffic light facing the camera? Options: none | red | amber | green
- vehicle_ahead: Is there a vehicle in the camera's own lane within about 50 m? Options: true | false"""

ap = argparse.ArgumentParser(); ap.add_argument("images", nargs="+")
ap.add_argument("--model", default="qwen2.5vl:7b"); ap.add_argument("--host", default="http://localhost:11434")
ap.add_argument("--full", help="a prompt file instead of the short 6-question prompt, e.g. vlm_prompt_31q.txt")
ap.add_argument("--max-tokens", type=int, default=600)
a = ap.parse_args()
prompt = open(a.full).read() if a.full else SHORT
rows = []
for path in a.images:
    img = base64.b64encode(open(path, "rb").read()).decode()
    body = {"model": a.model, "stream": False, "format": "json",
            "options": {"temperature": 0, "num_predict": a.max_tokens},
            "messages": [{"role": "user", "content": prompt, "images": [img]}]}
    req = urllib.request.Request(a.host + "/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        r = json.load(urllib.request.urlopen(req, timeout=1800))
    except Exception as e:
        print(f"{path}: error {e}"); continue
    wall = time.time() - t0
    txt = r["message"]["content"]
    try: ans = json.loads(txt)
    except Exception: ans = {}
    pin, pout = r.get("prompt_eval_count", 0), r.get("eval_count", 0)
    gen_s = r.get("eval_duration", 0) / 1e9; load_s = r.get("load_duration", 0) / 1e9
    print(f"\n== {path}  ({a.model})")
    print(json.dumps(ans, indent=1) if ans else txt)
    print(f"tokens: prompt {pin}, generated {pout} | time {wall:.1f}s (model load {load_s:.1f}s, generating {gen_s:.1f}s, "
          f"{pout / gen_s if gen_s else 0:.1f} tok/s)")
    sl = ans.get("speed_limit", {}) if isinstance(ans.get("speed_limit"), dict) else {}
    rows.append(dict(image=path, model=a.model, speed_limit=sl.get("answer", ""), confidence=sl.get("confidence", ""),
                     prompt_tokens=pin, output_tokens=pout, seconds=round(wall, 1), valid_json=bool(ans), questions_answered=len(ans)))
if rows:
    with open("ollama_results.csv", "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); f.tell() == 0 and w.writeheader(); w.writerows(rows)
    print("\n-> ollama_results.csv (appended)")
