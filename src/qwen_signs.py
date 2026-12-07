#!/usr/bin/env python3
"""
qwen_signs.py -- the hand-labelled speed-sign events (annotate_signs.py) asked of a local vision-language model
through Ollama, with the same options as the typed model, and scored against the hand labels.

One call per event, on the full frame the typed model saw, asking for the speed limit (options 10 ... 140 km/h)
and whether a speed-limit sign is readable, each with a stated confidence. Reruns skip events already answered.

  ollama pull qwen2.5vl:7b
  python3 qwen_signs.py --labels annotate/signs_with_readings.csv --model qwen2.5vl:7b --out annotate/qwen_signs.csv
  python3 qwen_signs.py --labels annotate/signs_with_readings.csv --score-only --out annotate/qwen_signs.csv

Run it in the folder that holds the run folders (the `path` column of the labels is relative to it).
Prints, for the model and for the typed model (columns typed/conf of the labels file): correct readings on the
signs a person can read, by stated confidence (>= 0.9, 0.6-0.9, < 0.6, none given), and how many crops without a
speed-limit sign are read as a limit.
"""
import argparse, base64, csv, json, re, time, urllib.request
from pathlib import Path

OPTIONS = ["10", "20", "25", "30", "40", "50", "60", "80", "100", "120", "140"]
PROMPT = f"""You are labelling one dashcam frame for a road map. Return ONLY a JSON object, no other text.
For each key give {{"answer": <one of the options>, "confidence": <number 0..1>}}.

- speed_limit: What speed limit (km/h) applies to the road the camera is driving on? Use a sign if one is visible; otherwise the road type. Options: {" | ".join(OPTIONS)}
- speed_sign_visible: Is a circular speed-limit sign with a number readable? Options: true | false"""


def ask(host, model, path, max_tokens):
    img = base64.b64encode(Path(path).read_bytes()).decode()
    body = {"model": model, "stream": False, "format": "json", "options": {"temperature": 0, "num_predict": max_tokens},
            "messages": [{"role": "user", "content": PROMPT, "images": [img]}]}
    req = urllib.request.Request(host + "/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time(); r = json.load(urllib.request.urlopen(req, timeout=1800)); wall = time.time() - t0
    txt = r["message"]["content"]
    try:
        j = json.loads(txt)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", txt, re.S); j = json.loads(m.group(0)) if m else {}
    def get(k):
        v = j.get(k)
        if isinstance(v, dict): return str(v.get("answer", "")).strip(), v.get("confidence")
        return (str(v).strip() if v is not None else ""), None
    sl, slc = get("speed_limit"); vis, visc = get("speed_sign_visible")
    sl = re.sub(r"\D", "", sl)
    return dict(answer=sl, conf="" if slc is None else slc, sign_visible=vis, sign_conf="" if visc is None else visc,
                seconds=round(wall, 1), raw=txt.replace("\n", " ")[:400])


def band(c):
    try:
        c = float(c)
    except (TypeError, ValueError):
        return "none given"
    return ">=0.9" if c >= 0.9 else ("0.6-0.9" if c >= 0.6 else "<0.6")


def score(rows, ans_key, conf_key, name):
    readable = [r for r in rows if re.fullmatch(r"\d+", (r.get("truth") or "").strip())]
    nosign = [r for r in rows if (r.get("truth") or "").strip().lower() == "none"]
    ok = [r for r in readable if (r.get(ans_key) or "").strip() == r["truth"].strip()]
    print(f"\n{name}: correct on {len(ok)} of {len(readable)} readable signs")
    for b in (">=0.9", "0.6-0.9", "<0.6", "none given"):
        rb = [r for r in readable if band(r.get(conf_key)) == b]
        if rb:
            print(f"  confidence {b:10s} {sum(1 for r in rb if r in ok):3d} of {len(rb)}")
    unreadable = [r for r in rows if (r.get("truth") or "").strip() == "?"]
    isnum = lambda r: bool(re.fullmatch(r"\d+", (r.get(ans_key) or "").strip()))
    for b in (">=0.9", "0.6-0.9", "none given"):
        fp = [r for r in nosign if band(r.get(conf_key)) == b and isnum(r)]
        if fp or b != "none given":
            print(f"  crops with no speed-limit sign read as a limit, confidence {b}: {len(fp)} of {len(nosign)}"
                  + (f" ({', '.join(r['id'] + '=' + r[ans_key] for r in fp)})" if fp else ""))
    q = [r for r in unreadable if isnum(r)]
    print(f"  signs a person cannot read, given a limit anyway: {len(q)} of {len(unreadable)}")
    given = [r for r in rows if isnum(r)]
    right = [r for r in given if r in ok]
    print(f"  every event: a limit given on {len(given)} of {len(rows)}, correct {len(right)} ({100*len(right)/max(len(given),1):.0f}%)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="qwen2.5vl:7b"); ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--max-tokens", type=int, default=200); ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args()
    labels = list(csv.DictReader(open(a.labels)))
    out = Path(a.out); done = {}
    if out.exists():
        done = {r["id"]: r for r in csv.DictReader(open(out))}
    if not a.score_only:
        todo = [r for r in labels if r["id"] not in done and (r.get("truth") or "").strip()]
        print(f"{len(labels)} labelled events, {len(done)} already answered, asking {len(todo)} with {a.model}")
        for i, r in enumerate(todo, 1):
            try:
                res = ask(a.host, a.model, r["path"], a.max_tokens)
            except Exception as e:
                print(f"  {r['id']}: error {e}"); continue
            done[r["id"]] = {"id": r["id"], "model": a.model, **res}
            print(f"  [{i}/{len(todo)}] {r['id']} truth {r['truth']:>4}  {a.model} {res['answer']:>4} @ {res['conf']}  ({res['seconds']} s)")
            with open(out, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["id", "model", "answer", "conf", "sign_visible", "sign_conf", "seconds", "raw"])
                w.writeheader(); w.writerows(done.values())
    rows = [{**r, "vlm": done.get(r["id"], {}).get("answer", ""), "vlm_conf": done.get(r["id"], {}).get("conf", "")}
            for r in labels if r["id"] in done]
    secs = [float(done[r["id"]]["seconds"]) for r in rows if done[r["id"]].get("seconds")]
    print(f"\n{len(rows)} events answered" + (f", median {sorted(secs)[len(secs)//2]:.0f} s per frame" if secs else ""))
    score(rows, "vlm", "vlm_conf", a.model)
    score(rows, "typed", "conf", "typed model (first options, as in the labels file)")


if __name__ == "__main__":
    main()
