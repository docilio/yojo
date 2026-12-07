#!/usr/bin/env python3
"""
vlm_compare.py -- the same frames, the same questions, asked of a general vision-language model, for cost and agreement.

The typed model returns a probability per option; a general VLM returns text. Here it is asked to return one JSON object
with, for every question, the chosen option and a confidence from 0 to 1 that it states itself. The script records the
answer, the tokens the API reports, the latency and the cost, and compares the speed limit with the typed answer and OCR.

Endpoints (any OpenAI-compatible server, or Anthropic):
  local Qwen on the Mac or the DGX Spark:
    ollama pull qwen2.5vl:7b        (or qwen2.5vl:72b on the Spark)
    python3 vlm_compare.py --run d2lrv_signs --n 40 --provider openai --base-url http://localhost:11434/v1 --model qwen2.5vl:7b
  LM Studio:   --base-url http://localhost:1234/v1      vLLM: --base-url http://<spark>:8000/v1
  OpenRouter:  --base-url https://openrouter.ai/api/v1 --model qwen/qwen2.5-vl-72b-instruct --price-in 0.80 --price-out 1.00
               (key in OPENAI_API_KEY)
  Anthropic:   --provider anthropic --model <model id> --price-in 4 --price-out 20      (key in ANTHROPIC_API_KEY)

Inputs: a run folder with frames.csv (paths) and prompts.json (the question set), and optionally answers.csv / ocr.csv
from the typed run on the same frames. Output: <run>/vlm_<model>.csv and a printed summary.
"""
import argparse, base64, json, os, re, time
from pathlib import Path
import pandas as pd, requests

def build_prompt(questions):
    lines = ["You are labelling one dashcam frame for a road map. Answer every question about the frame.",
             "Return ONLY a JSON object, no text before or after it. For each question key give",
             '{"answer": <one of the listed options>, "confidence": <number 0..1>}. Box questions: give',
             '{"box": [top, left, bottom, right] in 0..1 image fractions or null, "confidence": <0..1>}.', "", "Questions:"]
    for k, q in questions.items():
        t = q["type"]; ins = q["instructions"].replace("`frame`", "the frame")
        if t == "noul": opts = "true | false"
        elif t == "choice": opts = " | ".join(q["criteria"])
        elif t == "score": opts = " | ".join(str(i) for i in range(len(q["criteria"]))) + "  (" + "; ".join(f"{i}: {c}" for i, c in enumerate(q["criteria"])) + ")"
        else: opts = "box"
        extra = ""
        if t in ("choice", "noul") and isinstance(q.get("criteria"), dict) and t == "choice":
            extra = "  [" + "; ".join(f"{o}: {d}" for o, d in q["criteria"].items()) + "]"
        lines.append(f"- {k}: {ins} Options: {opts}{extra}")
    return "\n".join(lines)

def ask_openai(a, prompt, img_b64):
    h = {"Content-Type": "application/json"}
    if os.environ.get("OPENAI_API_KEY"): h["Authorization"] = "Bearer " + os.environ["OPENAI_API_KEY"]
    body = {"model": a.model, "temperature": 0, "max_tokens": a.max_tokens,
            "messages": [{"role": "user", "content": [{"type": "text", "text": prompt},
                                                      {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + img_b64}}]}]}
    r = requests.post(a.base_url.rstrip("/") + "/chat/completions", headers=h, json=body, timeout=600); r.raise_for_status(); j = r.json()
    u = j.get("usage", {}) or {}
    return j["choices"][0]["message"]["content"], u.get("prompt_tokens", 0), u.get("completion_tokens", 0)

def ask_anthropic(a, prompt, img_b64):
    h = {"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01", "content-type": "application/json"}
    body = {"model": a.model, "max_tokens": a.max_tokens, "temperature": 0,
            "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": img_b64}},
                                                      {"type": "text", "text": prompt}]}]}
    r = requests.post("https://api.anthropic.com/v1/messages", headers=h, json=body, timeout=600); r.raise_for_status(); j = r.json()
    txt = "".join(b.get("text", "") for b in j["content"] if b["type"] == "text"); u = j.get("usage", {})
    return txt, u.get("input_tokens", 0), u.get("output_tokens", 0)

def parse(txt):
    m = re.search(r"\{.*\}", txt, re.S)
    if not m: return None
    try: return json.loads(m.group(0))
    except Exception: return None

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True); ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--provider", choices=["openai", "anthropic"], default="openai"); ap.add_argument("--base-url", default="http://localhost:11434/v1")
    ap.add_argument("--model", required=True); ap.add_argument("--max-tokens", type=int, default=1500)
    ap.add_argument("--price-in", type=float, default=0.0, help="USD per million input tokens (0 for local)")
    ap.add_argument("--price-out", type=float, default=0.0, help="USD per million output tokens (0 for local)")
    ap.add_argument("--signs-only", action="store_true", help="prefer frames where the typed model saw a speed sign")
    a = ap.parse_args(); run = Path(a.run)
    Q = json.loads((run / "prompts.json").read_text())["questions"]; prompt = build_prompt(Q)
    fr = pd.read_csv(run / "frames.csv")
    typed = pd.read_csv(run / "answers.csv") if (run / "answers.csv").exists() else None
    if typed is not None and a.signs_only:
        fr = fr[fr.frame.isin(typed[typed.p_speed_sign_visible > 0.5].frame)]
    fr = fr.iloc[:: max(1, len(fr) // a.n)].head(a.n)
    ocr = None
    if (run / "ocr.csv").exists():
        o = pd.read_csv(run / "ocr.csv"); o = o[o.box == "speed_sign_box"]
        ocr = o.groupby("frame").text.agg(lambda s: ",".join(sorted(set(re.findall(r"\d{2,3}", " ".join(s.fillna("")))))))
    ask = ask_openai if a.provider == "openai" else ask_anthropic
    rows = []
    for r in fr.itertuples():
        p = Path(r.path); p = p if p.exists() else run.parent / p
        img = base64.b64encode(p.read_bytes()).decode()
        t0 = time.time()
        try: txt, tin, tout = ask(a, prompt, img); err = ""
        except Exception as e: txt, tin, tout, err = "", 0, 0, str(e)[:200]
        dt = time.time() - t0; js = parse(txt) or {}
        sl = js.get("speed_limit", {}) if isinstance(js.get("speed_limit"), dict) else {}
        row = dict(frame=r.frame, latency_s=round(dt, 2), tokens_in=tin, tokens_out=tout, parsed=bool(js), error=err,
                   cost_usd=tin * a.price_in / 1e6 + tout * a.price_out / 1e6,
                   vlm_speed=str(sl.get("answer", "")), vlm_conf=sl.get("confidence", ""),
                   answered=sum(1 for k in Q if k in js))
        if typed is not None:
            t = typed[typed.frame == r.frame]
            if len(t): row.update(typed_speed=str(int(t.speed_limit.iloc[0])), typed_conf=round(float(t.conf_speed_limit.iloc[0]), 2))
        if ocr is not None: row["ocr"] = ocr.get(r.frame, "")
        rows.append(row); print(f"{r.frame}: {dt:5.1f}s in {tin} out {tout}  speed {row['vlm_speed']} (typed {row.get('typed_speed','-')}, OCR {row.get('ocr','-')})", flush=True)
    R = pd.DataFrame(rows); out = run / f"vlm_{re.sub(r'[^A-Za-z0-9_.-]', '_', a.model)}.csv"; R.to_csv(out, index=False)
    ok = R[R.parsed]
    print(f"\n{a.model}: {len(R)} frames, parsed {len(ok)}, questions answered per frame {ok.answered.mean():.1f} of {len(Q)}")
    print(f"tokens per frame: in {R.tokens_in.mean():.0f}, out {R.tokens_out.mean():.0f}; latency median {R.latency_s.median():.1f}s; "
          f"cost per frame {R.cost_usd.mean()*1000:.3f} mUSD (typed model ~0.15)")
    if "typed_speed" in R and "ocr" in R:
        s = R[(R.ocr != "") & R.parsed]
        if len(s):
            vo = sum(v in o.split(",") for v, o in zip(s.vlm_speed, s.ocr)); to = sum(v in o.split(",") for v, o in zip(s.typed_speed, s.ocr))
            print(f"speed limit vs OCR on {len(s)} readable signs: VLM {vo}, typed model {to}")
    print("->", out)

if __name__ == "__main__":
    main()
