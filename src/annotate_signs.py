#!/usr/bin/env python3
"""
annotate_signs.py -- a human-annotated ground truth for the speed signs, so agreement with OCR becomes accuracy.

  1. export:  python3 annotate_signs.py export       -> annotate/sheet_XX.jpg (numbered crops) + annotate/signs.csv
     Open the sheets, and in signs.csv fill the column `truth` for each id: the number on the sign (e.g. 80),
     `none` if the crop shows no speed-limit sign, or `?` if a person cannot read it either. About 15 minutes for 200 crops.
  2. score:   python3 annotate_signs.py score        -> accuracy of the typed model and of OCR against the truth,
     by typed confidence, on ALL annotated crops (including those OCR cannot read), plus the cascade.

One crop per sign event and drive (the frame with the most confident speed-sign box), from the run folders of yojo_tables.py.
"""
import argparse, math, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image, ImageDraw, ImageFont

RUNS = {"C": ("gp1_full", "gp1/candidates.csv"), "D": ("d2lrv_full", "d2lrv/candidates.csv"),
        "E": ("d3lrv_full", "d3lrv/candidates.csv"), "F": ("d4lrv_full", "d4lrv/candidates.csv")}
OUT = Path("annotate"); NORM = {"14": "140", "08": "80", "09": "60"}
FONT = next((f for f in ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf") if Path(f).exists()), None)


def crop(img, r, size=260):
    W, H = img.size
    if r.speed_sign_box_conf == r.speed_sign_box_conf and r.speed_sign_box_right > r.speed_sign_box_left:
        cx = (r.speed_sign_box_left + r.speed_sign_box_right) / 2 * W; cy = (r.speed_sign_box_top + r.speed_sign_box_bottom) / 2 * H
        s = max((r.speed_sign_box_right - r.speed_sign_box_left) * W, W * 0.05) * 3
    else:
        cx, cy, s = W * 0.6, H * 0.4, W * 0.4
    x0, y0 = int(max(0, min(W - s, cx - s / 2))), int(max(0, min(H - s, cy - s / 2)))
    return img.crop((x0, y0, int(x0 + s), int(y0 + s))).resize((size, size), Image.LANCZOS)


def export(a):
    OUT.mkdir(exist_ok=True); rows = []
    for d, (run, cand) in RUNS.items():
        if not (Path(run) / "answers.csv").exists(): continue
        ans = pd.read_csv(Path(run) / "answers.csv").merge(pd.read_csv(cand)[["frame", "path"]], on="frame")
        s = ans[ans.p_speed_sign_visible > 0.5].sort_values("t_s").copy(); s["ev"] = (s.t_s.diff() > 2).cumsum()
        s = s.sort_values("speed_sign_box_conf", ascending=False).groupby("ev").head(1).sort_values("t_s")
        ocr = {}
        if (Path(run) / "ocr.csv").exists():
            o = pd.read_csv(Path(run) / "ocr.csv"); o = o[o.box == "speed_sign_box"].copy()
            o["num"] = o.text.fillna("").str.extract(r"(\d{2,3})")[0].replace(NORM)
            ocr = o.dropna(subset=["num"]).groupby("frame").num.agg(lambda x: ",".join(sorted(set(x)))).to_dict()
        for r in s.itertuples():
            rows.append(dict(id=f"{d}{len([x for x in rows if x['drive'] == d]) + 1:03d}", drive=d, frame=r.frame, t_s=r.t_s, path=r.path,
                             typed=int(r.speed_limit), conf=round(float(r.conf_speed_limit), 2), ocr=ocr.get(r.frame, ""), truth="",
                             _r=r))
    if not rows: sys.exit("no run folders found")
    tiles = []
    f = ImageFont.truetype(FONT, 22) if FONT else ImageFont.load_default()
    for x in rows:
        p = Path(x["path"])
        if not p.exists(): continue
        t = crop(Image.open(p).convert("RGB"), x["_r"]); d = ImageDraw.Draw(t)
        d.rectangle((0, 0, 80, 30), fill=(255, 255, 255)); d.text((5, 3), x["id"], fill=(0, 0, 0), font=f); tiles.append(t)
    per = 24; cols = 6
    for k in range(0, len(tiles), per):
        chunk = tiles[k:k + per]; rws = math.ceil(len(chunk) / cols)
        sheet = Image.new("RGB", (cols * 266, rws * 266), "white")
        for i, t in enumerate(chunk): sheet.paste(t, ((i % cols) * 266, (i // cols) * 266))
        sheet.save(OUT / f"sheet_{k // per + 1:02d}.jpg", quality=88)
    df = pd.DataFrame([{k: v for k, v in x.items() if k != "_r"} for x in rows])
    df[["id", "drive", "frame", "t_s", "truth"]].to_csv(OUT / "signs.csv", index=False)       # what the annotator sees
    df.to_csv(OUT / "signs_with_readings.csv", index=False)                                    # kept apart, so the annotator is blind
    print(f"{len(df)} sign events -> {OUT}/sheet_*.jpg and {OUT}/signs.csv (fill `truth`; readings are hidden from it)")


def score(a):
    t = pd.read_csv(OUT / "signs.csv", dtype=str); r = pd.read_csv(OUT / "signs_with_readings.csv", dtype=str)
    if t.truth.fillna("").str.strip().eq("").all() and r.truth.fillna("").str.strip().ne("").any():
        print("(labels found in signs_with_readings.csv, not in signs.csv: using those; note the readings were visible)")
        t = r[["id", "truth"]]
    m = r.drop(columns=["truth"]).merge(t[["id", "truth"]], on="id"); m = m[m.truth.fillna("").str.strip() != ""]
    # the same frames asked again with extended options (sign_frames.py runs), if present
    ext = []
    for d, (run, _) in RUNS.items():
        f = Path(run.replace("_full", "_signs")) / "answers.csv"
        if f.exists(): ext.append(pd.read_csv(f)[["frame", "speed_limit", "conf_speed_limit"]].assign(drive=d))
    if ext:
        X = pd.concat(ext).rename(columns={"speed_limit": "typed_ext", "conf_speed_limit": "conf_ext"}); X["typed_ext"] = X.typed_ext.astype(str)
        m = m.merge(X, on=["drive", "frame"], how="left")
    m["truth"] = m.truth.str.strip().str.lower(); m["conf"] = m.conf.astype(float); m["ocr"] = m.ocr.fillna("")
    sign = m[~m.truth.isin(["none", "?"])]
    print(f"{len(m)} annotated; {len(sign)} with a readable limit, {int((m.truth == 'none').sum())} no speed sign, {int((m.truth == '?').sum())} unreadable to a person")
    sign = sign.assign(typed_ok=(sign.typed == sign.truth), ocr_read=(sign.ocr != ""), ocr_ok=[t_ in o.split(",") for t_, o in zip(sign.truth, sign.ocr)])
    for lo, hi in ((0, .6), (.6, .9), (.9, 1.01)):
        s = sign[(sign.conf >= lo) & (sign.conf < hi)]
        if len(s): print(f"  typed conf [{lo},{hi}): typed correct {int(s.typed_ok.sum())}/{len(s)}, OCR read {int(s.ocr_read.sum())}, OCR correct {int(s.ocr_ok.sum())}")
    casc = np.where(sign.conf >= 0.9, sign.typed, np.where(sign.ocr != "", sign.ocr.str.split(",").str[0], "unknown"))
    dec = casc != "unknown"
    print(f"  cascade: decides {int(dec.sum())}/{len(sign)}, correct {int((casc[dec] == sign.truth.values[dec]).sum())}")
    if "typed_ext" in sign:
        e = sign.dropna(subset=["typed_ext"]); e = e.assign(conf_ext=e.conf_ext.astype(float))
        print(f"extended options: typed correct {int((e.typed_ext == e.truth).sum())}/{len(e)}")
        for lo, hi in ((0, .6), (.6, .9), (.9, 1.01)):
            s = e[(e.conf_ext >= lo) & (e.conf_ext < hi)]
            if len(s): print(f"  typed conf [{lo},{hi}): correct {int((s.typed_ext == s.truth).sum())}/{len(s)}")
        for tau in (0.9, 0.6):
            c = np.where(e.conf_ext >= tau, e.typed_ext, np.where(e.ocr != "", e.ocr.str.split(",").str[0], "unknown")); k = c != "unknown"
            print(f"  cascade at {tau}: decides {int(k.sum())}/{len(e)}, correct {int((c[k] == e.truth.values[k]).sum())}")
    m.to_csv(OUT / "scored.csv", index=False); print(f"-> {OUT}/scored.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["export", "score"]); a = ap.parse_args()
    {"export": export, "score": score}[a.what](a)
