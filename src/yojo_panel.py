#!/usr/bin/env python3
"""
yojo_panel.py -- figures that show the evidence: frames from the drive, zoomed on what the model read.

Three modes. Frames are found through the run's candidates/frames CSV (column `path`), and zoomed on the box the
typed model returned (speed-sign box by default), so the reader sees the sign, the reading and its confidence.

  case     a picture on top (e.g. osm_vs_video.png or drivesDE_osm.png) and a strip of frames under it, each labelled
           python3 yojo_panel.py case --top osm_d2/osm_vs_video.png --answers d2lrv_full/answers.csv \
               --frames d2lrv/candidates.csv --ids c_002666 c_002770 c_002244 \
               --labels "22:12 sign 80, OSM 60" "23:04 sign 80, OSM 40" "18:41 sign 140 = OSM" --out case_D.jpg
  gallery  a grid of sign crops with typed value, confidence and OCR text, chosen automatically
           --pick confident | uncertain | disagree | all   (disagree: typed value differs from the OCR number)
           python3 yojo_panel.py gallery --answers d2lrv_full/answers.csv --frames d2lrv/candidates.csv \
               --ocr d2lrv_full/ocr.csv --pick disagree --n 12 --out gallery_D.jpg
  pairs    the same places on two drives of the same route (by GPS), side by side: e.g. day and night
           python3 yojo_panel.py pairs --answers d2lrv_full/answers.csv d4lrv_full/answers.csv \
               --frames d2lrv/candidates.csv d4lrv/candidates.csv --label day night --n 6 --out pairs_DF.jpg
           (places = the day drive's speed-sign events; add --event has_speed_camera or traffic_light=red for others)
"""
import argparse, math, re
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image, ImageDraw, ImageFont

FONT = None
for f in ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
          "/Library/Fonts/Arial Bold.ttf", "C:/Windows/Fonts/arialbd.ttf"):
    if Path(f).exists(): FONT = f; break
def font(px): return ImageFont.truetype(FONT, px) if FONT else ImageFont.load_default()
RED, BLUE, PURPLE, DARK = (192, 57, 43), (46, 134, 193), (142, 68, 173), (30, 42, 58)


def frames_table(fa, ff):
    a = pd.read_csv(fa); f = pd.read_csv(ff)
    keep = [c for c in ("frame", "path", "lat", "lon", "speed_kmh") if c in f]
    return a.merge(f[keep], on="frame", how="left")


def resolve(p, base):
    p = Path(str(p))
    for cand in (p, Path(base).parent / p, Path(base).parent.parent / p):
        if cand.exists(): return cand
    return p


def zoom(img, r, box="speed_sign_box", w=520, h=300, margin=2.2):
    """crop around the model's box (normalised top/left/bottom/right), or the upper-right of the frame if no box"""
    W, H = img.size
    c = r.get(f"{box}_conf", np.nan) if hasattr(r, "get") else np.nan
    if c == c and c >= 0.2 and r.get(f"{box}_right", 0) > r.get(f"{box}_left", 0):
        cx = (r[f"{box}_left"] + r[f"{box}_right"]) / 2 * W; cy = (r[f"{box}_top"] + r[f"{box}_bottom"]) / 2 * H
        bw = max((r[f"{box}_right"] - r[f"{box}_left"]) * W, W * 0.05) * margin * 2.5
    else:
        cx, cy, bw = W * 0.6, H * 0.4, W * 0.55
    bh = bw * h / w
    x0, y0 = int(max(0, min(W - bw, cx - bw / 2))), int(max(0, min(H - bh, cy - bh / 2)))
    return img.crop((x0, y0, int(x0 + bw), int(y0 + bh))).resize((w, h), Image.LANCZOS)


def label(tile, text, colour=DARK, where="bottom"):
    d = ImageDraw.Draw(tile); f = font(max(14, tile.width // 22)); pad = 6
    tw, th = d.textbbox((0, 0), text, font=f)[2:]
    y = tile.height - th - 2 * pad if where == "bottom" else 0
    d.rectangle((0, y, tw + 2 * pad, y + th + 2 * pad), fill=(255, 255, 255)); d.text((pad, y + pad - 2), text, fill=colour, font=f)
    return tile


def grid(tiles, cols, gap=8, bg=(255, 255, 255)):
    w, h = tiles[0].size; rows = math.ceil(len(tiles) / cols)
    out = Image.new("RGB", (cols * w + (cols - 1) * gap, rows * h + (rows - 1) * gap), bg)
    for i, t in enumerate(tiles): out.paste(t, ((i % cols) * (w + gap), (i // cols) * (h + gap)))
    return out


def mmss(t): return f"{int(t // 60)}:{int(t % 60):02d}"


def ocr_numbers(fo):
    o = pd.read_csv(fo); o = o[o.box == "speed_sign_box"].copy()
    o["num"] = o.text.fillna("").str.extract(r"(\d{2,3})")[0].replace({"14": "140", "08": "80", "09": "60"})
    return o.groupby("frame").num.agg(lambda s: ",".join(sorted(set(s.dropna()))))


def mode_case(a):
    T = frames_table(a.answers[0], a.frames[0]).set_index("frame")
    tiles = []
    for i, fid in enumerate(a.ids):
        r = T.loc[fid]; img = Image.open(resolve(r.path, a.frames[0])).convert("RGB")
        t = zoom(img, r, a.box); txt = a.labels[i] if a.labels and i < len(a.labels) else f"{mmss(r.t_s)}  read {r.speed_limit} @ {r.conf_speed_limit:.2f}"
        col = RED if re.search(r"OSM \d+", txt) and not re.search(r"= ?OSM", txt) else BLUE
        tiles.append(label(t, txt, col))
    strip = grid(tiles, len(tiles))
    if a.top:
        top = Image.open(a.top).convert("RGB"); s = strip.width / top.width
        top = top.resize((strip.width, int(top.height * s)), Image.LANCZOS)
        out = Image.new("RGB", (strip.width, top.height + 10 + strip.height), (255, 255, 255)); out.paste(top, (0, 0)); out.paste(strip, (0, top.height + 10))
    else: out = strip
    out.save(a.out, quality=90); print("->", a.out, out.size)


def mode_gallery(a):
    T = frames_table(a.answers[0], a.frames[0]); T = T[T.p_speed_sign_visible > 0.5].copy()
    if a.ocr: T["ocr"] = T.frame.map(ocr_numbers(a.ocr[0])).fillna("")
    else: T["ocr"] = ""
    if a.pick == "confident": T = T.sort_values("conf_speed_limit", ascending=False)
    elif a.pick == "uncertain": T = T.sort_values("conf_speed_limit")
    elif a.pick == "disagree":
        dis = np.array([o != "" and str(int(l)) not in o.split(",") for l, o in zip(T.speed_limit, T.ocr)], dtype=bool)
        T = T[dis]
    # one tile per sign event (frames more than 2 s apart), best box confidence within the event
    T = T.sort_values("t_s"); T["ev"] = (T.t_s.diff() > 2).cumsum()
    T = T.sort_values("speed_sign_box_conf", ascending=False).groupby("ev").head(1)
    if a.pick == "confident": T = T.sort_values("conf_speed_limit", ascending=False)
    T = T[[isinstance(x, str) and resolve(x, a.frames[0]).exists() for x in T.path]]
    T = T.head(a.n).sort_values("t_s")
    tiles = []
    for r in T.itertuples():
        img = Image.open(resolve(r.path, a.frames[0])).convert("RGB"); rr = T.loc[r.Index]
        t = zoom(img, rr, "speed_sign_box", 300, 300, 1.6)
        ok = (r.ocr == "") or (str(int(r.speed_limit)) in r.ocr.split(","))
        label(t, f"{mmss(r.t_s)} read {r.speed_limit} @ {r.conf_speed_limit:.2f}", BLUE if ok else RED, "top")
        label(t, f"OCR {r.ocr or '-'}", DARK)
        tiles.append(t)
    if not tiles: print("no sign frames match"); return
    g = grid(tiles, a.cols); g.save(a.out, quality=90); print("->", a.out, g.size, f"{len(tiles)} signs")


def mode_pairs(a):
    """events of drive 1 (e.g. day) and the same places on drive 2 (e.g. night): matched by position AND heading,
    moving frames only, and shown as whole frames side by side (a crop taken from one drive does not fit the other)"""
    A = frames_table(a.answers[0], a.frames[0]).dropna(subset=["lat"]).sort_values("t_s")
    B = frames_table(a.answers[1], a.frames[1]).dropna(subset=["lat"]).sort_values("t_s")
    A, B = A.copy(), B.copy()
    for X in (A, B):                                         # heading from consecutive positions
        X["hd"] = np.degrees(np.arctan2((X.lon.shift(-2) - X.lon.shift(2)) * np.cos(np.radians(24.4)), X.lat.shift(-2) - X.lat.shift(2))) % 360
    if "speed_kmh" in A: A = A[A.speed_kmh.fillna(0) > 5]
    if "speed_kmh" in B: B = B[B.speed_kmh.fillna(0) > 5]
    A = A[A.t_s > a.skip_start]
    key, _, val = a.event.partition("=")
    col = key if key in A else "p_" + key
    m = (A[key].astype(str) == val) if val else (A[col] > 0.5)
    if a.road: m &= A.road_type.isin(a.road)
    E = A[m].copy()
    if E.empty: print("no matching events"); return
    E["ev"] = (E.t_s.diff() > 2).cumsum()
    score = E[f"p_{key}_{val}"] if val and f"p_{key}_{val}" in E else (E[col] if col in E else E.get("conf_speed_limit", 1))
    E["score"] = score
    E = E.sort_values("score", ascending=False).groupby("ev").head(1)
    if a.limit: E = E[E.speed_limit.isin(a.limit)]
    E = E[[isinstance(x, str) and resolve(x, a.frames[0]).exists() for x in E.path]]
    E = E.sort_values("score", ascending=False).head(a.n).sort_values("t_s")
    def what(r, sign_only):
        if key == "speed_sign_visible":
            return f"read {r.speed_limit} @ {r.conf_speed_limit:.2f}" if r.p_speed_sign_visible > 0.5 else "no sign read"
        if val: return f"{key.replace('_', ' ')} {r[key]}" + (f" @ {r[f'p_{key}_{val}']:.2f}" if f"p_{key}_{val}" in r else "")
        return f"{key.replace('has_', '').replace('_', ' ')} p={r[col]:.2f}"
    tiles = []
    for _, ra in E.iterrows():
        d = np.hypot((B.lat - ra.lat) * 111000, (B.lon - ra.lon) * 101000)
        dh = np.abs((B.hd - ra.hd + 180) % 360 - 180).fillna(0)
        d = d + 2.0 * dh                                       # same place, same direction
        rb = B.loc[d.idxmin()]
        ta = Image.open(resolve(ra.path, a.frames[0])).convert("RGB").resize((560, 315), Image.LANCZOS)
        tb = Image.open(resolve(rb.path, a.frames[1])).convert("RGB").resize((560, 315), Image.LANCZOS)
        label(ta, f"{a.label[0]} {mmss(ra.t_s)}: {what(ra, True)}", BLUE)
        hit = (rb[col] > 0.5) if not val else (str(rb[key]) == val)
        label(tb, f"{a.label[1]} {mmss(rb.t_s)}: {what(rb, False)}", BLUE if hit else RED)
        tiles += [ta, tb]
    g = grid(tiles, 2); g.save(a.out, quality=90); print("->", a.out, g.size, f"{len(tiles)//2} places")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["case", "gallery", "pairs"])
    ap.add_argument("--answers", nargs="+", required=True); ap.add_argument("--frames", nargs="+", required=True)
    ap.add_argument("--ocr", nargs="*"); ap.add_argument("--top"); ap.add_argument("--ids", nargs="*"); ap.add_argument("--labels", nargs="*")
    ap.add_argument("--box", default="speed_sign_box"); ap.add_argument("--pick", default="confident", choices=["confident", "uncertain", "disagree", "all"])
    ap.add_argument("--n", type=int, default=12); ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--label", nargs=2, default=["day", "night"]); ap.add_argument("--event", default="speed_sign_visible")
    ap.add_argument("--limit", nargs="*", type=int, help="pairs: only signs read with these values, e.g. --limit 140")
    ap.add_argument("--road", nargs="*", help="pairs: only events on these road types, e.g. --road motorway")
    ap.add_argument("--skip-start", type=float, default=60, help="pairs: ignore the first seconds (GPS still settling)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    {"case": mode_case, "gallery": mode_gallery, "pairs": mode_pairs}[a.mode](a)


if __name__ == "__main__":
    main()
