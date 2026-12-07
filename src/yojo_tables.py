#!/usr/bin/env python3
"""
yojo_tables.py -- regenerate the numbers of the paper from the run folders, so that every value can be traced to code and logs.

Folder names are those of the study (change DRIVES below if yours differ):
  C: answers gp1_full, frames gp1/candidates.csv, local gp1/detections_local.csv, map osm_c,  signs gp1_signs
  D: d2lrv_full, d2lrv/...,  osm_d2, d2lrv_signs        E: d3lrv_full, d3lrv/..., osm_d3, d3lrv_signs
  F: d4lrv_full, d4lrv/...,  osm_d4, d4lrv_signs
  python3 yojo_tables.py all            (or one of: calib speed night options osm events local cost)
Each section prints the values that appear in the paper and writes a CSV to tables/.
"""
import argparse, math, re, sys
from pathlib import Path
import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")

DRIVES = {
    "C": dict(run="gp1_full", cand="gp1/candidates.csv", local="gp1/detections_local.csv", osm="osm_c", signs="gp1_signs", km=8.7),
    "D": dict(run="d2lrv_full", cand="d2lrv/candidates.csv", local="d2lrv/detections_local.csv", osm="osm_d2", signs="d2lrv_signs", km=36.8),
    "E": dict(run="d3lrv_full", cand="d3lrv/candidates.csv", local="d3lrv/detections_local.csv", osm="osm_d3", signs="d3lrv_signs", km=16.7),
    "F": dict(run="d4lrv_full", cand="d4lrv/candidates.csv", local="d4lrv/detections_local.csv", osm="osm_d4", signs="d4lrv_signs", km=37.0),
}
OUT = Path("tables"); NORM = {"14": "140", "08": "80", "09": "60"}


def have(*ps): return all(Path(p).exists() for p in ps)
def answers(d): return pd.read_csv(Path(DRIVES[d]["run"]) / "answers.csv")
def frames(d): return pd.read_csv(DRIVES[d]["cand"])


def ocr_numbers(folder):
    o = pd.read_csv(Path(folder) / "ocr.csv"); o = o[o.box == "speed_sign_box"].copy()
    o["num"] = o.text.fillna("").str.extract(r"(\d{2,3})")[0].replace(NORM)
    return o.dropna(subset=["num"]).groupby("frame").num.agg(lambda s: ",".join(sorted(set(s))))


def agree(v, o): return str(int(v)) in o.split(",")


def calib():
    rows = []
    for d in DRIVES:
        if not have(Path(DRIVES[d]["run"]) / "ocr.csv"): continue
        a = answers(d); on = ocr_numbers(DRIVES[d]["run"]); a["ocr"] = a.frame.map(on).fillna("")
        opts = {c.split("_")[-1] for c in a.columns if c.startswith("p_speed_limit_")}
        s = a[(a.ocr != "").values & np.array([any(x in opts for x in o.split(",")) for o in a.ocr], dtype=bool)]
        ok = np.array([agree(v, o) for v, o in zip(s.speed_limit, s.ocr)])
        hi = (s.conf_speed_limit >= 0.9).values
        o = pd.read_csv(Path(DRIVES[d]["run"]) / "ocr.csv"); o = o[o.box == "speed_sign_box"][["frame", "text"]]
        o = o.merge(a[["frame", "conf_speed_limit"]], on="frame"); o["num"] = o.text.fillna("").str.contains(r"\d{2,3}")
        lo, top = o[o.conf_speed_limit < 0.6], o[o.conf_speed_limit >= 0.9]
        rows.append(dict(drive=d, readable_lo=f"{int(lo.num.sum())}/{len(lo)}", readable_hi=f"{int(top.num.sum())}/{len(top)}",
                         readable_in_options=len(s), agree=int(ok.sum()), agree_hi=f"{int(ok[hi].sum())}/{int(hi.sum())}"))
    R = pd.DataFrame(rows); print("\n[calibration against OCR]\n", R.to_string(index=False)); R.to_csv(OUT / "calibration.csv", index=False)


def carried_limit(m):
    rt = m.road_type.astype(str).tolist(); rts = [pd.Series(rt[max(0, i - 2):i + 3]).mode()[0] for i in range(len(rt))]
    sign = ((m.p_speed_sign_visible > 0.5) & (m.conf_speed_limit >= 0.6)).values; cur, cur_rt, out = np.nan, None, []
    for i, l in enumerate(m.speed_limit):
        if sign[i]: cur, cur_rt = l, rts[i]
        elif cur == cur and rts[i] != cur_rt and "motorway" in (rts[i], cur_rt): cur = np.nan
        out.append(cur)
    return np.array(out, dtype=float)


def speed():
    rows = []
    for d in DRIVES:
        if not have(Path(DRIVES[d]["run"]) / "answers.csv", DRIVES[d]["cand"]): continue
        m = answers(d).merge(frames(d)[["frame", "speed_kmh"]], on="frame").sort_values("t_s").reset_index(drop=True)
        m["carried"] = carried_limit(m); mv = m[m.speed_kmh > 5]
        x = mv[mv.carried.notna()]
        rows.append(dict(drive=d, moving=len(mv), above_typed_10=round(100 * (mv.speed_kmh > mv.speed_limit + 10).mean(), 1),
                         above_carried_10=round(100 * (x.speed_kmh > x.carried + 10).mean(), 1),
                         above_carried_10_without_40_zones=round(100 * ((x.carried != 40) & (x.speed_kmh > x.carried + 10)).sum() / max(1, (x.carried != 40).sum()), 1),
                         medians=mv.groupby("speed_limit").speed_kmh.median().round(0).astype(int).to_dict()))
    R = pd.DataFrame(rows); print("\n[typed limit against driven speed; carry-forward]\n", R.to_string(index=False)); R.to_csv(OUT / "speed.csv", index=False)


def sign_events(m):
    s = m[m.p_speed_sign_visible > 0.5].copy(); s["g"] = (s.t_s.diff() > 2).cumsum()
    return s.groupby("g").agg(t=("t_s", "first"), lat=("lat", "mean"), lon=("lon", "mean"),
                              lim=("speed_limit", lambda x: x.mode().iloc[0]), conf=("conf_speed_limit", "max")).reset_index(drop=True)


def night():
    if not have(Path(DRIVES["D"]["run"]) / "answers.csv", Path(DRIVES["F"]["run"]) / "answers.csv"): return
    D = answers("D").merge(frames("D")[["frame", "lat", "lon"]], on="frame").dropna(subset=["lat"])
    F = answers("F").merge(frames("F")[["frame", "lat", "lon"]], on="frame").dropna(subset=["lat"])
    eD, eF = sign_events(D), sign_events(F); pairs = []
    for i, e in eD.iterrows():
        dist = np.hypot((eF.lat - e.lat) * 111000, (eF.lon - e.lon) * 101000) if len(eF) else pd.Series([])
        j = dist.idxmin() if len(dist) else None
        pairs.append(dict(day_t=e.t, day_lim=e.lim, night_lim=(eF.lim[j] if j is not None and dist[j] < 60 else None)))
    P = pd.DataFrame(pairs); seen = P.night_lim.notna()
    print(f"\n[day against night, same route] day sign events {len(eD)}, night {len(eF)}; seen at night {int(seen.sum())}, same reading {int((P.day_lim[seen] == P.night_lim[seen]).sum())}")
    P.to_csv(OUT / "night_pairs.csv", index=False)


def options():
    rows = []
    for d in DRIVES:
        f = Path(DRIVES[d]["signs"])
        if not have(f / "answers.csv", f / "ocr.csv", Path(DRIVES[d]["run"]) / "answers.csv"): continue
        n = pd.read_csv(f / "answers.csv"); old = answers(d)[["frame", "speed_limit"]].rename(columns={"speed_limit": "old"})
        m = n.merge(old, on="frame"); m["ocr"] = m.frame.map(ocr_numbers(f)).fillna(""); r = m[m.ocr != ""]
        an = np.array([agree(v, o) for v, o in zip(r.speed_limit, r.ocr)]); ao = np.array([agree(v, o) for v, o in zip(r.old, r.ocr)])
        hi = (r.conf_speed_limit >= 0.9).values
        rows.append(dict(drive=d, crops=len(r), agree_before=int(ao.sum()), agree_after=int(an.sum()), worse=int((ao & ~an).sum()),
                         after_hi=f"{int(an[hi].sum())}/{int(hi.sum())}"))
    R = pd.DataFrame(rows)
    if len(R): print("\n[extended options]\n", R.to_string(index=False), "\n total", R.crops.sum(), R.agree_before.sum(), R.agree_after.sum())
    R.to_csv(OUT / "options.csv", index=False)


def osm():
    rows = []
    for d in DRIVES:
        w = Path(DRIVES[d]["osm"]) / "ways.csv"
        if not w.exists(): continue
        W = pd.read_csv(w); s = W[(W.sign_frames > 0) & W.osm_maxspeed.notna()]
        if "driven_m" not in W:   # ways.csv from yojo_osm.py before the fix held one edge's length, not the metres driven
            sys.exit(f"{w}: rerun yojo_osm.py (driven_m missing)")
        rows.append(dict(drive=d, ways=len(W), tagged=int(W.osm_maxspeed.notna().sum()), tagged_sign=len(s),
                         agree=int((s.speed_status == "agree").sum()), km_agree=round(s[s.speed_status == "agree"].driven_m.sum() / 1000, 1),
                         km_tagged_sign=round(s.driven_m.sum() / 1000, 1)))
    R = pd.DataFrame(rows); print("\n[against OpenStreetMap]\n", R.to_string(index=False)); R.to_csv(OUT / "osm.csv", index=False)


def events():
    keys = {"traffic_light": "lights", "ped_crossing": "crossings", "roundabout": "roundabouts", "works_or_cones": "works",
            "pedestrians": "pedestrians", "has_give_way": "give way", "has_stop": "stop", "has_speed_camera": "speed cameras", "speed_sign_visible": "speed signs"}
    rows = []
    for d in DRIVES:
        f = Path(DRIVES[d]["run"]) / "detections.csv"
        if not f.exists(): continue
        e = pd.read_csv(f); e = e[e.event.notna()]; k = e.event.str.replace(r"=.*", "", regex=True)
        rows.append(dict(drive=d, **{v: round((k == kk).sum() / DRIVES[d]["km"], 1) for kk, v in keys.items()}))
    R = pd.DataFrame(rows); print("\n[events per km]\n", R.to_string(index=False)); R.to_csv(OUT / "events_per_km.csv", index=False)


def local():
    rows = []
    for d in DRIVES:
        if not have(DRIVES[d]["local"], Path(DRIVES[d]["run"]) / "answers.csv"): continue
        y = pd.read_csv(DRIVES[d]["local"]); m = y.merge(answers(d)[["frame", "traffic_density", "p_vehicle_ahead"]], on="frame")
        rows.append(dict(drive=d, vehicles_per_frame=round(y.vehicles.mean(), 2), frames_with_vehicle=round(100 * (y.vehicles > 0).mean()),
                         corr_density=round(m.traffic_density.corr(m.vehicles), 2), corr_ahead=round(m.p_vehicle_ahead.corr(m.vehicles), 2),
                         light_frames=int((y.lights > 0).sum()), colour_read=int(((y.lights > 0) & y.light_colour.isin(["red", "amber", "green"])).sum())))
    R = pd.DataFrame(rows); print("\n[local detector]\n", R.to_string(index=False)); R.to_csv(OUT / "local.csv", index=False)


def cost():
    import json
    rows = []
    for d in DRIVES:
        for f in sorted(Path(DRIVES[d]["run"]).glob("summary*.json")):
            s = json.loads(f.read_text()); rows.append(dict(drive=d, frames=s["frames"], tokens_per_frame=s["input_tokens_per_frame"],
                                                          usd=s["est_cost_usd"], usd_per_km=round(s["est_cost_usd"] / DRIVES[d]["km"], 4),
                                                          latency_ms=s["latency_ms_median"]))
    R = pd.DataFrame(rows); print("\n[cost]\n", R.to_string(index=False)); R.to_csv(OUT / "cost.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="?", default="all", choices=["all", "calib", "speed", "night", "options", "osm", "events", "local", "cost"])
    a = ap.parse_args(); OUT.mkdir(exist_ok=True)
    fns = dict(calib=calib, speed=speed, night=night, options=options, osm=osm, events=events, local=local, cost=cost)
    for k, f in fns.items():
        if a.what in ("all", k):
            try: f()
            except Exception as e: print(f"[{k}] skipped: {e}")
    print(f"\n-> tables/*.csv")
