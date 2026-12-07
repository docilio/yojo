#!/usr/bin/env python3
"""
yojo_strip.py -- one readable figure per drive (or two drives of the same route, aligned by distance).

Rows, top to bottom:
  road type   ribbon of the smoothed argmax, opacity = confidence
  lanes       ribbon of the smoothed argmax (lanes in the direction of travel), opacity = confidence
  speed       limit carried from the last confident sign (thick), per-frame reading (dots), driven GPS speed (thin),
              diamonds where a sign was read
  events      one tick row per event type: traffic light (coloured by state), crossing, roundabout, works,
              pedestrians, speed camera, give way / stop
  traffic     visible vehicles per frame from the local detector (or the typed density if no detector file)

  python3 yojo_strip.py --answers d2lrv_full/answers.csv --frames d2lrv/candidates.csv \
        --local d2lrv/detections_local.csv --title "Drive D, day" --out strip_D.png
  python3 yojo_strip.py --answers B/answers.csv --title "Drive B" --out strip_B.png          (video only: time axis)
  # two drives of the same route, aligned by distance along the route:
  python3 yojo_strip.py --answers D.csv F.csv --frames D_cand.csv F_cand.csv --local D_loc.csv F_loc.csv \
        --label "D, day" "F, night" --out strip_DF.png
"""
import argparse, math
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

RT = {"motorway": "#1f4e79", "ramp": "#8e6cc0", "arterial": "#e08a2c", "service": "#4f9a50", "parking": "#c0392b"}
LN = {"1": "#d6dbe0", "2": "#9aa6b2", "3": "#5d6d7e", "4+": "#1c2833"}
EV = [("traffic_light", "lights"), ("ped_crossing", "crossings"), ("roundabout", "roundabouts"), ("works_or_cones", "works"),
      ("pedestrians", "pedestrians"), ("has_speed_camera", "speed cameras"), ("give_stop", "give way / stop")]


def hav(a, b, c, d):
    R = 6371000.0; p1, p2 = math.radians(a), math.radians(c); dl = math.radians(d - b); dp = p2 - p1
    return 2 * R * math.asin(math.sqrt(math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2))


def load(fa, ff=None, fl=None):
    a = pd.read_csv(fa).sort_values("t_s").reset_index(drop=True)
    if ff:
        f = pd.read_csv(ff)[["frame", "lat", "lon", "speed_kmh"]]
        a = a.merge(f, on="frame", how="left")
        lat, lon = a.lat.ffill().bfill().values, a.lon.ffill().bfill().values
        a["km"] = np.r_[0, np.cumsum([hav(lat[i], lon[i], lat[i + 1], lon[i + 1]) for i in range(len(a) - 1)])] / 1000
    if fl:
        a = a.merge(pd.read_csv(fl)[["frame", "vehicles", "light_colour"]], on="frame", how="left")
    k = 3
    for q in ("road_type", "lanes_dir"):
        vals = a[q].astype(str).tolist()
        a[q + "_s"] = [pd.Series(vals[max(0, i - 1):i + 2]).mode()[0] for i in range(len(vals))]
    # carried limit: a confident sign reading holds until the next one; a zone ends entering or leaving a motorway
    sign = ((a.p_speed_sign_visible > 0.5) & (a.conf_speed_limit >= 0.6)).values
    cur, cur_rt, car = np.nan, None, []
    for i, l in enumerate(a.speed_limit):
        rt = a.road_type_s.iloc[i]
        if sign[i]: cur, cur_rt = l, rt
        elif cur == cur and rt != cur_rt and "motorway" in (rt, cur_rt): cur = np.nan
        car.append(cur)
    a["carried"] = car; a["sign"] = sign
    a["give_stop"] = np.maximum(a["p_has_give_way"] if "p_has_give_way" in a else 0, a["p_has_stop"] if "p_has_stop" in a else 0)
    return a


def ribbon(ax, x, cats, conf, pal, y0=0, h=1):
    i = 0
    while i < len(x) - 1:
        j = i
        while j + 1 < len(x) - 1 and cats[j + 1] == cats[i]: j += 1
        w = x[j + 1] - x[i]
        ax.add_patch(Rectangle((x[i], y0), w, h, color=pal.get(cats[i], "#cccccc"), alpha=float(np.clip(np.mean(conf[i:j + 1]), 0.25, 1)), lw=0))
        i = j + 1


def events_row(ax, a, x, y, col, kind):
    if col == "traffic_light":
        for st, c in (("red", "#c0392b"), ("amber", "#f39c12"), ("green", "#27ae60")):
            m = (a.traffic_light == st).values if "traffic_light" in a else np.zeros(len(a), bool)
            ax.vlines(x[m], y + 0.1, y + 0.9, color=c, lw=0.8)
    else:
        p = a[col].values if col in a else (a.get("p_" + col, pd.Series(np.zeros(len(a)))).values)
        if col not in a and "p_" + col in a: p = a["p_" + col].values
        m = p > 0.5
        ax.vlines(x[m], y + 0.1, y + 0.9, color="#34495e", lw=0.8)


def draw(axs, a, xcol, label=None, show_legend=True):
    x = a[xcol].values
    ax = axs[0]; ribbon(ax, x, a.road_type_s.tolist(), a.conf_road_type.values, RT); ax.set_yticks([]); ax.set_ylabel("road\ntype", rotation=0, ha="right", va="center", fontsize=7)
    ax = axs[1]; ribbon(ax, x, a.lanes_dir_s.astype(str).tolist(), a.conf_lanes_dir.values, LN); ax.set_yticks([]); ax.set_ylabel("lanes", rotation=0, ha="right", va="center", fontsize=7)
    ax = axs[2]
    ax.scatter(x, a.speed_limit, s=1.5, color="#bbbbbb", zorder=1)
    ax.plot(x, a.carried, color="#c0392b", lw=1.8, zorder=3, drawstyle="steps-post")
    if "speed_kmh" in a: ax.plot(x, a.speed_kmh, color="#2e86c1", lw=0.7, zorder=2)
    s = a[a.sign]; ax.scatter(s[xcol], s.speed_limit, marker="D", s=14, facecolor="white", edgecolor="#1c2833", lw=0.8, zorder=4)
    ax.set_ylim(0, 150); ax.set_yticks([0, 60, 120]); ax.set_ylabel("km/h", fontsize=7); ax.tick_params(labelsize=6)
    ax = axs[3]
    for r, (col, name) in enumerate(EV):
        events_row(ax, a, x, len(EV) - 1 - r, col, name)
    ax.set_ylim(0, len(EV)); ax.set_yticks([len(EV) - 1 - r + 0.5 for r in range(len(EV))]); ax.set_yticklabels([n for _, n in EV], fontsize=6)
    ax = axs[4]
    if "vehicles" in a and a.vehicles.notna().any():
        v = a.vehicles.fillna(0).rolling(5, center=True, min_periods=1).mean(); ax.fill_between(x, v, color="#7f8c8d", lw=0); ax.set_ylabel("vehicles", fontsize=7)
    else:
        ax.fill_between(x, a.traffic_density, color="#7f8c8d", lw=0); ax.set_ylabel("density", fontsize=7)
    ax.tick_params(labelsize=6)
    if label: axs[0].set_title(label, fontsize=8, loc="left")
    for ax in axs:
        ax.set_xlim(x.min(), x.max())
        for s_ in ("top", "right"): ax.spines[s_].set_visible(False)


def legend(fig):
    h = [Rectangle((0, 0), 1, 1, color=c, label=k) for k, c in RT.items()] + [Rectangle((0, 0), 1, 1, color=c, label=f"{k} lanes") for k, c in LN.items()]
    h += [Line2D([], [], color="#c0392b", lw=1.8, label="limit carried from signs"), Line2D([], [], color="#bbbbbb", marker="o", ls="", ms=2, label="per-frame reading"),
          Line2D([], [], color="#2e86c1", lw=0.8, label="driven speed"), Line2D([], [], marker="D", ls="", mfc="white", mec="#1c2833", ms=4, label="sign read")]
    fig.legend(handles=h, loc="lower center", ncol=7, fontsize=6, frameon=False, handlelength=1.2, columnspacing=0.8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--answers", nargs="+", required=True); ap.add_argument("--frames", nargs="*"); ap.add_argument("--local", nargs="*")
    ap.add_argument("--label", nargs="*"); ap.add_argument("--title", default=""); ap.add_argument("--out", required=True)
    a = ap.parse_args(); n = len(a.answers)
    drives = [load(a.answers[i], a.frames[i] if a.frames else None, a.local[i] if a.local else None) for i in range(n)]
    xcol = "km" if all("km" in d for d in drives) else "t_s"
    hr = [0.5, 0.5, 1.6, 1.8, 0.7]
    ratios = []
    for i in range(n): ratios += hr + ([0.45] if i < n - 1 else [])          # a spacer between drives
    fig, axs = plt.subplots(len(ratios), 1, figsize=(7.2, 3.9 * n), sharex=True, gridspec_kw={"height_ratios": ratios})
    k = 0
    for i, d in enumerate(drives):
        lab = (a.label[i] if a.label and i < len(a.label) else a.title) or None
        draw(axs[k:k + len(hr)], d, xcol, lab); k += len(hr)
        if i < n - 1: axs[k].axis("off"); k += 1
    axs[-1].set_xlabel("distance along the route (km)" if xcol == "km" else "time in video (s)", fontsize=7)
    legend(fig); fig.tight_layout(rect=(0, 0.06 if n == 1 else 0.035, 1, 1)); fig.subplots_adjust(hspace=0.12)
    fig.savefig(a.out, dpi=220); print("->", a.out)


if __name__ == "__main__":
    main()
