#!/usr/bin/env python3
"""
yojo_osm.py -- what the video adds to OpenStreetMap, way by way, on a drive with GPS.

For every frame with a GPS position (track from gpx_sync.py, answers from drive_probe.py), find the OSM edge the
car is on (nearest edge geometry within --max-m metres, in the direction of travel), group the frames by OSM way,
and compare per way:
  speed limit  OSM `maxspeed`  vs  typed limit (mode over the way's frames, mean confidence, expected value)
               and, where a speed sign was read on that way, the OCR value
  lanes        OSM `lanes` (both directions on two-way ways)  vs  typed lanes in the direction of travel
Outputs (in --out):
  ways.csv          one row per OSM way driven: name, class, metres driven on it (GPS, driven_m), frames, OSM tags,
                    typed answers, agreement
  frames_matched.csv every frame with its matched way
  summary.json      coverage: share of driven ways / metres with a tag in OSM; agreement where OSM has the tag;
                    how much of the missing tags the video fills at high confidence
  osm_vs_video.png  the route coloured by status: OSM has tag and video agrees / disagrees / OSM missing, video fills

The graph: --graphml an OSM extract that covers the route (osmnx), or --download to fetch one for the bounds of the
track (needs osmnx and internet):  pip install osmnx
  python3 yojo_osm.py --track GL011470_track.csv --answers gp1_full/answers.csv --ocr gp1_full/ocr.csv \
                      --frames gp1/candidates.csv --download --out osmcmp
"""
import argparse, json, math, re
from pathlib import Path

import numpy as np
import pandas as pd


def first(x):
    if isinstance(x, (list, tuple)): return x[0] if x else None
    if isinstance(x, str) and x.startswith("[") and x.endswith("]"):
        m = re.findall(r"'([^']*)'|\"([^\"]*)\"|(\d+)", x)
        for g in m:
            for v in g:
                if v: return v
    return x


def driven_metres(df, max_gap_s=10.0):
    """Metres driven on each way: GPS distance between consecutive matched frames of the same chapter, split in half
    where the way changes; steps over a gap longer than max_gap_s (frames off the graph) are not counted."""
    out = {}
    d = df.assign(_ch=df.frame.astype(str).str.split("_").str[0]).sort_values(["_ch", "t_s"])
    for _, g in d.groupby("_ch"):
        la, lo, t, w = (np.radians(g.lat.values), np.radians(g.lon.values), g.t_s.values.astype(float), g.way.values)
        for i in range(len(g) - 1):
            if t[i + 1] - t[i] > max_gap_s: continue
            h = np.sin((la[i + 1] - la[i]) / 2) ** 2 + np.cos(la[i]) * np.cos(la[i + 1]) * np.sin((lo[i + 1] - lo[i]) / 2) ** 2
            m = 2 * 6371000 * np.arcsin(np.sqrt(h))
            if w[i] == w[i + 1]: out[w[i]] = out.get(w[i], 0.0) + m
            else:
                out[w[i]] = out.get(w[i], 0.0) + m / 2; out[w[i + 1]] = out.get(w[i + 1], 0.0) + m / 2
    return out


def num(x):
    x = first(x)
    if x is None or (isinstance(x, float) and math.isnan(x)): return None
    m = re.search(r"\d+", str(x)); return int(m.group()) if m else None


def load_graph(a, track):
    import networkx as nx
    if a.osmxml:                                       # an OSM file downloaded by hand (.osm XML)
        import osmnx as ox
        import networkx as _nx
        Gs = [ox.graph_from_xml(f, simplify=False, retain_all=True) for f in a.osmxml]   # tiles share node ids, so they join
        G = Gs[0]
        for g in Gs[1:]: G = _nx.compose(G, g)
        G = ox.simplify_graph(G) if not G.graph.get("simplified") else G
        try: G = ox.add_edge_speeds(G); G = ox.add_edge_travel_times(G)
        except Exception: pass                          # speeds are not needed for the comparison
        ox.save_graphml(G, Path(a.out) / "route.graphml"); print(f"read {len(a.osmxml)} file(s): {len(G)} nodes, {G.number_of_edges()} edges -> {a.out}/route.graphml")
        G = nx.read_graphml(Path(a.out) / "route.graphml")
        if a.graphml:                                  # an existing extract (e.g. Yas Island) plus downloaded boxes
            G = nx.compose(nx.read_graphml(a.graphml), G)
        return G
    if a.download:
        import osmnx as ox
        if a.overpass: ox.settings.overpass_url = a.overpass
        pad = 0.003
        north, south = track.lat.max() + pad, track.lat.min() - pad; east, west = track.lon.max() + pad, track.lon.min() - pad
        try: G = ox.graph_from_bbox(bbox=(west, south, east, north), network_type="drive", simplify=True)
        except TypeError: G = ox.graph_from_bbox(north, south, east, west, network_type="drive", simplify=True)
        ox.save_graphml(G, Path(a.out) / "route.graphml"); print(f"downloaded {len(G)} nodes, {G.number_of_edges()} edges -> {a.out}/route.graphml")
        G = nx.read_graphml(Path(a.out) / "route.graphml")
    else:
        G = nx.read_graphml(a.graphml)
    return G


def edge_table(G):
    from shapely import wkt
    from shapely.geometry import LineString
    rows = []
    for u, v, k, d in G.edges(keys=True, data=True) if G.is_multigraph() else ((u, v, 0, d) for u, v, d in G.edges(data=True)):
        g = d.get("geometry")
        if hasattr(g, "wkt"): g = g.wkt
        geom = wkt.loads(g) if isinstance(g, str) else LineString([(float(G.nodes[u]["x"]), float(G.nodes[u]["y"])), (float(G.nodes[v]["x"]), float(G.nodes[v]["y"]))])
        hw = first(d.get("highway")) or ""
        if hw in ("footway", "path", "cycleway", "pedestrian", "steps", "track", "bridleway", "corridor", "elevator", "construction", "proposed", "platform"): continue
        rows.append(dict(u=u, v=v, way=str(first(d.get("osmid"))), name=first(d.get("name")) or "", highway=first(d.get("highway")) or "",
                         oneway=str(d.get("oneway")), maxspeed=num(d.get("maxspeed")), lanes=num(d.get("lanes")),
                         length=float(d.get("length") or 0), geom=geom))
    return pd.DataFrame(rows)


def match(track, E, max_m, heading_w=0.4):
    from shapely.geometry import Point
    from shapely.strtree import STRtree
    lat0 = math.radians(track.lat.mean()); kx, ky = 111320 * math.cos(lat0), 110540
    tree = STRtree(list(E.geom)); out = []
    for r in track.itertuples():
        p = Point(r.lon, r.lat); cand = tree.query(p.buffer(max_m / ky))
        best = (1e18, None)
        for i in np.atleast_1d(cand):
            g = E.geom.iloc[int(i)]; s = g.project(p); q = g.interpolate(s)
            d = math.hypot((q.x - p.x) * kx, (q.y - p.y) * ky)
            if d > max_m: continue
            h = r.heading_deg
            if h == h:
                q2 = g.interpolate(min(g.length, s + 1e-5)); q1 = g.interpolate(max(0, s - 1e-5))
                eb = (math.degrees(math.atan2((q2.x - q1.x) * kx, (q2.y - q1.y) * ky)) + 360) % 360
                dh = abs((eb - h + 180) % 360 - 180)
                if dh > 100: continue                        # driving the other way: not this directed edge
                d += heading_w * dh
            if d < best[0]: best = (d, int(i))
        out.append(best[1])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--track", required=False); ap.add_argument("--answers", required=True, nargs="+"); ap.add_argument("--frames", required=True, nargs="+")
    ap.add_argument("--ocr", nargs="*"); ap.add_argument("--graphml")
    ap.add_argument("--osmxml", nargs="+", help="OSM XML file downloaded by hand (openstreetmap.org Export, BBBike, osmium)")
    ap.add_argument("--overpass", help="alternative Overpass endpoint, e.g. https://overpass.kumi.systems/api"); ap.add_argument("--download", action="store_true")
    ap.add_argument("--out", default="osmcmp"); ap.add_argument("--max-m", type=float, default=20)
    ap.add_argument("--conf", type=float, default=0.9, help="confidence above which a typed value fills a missing tag")
    ap.add_argument("--min-frames", type=int, default=3)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(exist_ok=True)
    # several chapters of one drive: answers, frames (and ocr) are given in the same order; frame ids get a chapter prefix
    parts = []
    for k, (fa, ff) in enumerate(zip(a.answers, a.frames)):
        ans = pd.read_csv(fa); fr = pd.read_csv(ff)
        d = ans.merge(fr[["frame", "lat", "lon", "speed_kmh", "heading_deg"]], on="frame")
        d["frame"] = f"ch{k+1}_" + d.frame.astype(str); parts.append(d)
    df = pd.concat(parts, ignore_index=True).dropna(subset=["lat"])
    df = df[df.speed_kmh > 3].copy()                                   # stopped frames carry no information about the way
    G = load_graph(a, df); E = edge_table(G)
    df["edge"] = match(df, E, a.max_m); df = df.dropna(subset=["edge"]); df["edge"] = df.edge.astype(int)
    for c in ("way", "name", "highway", "oneway", "maxspeed", "lanes", "length"): df[c] = E[c].values[df.edge.values]
    ocr = None
    if a.ocr:
        os_ = []
        for k, fo in enumerate(a.ocr):
            if Path(fo).exists():
                x = pd.read_csv(fo); x["frame"] = f"ch{k+1}_" + x.frame.astype(str); os_.append(x)
        o = pd.concat(os_, ignore_index=True); o = o[o.box == "speed_sign_box"].copy()
        o["num"] = o.text.fillna("").str.extract(r"(\d{2,3})")[0].replace({"10": "100", "08": "80", "14": "140", "09": "60"})
        ocr = o.dropna(subset=["num"])[["frame", "num"]]
    df.to_csv(out / "frames_matched.csv", index=False)
    rows = []; drv = driven_metres(df)
    for way, g in df.groupby("way"):
        if len(g) < a.min_frames: continue
        # evidence: frames on which a readable speed sign is seen; elsewhere the typed limit is a prior from the scene
        sg = g[g.p_speed_sign_visible > 0.5]
        src = sg if len(sg) >= 1 else g
        tl = src.speed_limit.astype(int); mode = int(tl.mode().iloc[0]); share = float((tl == mode).mean())
        conf = float(src.loc[tl == mode, "conf_speed_limit"].max() if len(sg) else src.loc[tl == mode, "conf_speed_limit"].mean())
        osm_l = g["lanes"].iloc[0]; one = str(g["oneway"].iloc[0]).lower() in ("true", "1", "yes")
        osm_ldir = None if osm_l is None or (isinstance(osm_l, float) and math.isnan(osm_l)) else (int(osm_l) if one else max(1, int(osm_l) // 2))
        tl_l = g["lanes_dir"].astype(str); lmode = tl_l.mode().iloc[0]
        rows.append(dict(way=way, name=g["name"].iloc[0], highway=g["highway"].iloc[0], oneway=one, driven_m=round(drv.get(way, 0.0)),
                         frames=len(g), sign_frames=len(sg), gps_speed_med=round(float(g.speed_kmh.median())), gps_speed_max=round(float(g.speed_kmh.max())),
                         osm_maxspeed=g["maxspeed"].iloc[0], typed_limit=mode, typed_share=round(share, 2), typed_conf=round(conf, 2),
                         ocr_limit=(",".join(sorted(set(ocr[ocr.frame.isin(g.frame)].num))) if ocr is not None else ""),
                         osm_lanes_dir=osm_ldir, typed_lanes_dir=lmode, typed_lanes_conf=round(float(g.loc[tl_l == lmode, "conf_lanes_dir"].mean()), 2)))
    W = pd.DataFrame(rows)
    def status(r):
        if pd.notna(r.osm_maxspeed): return "agree" if int(r.osm_maxspeed) == r.typed_limit else "disagree"
        return "filled" if r.typed_conf >= a.conf else "missing"
    W["speed_status"] = W.apply(status, axis=1)
    W.to_csv(out / "ways.csv", index=False)
    has = W.osm_maxspeed.notna(); m_has = W.loc[has, "driven_m"].sum(); m_all = W.driven_m.sum()
    S = dict(frames_matched=int(len(df)), ways=int(len(W)), metres=int(m_all),
             ways_with_osm_maxspeed=int(has.sum()), share_metres_with_osm_maxspeed=round(float(m_has / max(m_all, 1)), 3),
             agree_where_osm_has_tag=f"{int((W.speed_status=='agree').sum())}/{int(has.sum())}",
             agree_high_conf=f"{int(((W.speed_status=='agree')&(W.typed_conf>=a.conf)).sum())}/{int((has&(W.typed_conf>=a.conf)).sum())}",
             missing_ways=int((~has).sum()), filled_at_conf=int((W.speed_status == 'filled').sum()),
             metres_filled=int(W.loc[W.speed_status == 'filled', 'driven_m'].sum()),
             ways_with_ocr_reading=int((W.ocr_limit != "").sum()),
             lanes_ways_with_osm=int(W.osm_lanes_dir.notna().sum()),
             lanes_agree=f"{int(sum(1 for r in W.itertuples() if r.osm_lanes_dir == r.osm_lanes_dir and r.osm_lanes_dir is not None and str(min(int(r.osm_lanes_dir),4)).replace('4','4+') == r.typed_lanes_dir))}/{int(W.osm_lanes_dir.notna().sum())}",
             lanes_missing_filled=int(((W.osm_lanes_dir.isna()) & (W.typed_lanes_conf >= a.conf)).sum()))
    (out / "summary.json").write_text(json.dumps(S, indent=1)); print(json.dumps(S, indent=1))
    print(W.drop(columns=["way"]).to_string(index=False))
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        col = {"agree": "#2e86c1", "disagree": "#c0392b", "filled": "#27ae60", "missing": "#bdc3c7"}
        fig, ax = plt.subplots(figsize=(7.2, 3.2))
        for st, c in col.items():
            ws = set(W[W.speed_status == st].way); g = df[df.way.isin(ws)]
            ax.scatter(g.lon, g.lat, s=5, color=c, label={"agree": "OSM tag, video agrees", "disagree": "OSM tag, video disagrees",
                                                          "filled": f"no OSM tag, video >= {a.conf}", "missing": "no OSM tag, video unsure"}[st])
        rest = df[~df.way.isin(set(W.way))]; ax.scatter(rest.lon, rest.lat, s=2, color="#eeeeee", zorder=0)
        ax.set_aspect(1 / math.cos(math.radians(df.lat.mean()))); ax.set_xticks([]); ax.set_yticks([])
        for s_ in ax.spines.values(): s_.set_visible(False)
        ax.legend(fontsize=7, frameon=False, loc="lower left", markerscale=2); fig.tight_layout(); fig.savefig(out / "osm_vs_video.png", dpi=200)
        print(f"-> {out}/ways.csv, summary.json, osm_vs_video.png")
    except Exception as e:
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
