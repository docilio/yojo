#!/usr/bin/env python3
"""
network_size.py -- how big is the road network? Reads every .graphml and .osm file in a folder (and subfolders),
merges them without duplicates, and reports:

  km of road        each road segment counted once, whatever its direction (and in each direction, for routing)
  road segments     node-to-node segments, deduplicated across files
  distinct roads    OSM ways (by way id), and named roads (by name)
  area              convex hull of all road nodes, and the area within 50 m of a road (needs shapely)
  per file          what each file adds, and how much of it was already in the others

Duplicates are found by OSM node id: a segment between the same two OSM nodes is the same segment whichever file
it comes from. GraphML files from osmnx keep the OSM node ids, so they merge with .osm extracts. Simplified graphs
(curved roads stored as one edge with a geometry) are measured by their 'length' attribute or their geometry.

  python3 network_size.py maps/                    (all files in maps/)
  python3 network_size.py maps/ --roads-only       (only highway=motorway...residential, no service roads or paths)
  python3 network_size.py maps/ --csv sizes.csv
"""
import argparse, math, re, sys, xml.etree.ElementTree as ET
from pathlib import Path

DRIVABLE = {"motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "living_street",
            "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link", "service", "road"}
MAIN = DRIVABLE - {"service", "living_street", "road"}


def hav(lat1, lon1, lat2, lon2):
    R = 6371008.8; p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def first(v):
    """osmnx stores lists as strings like "['primary', 'secondary']" or as plain values"""
    if v is None: return None
    s = str(v).strip()
    if s.startswith("["): s = s.strip("[]").split(",")[0].strip().strip("'\"")
    return s


class Net:
    CELL = 10.0   # metres; points of existing roads, sampled every 10 m, in a grid for duplicate detection

    def __init__(self): self.nodes = {}; self.segs = {}; self.grid = {}; self.k = None

    def _xy(self, lat, lon):
        if self.k is None: self.k = (111320 * math.cos(math.radians(lat)), 110540)
        return lon * self.k[0], lat * self.k[1]

    def _sample(self, pts, step=10.0):
        out = []
        for (la1, lo1), (la2, lo2) in zip(pts, pts[1:]):
            x1, y1 = self._xy(la1, lo1); x2, y2 = self._xy(la2, lo2); d = math.hypot(x2 - x1, y2 - y1); n = max(1, int(d // step))
            out += [(x1 + (x2 - x1) * i / n, y1 + (y2 - y1) * i / n) for i in range(n + 1)]
        return out

    def index(self, pts):
        for x, y in self._sample(pts): self.grid.setdefault((int(x // self.CELL), int(y // self.CELL)), []).append((x, y))

    def covered(self, pts, tol=8.0, share=0.8):
        """True if at least `share` of the points along pts lie within tol metres of a road already in the network"""
        S = self._sample(pts)
        S = S[1:-1] if len(S) > 2 else [((S[0][0] + S[-1][0]) / 2, (S[0][1] + S[-1][1]) / 2)]   # interior points only
        if not S: return False
        hit = 0
        for x, y in S:
            cx, cy = int(x // self.CELL), int(y // self.CELL)
            if any(math.hypot(x - a, y - b) <= tol for i in (-1, 0, 1) for j in (-1, 0, 1) for a, b in self.grid.get((cx + i, cy + j), ())): hit += 1
        return hit / len(S) >= share

    def add_node(self, nid, lat, lon): self.nodes.setdefault(str(nid), (float(lat), float(lon)))

    def add_seg(self, u, v, length, way, highway, name, oneway, src, pts=None, maxspeed=None, lanes=None):
        u, v = str(u), str(v)
        if u == v: return 0
        k = frozenset((u, v))
        if k in self.segs:
            s = self.segs[k]; s["dirs"] |= ({(u, v)} if oneway else {(u, v), (v, u)}); return 0
        geometric = pts is not None or src.endswith(".graphml")
        pts = pts or [self.nodes[u], self.nodes[v]]
        if geometric and self.covered(pts): return 0   # a graph edge over a road already read under other node ids
        self.index(pts)
        self.segs[k] = dict(length=length, way=way, highway=highway, name=name, src=src, maxspeed=maxspeed, lanes=lanes, pts=pts,
                            dirs={(u, v)} if oneway else {(u, v), (v, u)})
        return 1


def read_osm(path, net, kinds):
    added = total = 0; nodes = {}
    for ev, el in ET.iterparse(path, events=("end",)):
        if el.tag == "node":
            nodes[el.get("id")] = (float(el.get("lat")), float(el.get("lon"))); el.clear()
        elif el.tag == "way":
            tags = {t.get("k"): t.get("v") for t in el.findall("tag")}; hw = tags.get("highway")
            if hw in kinds:
                refs = [n.get("ref") for n in el.findall("nd")]
                ow = tags.get("oneway") in ("yes", "1", "true") or hw in ("motorway", "motorway_link") or tags.get("junction") == "roundabout"
                for a, b in zip(refs, refs[1:]):
                    if a in nodes and b in nodes:
                        net.add_node(a, *nodes[a]); net.add_node(b, *nodes[b]); total += 1
                        added += net.add_seg(a, b, hav(*nodes[a], *nodes[b]), el.get("id"), hw, tags.get("name"), ow, path.name,
                                             maxspeed=tags.get("maxspeed"), lanes=tags.get("lanes"))
            el.clear()
    return total, added


def read_graphml(path, net, kinds):
    import networkx as nx
    G = nx.read_graphml(path); added = total = 0
    xy = {}
    for n, d in G.nodes(data=True):
        if "y" in d and "x" in d: xy[n] = (float(d["y"]), float(d["x"])); net.add_node(n, *xy[n])
    for u, v, d in G.edges(data=True):
        hw = first(d.get("highway"))
        if hw not in kinds or u not in xy or v not in xy: continue
        total += 1
        L = d.get("length")
        if L is None and d.get("geometry"):
            pts = [tuple(map(float, p.split())) for p in re.findall(r"[-\d.]+ [-\d.]+", d["geometry"])]
            L = sum(hav(a[1], a[0], b[1], b[0]) for a, b in zip(pts, pts[1:]))
        L = float(L) if L is not None else hav(*xy[u], *xy[v])
        ow = str(d.get("oneway", "False")).lower() in ("true", "yes", "1")
        geo = [(float(b), float(a)) for a, b in re.findall(r"([-\d.]+) ([-\d.]+)", d.get("geometry") or "")] or None
        added += net.add_seg(u, v, L, first(d.get("osmid")), hw, first(d.get("name")), ow, path.name, geo,
                             maxspeed=first(d.get("maxspeed")), lanes=first(d.get("lanes")))
    return total, added


def area_km2(net, buffer_m=50):
    pts = list(net.nodes.values())
    if len(pts) < 3: return 0.0, None
    lat0 = sum(p[0] for p in pts) / len(pts); kx = 111320 * math.cos(math.radians(lat0)); ky = 110540
    P = [(p[1] * kx, p[0] * ky) for p in pts]
    try:
        from shapely.geometry import MultiPoint, LineString
        from shapely.ops import unary_union
        hull = MultiPoint(P).convex_hull.area / 1e6
        lines = [LineString([(net.nodes[a][1] * kx, net.nodes[a][0] * ky), (net.nodes[b][1] * kx, net.nodes[b][0] * ky)])
                 for a, b in (tuple(k) for k in net.segs) if a in net.nodes and b in net.nodes]
        near = unary_union([l.buffer(buffer_m, resolution=4) for l in lines]).area / 1e6
        return hull, near
    except ImportError:
        P.sort(); hull = []                                        # monotone chain convex hull, no shapely
        for seq in (P, P[::-1]):
            h = []
            for p in seq:
                while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= 0: h.pop()
                h.append(p)
            hull += h[:-1]
        a = abs(sum(hull[i][0] * hull[i - 1][1] - hull[i - 1][0] * hull[i][1] for i in range(len(hull)))) / 2
        return a / 1e6, None


def plot(net, table, cov, out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    fig = plt.figure(figsize=(12, 5.4)); ax1 = fig.add_axes([0.17, 0.11, 0.33, 0.74]); ax2 = fig.add_axes([0.54, 0.03, 0.44, 0.90])
    cls = [r[0] for r in table][::-1]; y = range(len(cls))
    for i, (k, col) in enumerate((("name", "#7f8c8d"), ("maxspeed", "#c0392b"), ("lanes", "#2e86c1"))):
        vals = [r[2 + i] for r in table][::-1]
        ax1.barh([v + (i - 1) * 0.27 for v in y], vals, height=0.26, color=col, label=f"{k} ({100 * cov[k]:.0f}% of km)")
    ax1.set_yticks(list(y)); ax1.set_yticklabels([f"{c} ({r[1]:.0f} km)" for c, r in zip(cls, table[::-1])], fontsize=8)
    ax1.set_xlim(0, 100); ax1.set_xlabel("share of length tagged (%)"); ax1.legend(fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    for s_ in ("top", "right"): ax1.spines[s_].set_visible(False)
    def has(v): return v is not None and str(v).strip() not in ("", "nan", "None")
    lat0 = sum(p[0] for p in net.nodes.values()) / len(net.nodes); kx = math.cos(math.radians(lat0))
    tagged, untagged = [], []
    for k, s in net.segs.items():
        a, b = tuple(k); line = [(net.nodes[a][1] * kx, net.nodes[a][0]), (net.nodes[b][1] * kx, net.nodes[b][0])]
        (tagged if has(s["maxspeed"]) else untagged).append(line)
    ax2.add_collection(LineCollection(untagged, colors="#bdc3c7", linewidths=0.4))
    ax2.add_collection(LineCollection(tagged, colors="#c0392b", linewidths=0.6))
    ax2.autoscale(); ax2.set_aspect("equal"); ax2.axis("off")
    ax2.set_title("speed limit tagged (red) or not (grey)", fontsize=9)
    fig.savefig(out, dpi=200); print("->", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder"); ap.add_argument("--roads-only", action="store_true", help="exclude service roads and living streets")
    ap.add_argument("--csv"); ap.add_argument("--buffer", type=float, default=50)
    ap.add_argument("--include", help="only files whose name matches this pattern, e.g. 'map_*' for the district graphs")
    ap.add_argument("--plot", help="write a figure: tag coverage by road class and a map of the network, e.g. network.png")
    a = ap.parse_args(); kinds = MAIN if a.roads_only else DRIVABLE
    files = sorted([p for p in Path(a.folder).rglob("*") if p.suffix.lower() in (".graphml", ".osm")])
    if a.include:
        import fnmatch; files = [f for f in files if fnmatch.fnmatch(f.name, a.include)]
    if not files: sys.exit("no .graphml or .osm files found")
    net = Net(); rows = []
    for f in files:
        try:
            tot, add = (read_graphml if f.suffix.lower() == ".graphml" else read_osm)(f, net, kinds)
        except Exception as e:
            print(f"  {f.name}: skipped ({e})"); continue
        rows.append((f.name, tot, add)); print(f"  {f.name:40s} {tot:8d} segments, {add:8d} new, {tot - add:8d} already seen")
    segs = net.segs.values()
    km_once = sum(s["length"] for s in segs) / 1000
    km_dir = sum(s["length"] * len(s["dirs"]) for s in segs) / 1000
    ways = {s["way"] for s in segs if s["way"]}; names = {s["name"] for s in segs if s["name"]}
    by_class = {}
    for s in segs: by_class[s["highway"]] = by_class.get(s["highway"], 0) + s["length"] / 1000
    hull, near = area_km2(net, a.buffer)
    print(f"\n{len(files)} files, duplicates removed by OSM node id ({'main roads' if a.roads_only else 'all drivable roads'}):")
    print(f"  road length          {km_once:,.0f} km  ({km_dir:,.0f} km counting each direction of two-way roads)")
    print(f"  road segments        {len(net.segs):,}   between {len(net.nodes):,} nodes")
    print(f"  distinct roads       {len(ways):,} OSM ways, {len(names):,} named roads")
    print(f"  area                 {hull:,.0f} km2 convex hull" + (f", {near:,.0f} km2 within {a.buffer:.0f} m of a road" if near else ""))
    print("  by road class (km):  " + ", ".join(f"{k} {v:,.0f}" for k, v in sorted(by_class.items(), key=lambda x: -x[1])[:10]))
    # tag coverage, by length
    def has(v): return v is not None and str(v).strip() not in ("", "nan", "None")
    tot = sum(s["length"] for s in segs) or 1
    cov = {k: sum(s["length"] for s in segs if has(s[k])) / tot for k in ("name", "maxspeed", "lanes")}
    print("  tagged, share of km: " + ", ".join(f"{k} {100 * v:.0f}%" for k, v in cov.items()))
    classes = [c for c, _ in sorted(by_class.items(), key=lambda x: -x[1]) if by_class[c] >= 1][:10]
    table = []
    for c in classes:
        S = [s for s in segs if s["highway"] == c]; L = sum(s["length"] for s in S) or 1
        table.append((c, L / 1000, *[100 * sum(s["length"] for s in S if has(s[k])) / L for k in ("name", "maxspeed", "lanes")]))
    print("  by class: " + "; ".join(f"{c} {km:.0f} km (name {n:.0f}%, maxspeed {m:.0f}%, lanes {l:.0f}%)" for c, km, n, m, l in table))
    speeds = {}
    for s in segs:
        if has(s["maxspeed"]):
            v = re.sub(r"[^0-9]", "", str(s["maxspeed"]).split(";")[0])
            if v: speeds[v] = speeds.get(v, 0) + s["length"] / 1000
    print("  maxspeed values (km): " + ", ".join(f"{k} {v:.0f}" for k, v in sorted(speeds.items(), key=lambda x: int(x[0]))))
    if a.plot: plot(net, table, cov, a.plot)
    if a.csv:
        import csv
        with open(a.csv, "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["file", "segments", "new", "already_seen"]); w.writerows([(f, s, n, s - n) for f, s, n in rows])
            w.writerow([]); w.writerow(["total_km_once", round(km_once, 1)]); w.writerow(["total_km_directed", round(km_dir, 1)])
            w.writerow(["segments", len(net.segs)]); w.writerow(["ways", len(ways)]); w.writerow(["named_roads", len(names)])
            w.writerow(["hull_km2", round(hull, 1)]); w.writerow(["near_road_km2", round(near or 0, 1)])
            for k, v in cov.items(): w.writerow([f"share_km_with_{k}", round(100 * v, 1)])
            w.writerow([]); w.writerow(["class", "km", "name_%", "maxspeed_%", "lanes_%"]); w.writerows([[c, round(km, 1), round(n), round(m), round(l)] for c, km, n, m, l in table])
        print("->", a.csv)


if __name__ == "__main__":
    main()
