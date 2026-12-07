#!/usr/bin/env python3
"""
yojo_planner_exp.py -- what the speed-limit corrections of YoJo change for the hg-MDP planner (no API calls).

The planner's free-flow fallback gives each supernode edge the OSM travel time of the raw OSM path that defines it
(length / OSM speed, osmnx). We recompute it with the corrected limits and compare, on the district graph:
  edges   the supernode edges whose raw path uses a corrected way: fallback time before and after, and its distance to
          the routing service's static (free-flow) duration from the IV collection (baseline.csv), as an independent check
  routes  shortest paths on the fallback times before and after, for (a) random origin-destination pairs as in the
          IV revision (minimum free-flow time 4 x the median edge) and (b) pairs whose route uses a corrected edge;
          share of routes that change, change of the estimated trip time, and the error of the estimate against the
          service's static durations summed along the same route
Usage: python3 yojo_planner_exp.py --map 1 --graphml map_1_yas_island.graphml --graph revision/graph_naive_map1.csv \
         --baseline baseline.csv --corrections corrections.csv --out out
"""
import argparse, ast, random, statistics as st
import pandas as pd, numpy as np, networkx as nx


def ids(o):
    try:
        v = ast.literal_eval(str(o))
    except Exception:
        v = o
    v = v if isinstance(v, (list, tuple)) else [v]
    return [int(x) for x in v if str(x).strip().lstrip('-').isdigit()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", type=int, default=1); ap.add_argument("--graphml", required=True); ap.add_argument("--graph", required=True)
    ap.add_argument("--baseline", help="routing-service static durations (not redistributed: Google Maps Platform terms); without it the service comparison is skipped"); ap.add_argument("--corrections", required=True); ap.add_argument("--out", default="out")
    ap.add_argument("--n-random", type=int, default=300); ap.add_argument("--n-forced", type=int, default=150); ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    corr = pd.read_csv(a.corrections); C = {int(r.way): (float(r.old), float(r.new)) for r in corr.itertuples()}
    R = nx.read_graphml(a.graphml)
    for u, v, k, d in R.edges(keys=True, data=True):
        d["L"] = float(d.get("length", 0)); d["tt"] = float(d.get("travel_time", 0)); d["ways"] = ids(d.get("osmid"))
    g = pd.read_csv(a.graph, dtype={"raw_from": str, "raw_to": str})
    if a.baseline:
        base = pd.read_csv(a.baseline); base = base[base.submap == a.map].set_index(["edge_u", "edge_v"]).static_duration_s
    else:
        base = pd.Series(dtype=float); print("no --baseline: fallback times and routes only, no comparison with the service")
    rows = []
    for r in g.itertuples():
        try:
            p = nx.shortest_path(R, r.raw_from, r.raw_to, weight="L")
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            p = None
        dt, Lc, ws = 0.0, 0.0, set()
        if p:
            for x, y in zip(p, p[1:]):
                d = min(R[x][y].values(), key=lambda e: e["L"])
                hit = [w for w in d["ways"] if w in C]
                if hit:
                    vo, vn = C[hit[0]]; dt += d["L"] / (vn / 3.6) - d["L"] / (vo / 3.6); Lc += d["L"]; ws.add(hit[0])
        s = base.get((r.u, r.v), np.nan)
        rows.append({"u": r.u, "v": r.v, "tt_before": r.osm_tt_s, "tt_after": r.osm_tt_s + dt, "corr_m": Lc, "ways": ";".join(map(str, sorted(ws))),
                     "static": s if s and s > 0 else np.nan, "path_m": r.osm_path_m})
    E = pd.DataFrame(rows); E.to_csv(f"{a.out}/edges_map{a.map}.csv", index=False)
    aff = E[E.corr_m > 0]
    print(f"map {a.map}: {len(E)} supernode edges; {len(aff)} use a corrected way ({aff.corr_m.sum():.0f} m of corrected road, "
          f"{aff.ways.str.split(';').explode().nunique()} of {len(C)} corrected ways in this district)")
    a2 = aff.dropna(subset=["static"])
    if len(a2):
        eb = (a2.tt_before - a2.static).abs(); ea = (a2.tt_after - a2.static).abs()
        print(f"  affected edges with a service static duration: {len(a2)}; |fallback - static| median {eb.median():.1f} s before, "
              f"{ea.median():.1f} s after; closer after on {int((ea < eb).sum())} of {len(a2)}")
        print(a2[["u", "v", "path_m", "corr_m", "tt_before", "tt_after", "static"]].round(1).to_string(index=False))
    # routes
    G = nx.DiGraph()
    for r in E.itertuples():
        if r.tt_before > 0:
            G.add_edge(r.u, r.v, b=r.tt_before, a=r.tt_after, s=(r.static if r.static == r.static else r.tt_before), c=r.corr_m > 0)
    G = G.subgraph(max(nx.strongly_connected_components(G), key=len)).copy()
    affE = {(u, v) for u, v, d in G.edges(data=True) if d["c"]}
    rng = random.Random(a.seed); nodes = sorted(G); tmin = 4 * st.median(d["b"] for _, _, d in G.edges(data=True))
    def route(o, t, w): return nx.dijkstra_path(G, o, t, weight=w)
    def cost(p, w): return sum(G[x][y][w] for x, y in zip(p, p[1:]))
    out = []
    for kind, N in (("random", a.n_random), ("through corrected", a.n_forced)):
        got = tries = 0
        while got < N and tries < 200000:
            tries += 1; o, t = rng.sample(nodes, 2)
            if nx.dijkstra_path_length(G, o, t, weight="b") < tmin:
                continue
            pb, pa = route(o, t, "b"), route(o, t, "a")
            uses = any(e in affE for e in zip(pb, pb[1:])) or any(e in affE for e in zip(pa, pa[1:]))
            if kind != "random" and not uses:
                continue
            got += 1
            out.append({"kind": kind, "o": o, "t": t, "changed": pb != pa, "uses": uses,
                        "est_before": cost(pb, "b"), "est_after_same": cost(pb, "a"), "est_after": cost(pa, "a"),
                        "svc_before_route": cost(pb, "s"), "svc_after_route": cost(pa, "s")})
    O = pd.DataFrame(out); O.to_csv(f"{a.out}/routes_map{a.map}.csv", index=False)
    for kind, x in O.groupby("kind"):
        ch = x[x.changed]
        err_b = (x.est_before - x.svc_before_route).abs() / x.svc_before_route; err_a = (x.est_after - x.svc_after_route).abs() / x.svc_after_route
        print(f"  {kind}: {len(x)} pairs; route uses a corrected edge in {int(x.uses.sum())}; route changes in {len(ch)} "
              f"({100*len(ch)/len(x):.1f}%); estimated trip time change median {100*((x.est_after-x.est_before)/x.est_before).median():+.1f}% "
              f"(on changed routes {100*((ch.est_after-ch.est_before)/ch.est_before).median() if len(ch) else float('nan'):+.1f}%)"
              + (f"; estimate error vs service static, median {100*err_b.median():.1f}% before, {100*err_a.median():.1f}% after; "
                 f"service static time of the chosen route, changed routes: {ch.svc_before_route.sum()/60:.1f} -> {ch.svc_after_route.sum()/60:.1f} min in total"
                 if len(base) else ""))


if __name__ == "__main__":
    main()
