#!/usr/bin/env python3
"""osm_merge.py -- merge several OpenStreetMap exports (.osm XML) into one file, without duplicates.
   python3 osm_merge.py out.osm box1.osm box2.osm ...      (shell wildcards work: python3 osm_merge.py drive_e.osm map__*.osm)"""
import sys, xml.etree.ElementTree as ET
out, files = sys.argv[1], sys.argv[2:]
nodes, ways, rels = {}, {}, {}; b = [90, 180, -90, -180]
for f in files:
    r = ET.parse(f).getroot(); bd = r.find("bounds")
    if bd is not None:
        b = [min(b[0], float(bd.get("minlat"))), min(b[1], float(bd.get("minlon"))), max(b[2], float(bd.get("maxlat"))), max(b[3], float(bd.get("maxlon")))]
    for e in r:
        d = {"node": nodes, "way": ways, "relation": rels}.get(e.tag)
        if d is None: continue
        old = d.get(e.get("id"))
        if old is None or int(e.get("version", "0")) > int(old.get("version", "0")): d[e.get("id")] = e
root = ET.Element("osm", {"version": "0.6", "generator": f"osm_merge.py, {len(files)} files"})
ET.SubElement(root, "bounds", {"minlat": f"{b[0]:.7f}", "minlon": f"{b[1]:.7f}", "maxlat": f"{b[2]:.7f}", "maxlon": f"{b[3]:.7f}"})
for d in (nodes, ways, rels):
    for k in sorted(d, key=int): root.append(d[k])
ET.ElementTree(root).write(out, encoding="utf-8", xml_declaration=True)
miss = sum(1 for w in ways.values() for nd in w.findall("nd") if nd.get("ref") not in nodes)
print(f"{out}: {len(nodes)} nodes, {len(ways)} ways, {len(rels)} relations from {len(files)} files; missing node refs: {miss}")
