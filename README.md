# YoJo: low-cost verification and correction of road-map attributes from driving video

Code, question sets, maps and paper source for

> T. Caldeira, M. Khonji, J. Dias, P. U. Lima. *YoJo: Low-Cost Verification and Correction of Road Map Attributes from Driving Video.* 2026 (preprint).

**YoJo** (You Only Jev Once) asks one typed call per dashcam frame. The call goes to **Jev**, a typed decision model, and returns every attribute at once: road type, lanes, speed limit, signs, lights and scene. Each answer comes with a confidence. Where a speed sign is in view, OCR reads it a second time, and a cascade keeps the typed answer above a confidence of 0.9 and the OCR value below it. With a phone GPS track, each frame is placed on an OpenStreetMap way, and the video is compared with the map way by way. The result is a short list of **proposed corrections** (the map says 60, the sign says 80) and **gaps filled** (no limit in the map, sign read). A person confirms each one before it is edited in OSM.

Better map attributes help both kinds of driver. A navigation app takes its speed warnings and arrival times from the map. An autonomous vehicle takes a legal speed bound and its planner's free-flow times from it.

## What is in the repository

| Folder | Contents |
|---|---|
| `src/` | The pipeline: sync, frame selection, typed questions with OCR, map comparison, tables and figures. Each script lists its options in its header. |
| `questions/` | The question set (prompts) of every run, as sent. The ledger keys its answers by the hash of each request. |
| `maps/` | The OpenStreetMap data the paper used (see [Maps](#maps)). |
| `planner/` | What the corrections change for a route planner (Section 7): `yojo_planner_exp.py` and `corrections.csv`, the 13 corrections from drives C, D and E. |
| `paper/` | LaTeX source (`.tex`, `.bib`, `.bbl` for arXiv). The figures are added with the paper. |

## Install

```bash
python3 -m pip install numpy pandas opencv-python matplotlib networkx osmnx requests pillow \
                       rapidocr-onnxruntime ultralytics   # OCR (default engine) and local detections
brew install ffmpeg        # or apt install ffmpeg
```

The typed questions need a key for the Jev API, read from the environment and never stored:

```bash
export TYPESAFE_API_KEY=...
```

Without a key, `drive_probe.py ask --out run --mock` writes made-up answers, so the rest of the pipeline can be tested offline. `drive_probe.py ocr --ocr-engine easyocr` or `tesseract` are alternatives to RapidOCR.

## Reproduce a drive

These are the steps of the paper's Appendix G, for one own drive (video plus phone GPX). Steps 1, 2 and 5 make no model calls.

```bash
cd src
# 1. align the phone GPS with the video, from the stops (writes <video>_track.csv)
python3 gpx_sync.py --video GX010123.MP4 --gpx 20261115-124222.gpx
# 2. candidate frames at 2 fps, local detections, and the frames worth a call
python3 yojo_plan.py extract --video GX010123.MP4 --track GX010123_track.csv --out gp1 --fps 2
python3 yojo_plan.py detect  --out gp1
python3 yojo_plan.py plan    --out gp1 --policy all --dest gp1_full
# 3. the typed questions, OCR as second reader, and the report
python3 drive_probe.py ask    --out gp1_full --model jev-1.14.0 --workers 4
python3 drive_probe.py ocr    --out gp1_full
python3 drive_probe.py report --out gp1_full --smooth-s 1
# 4. the sign frames asked again with the values in use (Appendix E)
python3 sign_frames.py --run gp1_full --out gp1_signs
python3 drive_probe.py ask --out gp1_signs --speeds 10 20 25 30 40 50 60 80 100 120 140
# 5. comparison with OpenStreetMap, on the map the paper used
gunzip -k ../maps/drive_c.osm.gz
python3 yojo_osm.py --track GX010123_track.csv --answers gp1_full/answers.csv --ocr gp1_full/ocr.csv \
                    --frames gp1/candidates.csv --osmxml ../maps/drive_c.osm --out osm_c
# 6. the numbers, tables and figures of the paper, from the run folders
python3 yojo_tables.py all
```

`yojo_osm.py --download` compares against today's map instead of the paper's, which differs where the map has been edited since.

**No new model calls.** Each `ask` appends to `ledger.jsonl` the full request (state, questions and image hash) and the answer. With the released ledger, a rerun reads every answer from it and calls the model only for frames or questions that are not there. The paper's results are reproduced at no cost.

**Cost.** The cost per frame is in the paper's abstract. `yojo_cost.py` gives the cost per drive, per kilometre and per road network from the run summaries.

## The planner experiment

```bash
cd planner
gunzip -k ../maps/map_1_yas_island.graphml.gz
python3 yojo_planner_exp.py --graphml ../maps/map_1_yas_island.graphml --graph ../maps/graph_naive_map1.csv \
                            --corrections corrections.csv --out out
```

This recomputes the free-flow fallback time (OSM length divided by the limit) of the 946 supernode edges of the Yas Island planner graph, with and without the corrections. It then reruns shortest paths for 300 random origin–destination pairs and 150 pairs that pass through a corrected edge.

The paper also compares the fallback with the routing service's static durations. Those come from the Google Routes API and are not redistributed. Pass your own collection with `--baseline`; without it, that comparison is skipped.

## Maps

| File | What it is |
|---|---|
| `maps/drive_c.osm.gz` | OSM export of the boxes around drive C (Yas Island and the approach), downloaded 19 Nov 2026 |
| `maps/drive_d_f.osm.gz` | OSM export along drive D's route, also used for drive F (the same route at night) |
| `maps/drive_e.osm.gz` | OSM export along drive E's route |
| `maps/map_1_yas_island.graphml.gz` | The Yas Island road graph of the planner (osmnx) |
| `maps/graph_naive_map1.csv` | Its supernode graph: 946 edges with OSM length and free-flow time |

`src/osm_merge.py` joins several exported tiles into one file. `src/network_size.py` measures a folder of maps.

The map data is © OpenStreetMap contributors and is available under the [Open Database License](https://opendatacommons.org/licenses/odbl/). The ODbL applies to everything in `maps/`; the MIT licence covers the code only.

## The drives

| Drive | Source | Released |
|---|---|---|
| A, B | Public dashcam videos (YouTube) | No. They are examples of footage used for validation; the paper names them so they can be found. |
| C to F | The authors' own GoPro drives on Yas Island and Abu Dhabi, with a phone GPS track | Yes, separately (link to be added). |

The released drives are cut where they leave and enter private places, with no audio and no camera telemetry or metadata (`src/release_videos.py`). They come with their trimmed tracks, the answers, the OCR readings, the hand labels and the call ledger. Videos, GPX files and `*_track.csv` are never committed here; see `.gitignore`.

## Licence and citation

Code: MIT (`LICENSE`). Map data: ODbL, © OpenStreetMap contributors.

```bibtex
@misc{caldeira2026yojo,
  title  = {{YoJo}: Low-Cost Verification and Correction of Road Map Attributes from Driving Video},
  author = {Caldeira, Tiago and Khonji, Majid and Dias, Jorge and Lima, Pedro U.},
  year   = {2026},
  note   = {Preprint},
  url    = {https://github.com/docilio/yojo}
}
```
