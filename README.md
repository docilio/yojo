# YoJo: low-cost verification and correction of road-map attributes from driving video

Code for "YoJo: Low-Cost Verification and Correction of Road Map Attributes from Driving Video"
(Caldeira, Khonji, Dias, Lima). The pipeline, from a video and a phone GPS track to proposed OpenStreetMap
corrections, is in `paper/` Appendix G (Reproduction); each script in `src/` states its options in its header.

- `src/`        frames, typed questions and cascade (`drive_probe.py`), GPS sync, map matching, OSM comparison, tables
- `planner/`    what the corrections change for the hg-MDP planner (`yojo_planner_exp.py`)
- `questions/`  the question sets of each run, with their hashes
- `paper/`      LaTeX source and figures

The typed model needs an API key in the environment (`TYPESAFE_API_KEY`); with the released call ledger the
results are reproduced without new calls. The drives (video, answers, hand labels, matched tracks) will be
released separately, trimmed for privacy.
