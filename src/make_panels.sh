#!/bin/bash
# Evidence figures from the existing runs (run in the folder with d2lrv*, d3lrv*, d4lrv*, osm_d2, osm_d3, gp1*).
set -e
P="python3 yojo_panel.py"
# 1. drive D: the two proposals, the agreeing 140 sign and the exit-ramp 40, under D's map comparison
$P case --top osm_d2/osm_vs_video.png --answers d2lrv_full/answers.csv --frames d2lrv/candidates.csv \
   --ids c_002666 c_002770 c_002244 c_001544 \
   --labels "22:12 sign 80, OSM 60" "23:04 sign 80, OSM 40" "18:41 sign 140 = OSM" "12:51 exit-ramp 40" --out case_D.jpg
# 2. drive E: the street tagged 40 and signed 60, and the 30/40 street
$P case --top osm_d3/osm_vs_video.png --answers d3lrv_full/answers.csv --frames d3lrv/candidates.csv \
   --ids c_000072 c_000179 c_002051 --labels "0:35 sign 60, OSM 40" "1:29 sign 60, OSM 40" "17:05 sign 40, OSM 30" --out case_E.jpg
# 3. day against night at the same places: the 140 km/h signs, the speed cameras, and night 'lights' on the motorway
$P pairs --answers d2lrv_full/answers.csv d4lrv_full/answers.csv --frames d2lrv/candidates.csv d4lrv/candidates.csv \
   --label day night --limit 140 --n 3 --out pairs_DF_140.jpg
$P pairs --answers d2lrv_full/answers.csv d4lrv_full/answers.csv --frames d2lrv/candidates.csv d4lrv/candidates.csv \
   --label day night --event has_speed_camera --road motorway --n 3 --out pairs_DF_cameras.jpg
$P pairs --answers d4lrv_full/answers.csv d2lrv_full/answers.csv --frames d4lrv/candidates.csv d2lrv/candidates.csv \
   --label night day --event traffic_light=red --road motorway --n 4 --out pairs_FD_lights.jpg
# 4. galleries of sign crops: confident readings, and the ones OCR disagrees with
$P gallery --answers d2lrv_full/answers.csv --frames d2lrv/candidates.csv --ocr d2lrv_full/ocr.csv --pick confident --n 12 --out gallery_D_confident.jpg
$P gallery --answers d2lrv_full/answers.csv --frames d2lrv/candidates.csv --ocr d2lrv_full/ocr.csv --pick disagree --n 8 --out gallery_D_disagree.jpg
$P gallery --answers gp1_full/answers.csv --frames gp1/candidates.csv --ocr gp1_full/ocr.csv --pick disagree --n 8 --out gallery_C_disagree.jpg
