#!/bin/bash
# Drive 2 (GX011471 + any further chapters GX021471, GX031471, ...), phone GPX started with the video.
# GoPro splits long recordings into ~4 GB chapters with no gap: chapter k starts where k-1 ended,
# so its offset against the GPX is the sum of the previous chapters' durations.
set -e
GPX=20261120-153005.gpx
off=0; k=0
for mp4 in GX0?1471.MP4; do
  k=$((k+1)); id=${mp4#GX}; lrv=GL${id%.MP4}.LRV
  dur=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$mp4")
  echo "chapter $k: $mp4  ${dur}s  offset ${off}s"
  python3 gpx_sync.py --video "$lrv" --gpx $GPX --offset $off              # track per chapter (LRV is faster)
  python3 yojo_plan.py extract --video "$mp4" --track "${lrv%.LRV}_track.csv" --out d2_ch$k --fps 2
  python3 yojo_plan.py detect  --out d2_ch$k
  python3 yojo_plan.py plan --out d2_ch$k --policy all --dest d2_ch${k}_full
  off=$(python3 -c "print($off + $dur)")
done
echo "now, for each chapter k:  python3 drive_probe.py ask --out d2_chK_full --workers 4 ; report --smooth-s 1 ; ocr"
