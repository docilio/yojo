#!/bin/bash
# Night signs at full resolution (drive F): extract the MP4 only around the 30 places where drive D read a speed sign,
# on the same 0.5 s grid as the low-res frames, then ask the generic questions and run OCR.
#   ./night_hires.sh                 (MP4 chapters GX0?1475.MP4 and night_sign_windows_driveF.csv in this folder)
set -e
OUT=d4hi_full; mkdir -p $OUT/frames
ls GX0?1475.MP4 > /dev/null
if [ $(ls GX0?1475.MP4 | wc -l) -gt 1 ]; then                       # join the chapters losslessly, once
  [ -f GX_1475_full.MP4 ] || { for f in GX0?1475.MP4; do echo "file '$PWD/$f'"; done > chapters.txt; ffmpeg -v error -f concat -safe 0 -i chapters.txt -c copy GX_1475_full.MP4; }
  SRC=GX_1475_full.MP4
else SRC=$(ls GX0?1475.MP4); fi
echo "frame,t_s,path" > $OUT/frames.csv
tail -n +2 night_sign_windows_driveF.csv | while IFS=, read a b lim; do
  t=$a
  while (( $(echo "$t <= $b" | bc -l) )); do
    name=$(printf "hi_%07.1f" $t | tr . _)
    ffmpeg -v error -y -ss $t -i "$SRC" -frames:v 1 -vf "scale='min(1568,iw)':-2" -q:v 2 $OUT/frames/$name.jpg
    echo "$name,$t,$OUT/frames/$name.jpg" >> $OUT/frames.csv
    t=$(echo "$t + 0.5" | bc -l)
  done
done
echo "$(($(wc -l < $OUT/frames.csv)-1)) full-resolution night frames in $OUT"
python3 drive_probe.py ask    --out $OUT --workers 4 --max-calls 1000 --generic
python3 drive_probe.py report --out $OUT --smooth-s 1
python3 drive_probe.py ocr    --out $OUT
