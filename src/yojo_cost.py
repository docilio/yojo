#!/usr/bin/env python3
"""
yojo_cost.py -- cost of YoJo per drive, per kilometre and per road network, from the run summaries.
  python3 yojo_cost.py                      (uses the figures of the study below; edit RUNS to add drives)
Price: 0.042 USD per million input tokens (Jev 1.14, as billed in the runs).
"""
PRICE = 0.3318 / 7.901180          # USD per million input tokens, from the drive C bill
RUNS = [  # drive, frames, tokens per frame, USD, km (None: no GPS), setting
    ("B", 1486, 3325, 0.21, None, "public, 640p, 1 fps, 46 q"),
    ("C", 1252, 6311, 0.33, 8.7, "own, up to 1568 px, 2 fps, 46 q"),
    ("D", 2939, 3674, 0.4535, 36.8, "own, 768 px, 2 fps, 46 q"),
    ("E", 2090, 3674, 0.3225, 16.7, "own, 768 px, 2 fps, 46 q, night"),
    ("F", 2856, 3154, 0.3783, 37.0, "own, 768 px, 2 fps, 31 generic q, night"),
    ("F full-res signs", 390, 5842, 0.0957, None, "6 s around 30 known signs"),
]
def per_call(tokens): return tokens * PRICE / 1e6
print(f"price {PRICE:.4f} USD per million tokens; one 768 px frame with 46 questions = {per_call(3674)*1000:.3f} mUSD, generic 31 = {per_call(3154)*1000:.3f} mUSD")
print(f"{'run':18s}{'frames':>8s}{'tok/frame':>10s}{'USD':>8s}{'km':>7s}{'USD/km':>8s}{'frames/km':>10s}  setting")
for r, n, tok, usd, km, s in RUNS:
    print(f"{r:18s}{n:8d}{tok:10d}{usd:8.3f}{(km or 0):7.1f}{(usd/km if km else float('nan')):8.4f}{(n/km if km else float('nan')):10.0f}  {s}")
# policies per km (drive D speeds: 2939 frames over 36.8 km at 2 fps)
fpk = 2939 / 36.8
pol = [("2 fps (all frames, as run)", fpk), ("1 fps (every second frame keeps all events)", fpk / 2), ("one call every 25 m", 40), ("one call every 50 m", 20)]
print("\nper km, 768 px:")
for name, calls in pol:
    print(f"  {name:48s} {calls:5.0f} calls/km  46 q {calls*per_call(3674):.4f} USD/km   generic {calls*per_call(3154):.4f} USD/km")
# networks: Yas Island extract 356 km of directed edges (each direction counted), seven districts 14,813 edges x 97 m
for name, km in (("Yas Island, both directions", 356), ("seven Abu Dhabi districts, both directions", 14813 * 0.097)):
    print(f"\n{name}: {km:.0f} km")
    for pname, calls in pol:
        print(f"  {pname:48s} generic {km*calls*per_call(3154):7.2f} USD   46 q {km*calls*per_call(3674):7.2f} USD")
