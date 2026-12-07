#!/usr/bin/env python3
"""
local_bench.py -- what it takes to do locally what Jev did today.

Times, on this machine, the classical/local modules that cover parts of the 46-question set:
  YOLOv8 n/s/m (COCO: person, car, bus, truck, motorcycle, traffic light, stop sign)
  tesseract OCR on a sign-sized crop
  Lucas-Kanade and Farneback optical flow on a frame pair
and reports: ms per frame per module, device, threads, the wall time for the day's workload
(1,875 labelled frames + 1,494 frame pairs), and which typed questions each module replaces.

Usage
  pip install ultralytics pytesseract opencv-python
  python3 local_bench.py --frames run5/frames --n 60 --device auto      # auto: cuda > mps > cpu
  python3 local_bench.py --frames run5/frames --n 60 --device cpu --threads 8
Writes bench.json next to the frames.
"""
import argparse, glob, json, os, platform, subprocess, time
from pathlib import Path

import numpy as np

WORKLOAD = {"labelled_frames": 1875, "frame_pairs": 1494, "jev_requests": 3385, "jev_tokens": 10_981_350, "jev_usd": 0.47,
            "jev_ms_median": 350, "jev_workers": 8}
# which of the 46 typed questions a local module can stand in for
COVERS = {
    "yolo": ["traffic_light", "has_stop", "vehicle_ahead", "vehicle_ahead_box", "pedestrians", "traffic_density (count proxy)"],
    "ocr": ["speed_limit (after a sign crop)", "dest_* x12 (after a direction-sign crop)"],
    "flow": ["moving", "speed (relative index only)"],
    "not covered without extra models": ["road_type", "lanes_dir", "divided", "lane_change_ok", "surface", "sign_main (needs sign classifier)",
                                         "has_give_way/warning/parking/no_stopping/speed_camera (sign classifier)", "sign_colour", "roundabout",
                                         "ped_crossing", "works_or_cones", "daylight", "weather", "visibility", "landmark", "environment", "yas_mall_text"],
}


def pick_device(req):
    import torch
    if req != "auto":
        return req
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True); ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--device", default="auto"); ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--models", nargs="+", default=["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"])
    a = ap.parse_args()
    import cv2, torch
    if a.threads: torch.set_num_threads(a.threads); cv2.setNumThreads(a.threads)
    frames = sorted(glob.glob(os.path.join(a.frames, "*.jpg")))[: a.n]
    assert len(frames) >= 2, "need frames"
    dev = pick_device(a.device)
    info = {"machine": platform.machine(), "system": platform.system(), "cpu": platform.processor() or "", "cores": os.cpu_count(),
            "torch_threads": torch.get_num_threads(), "device": dev, "frames_timed": len(frames),
            "frame_size": cv2.imread(frames[0]).shape[:2][::-1]}
    try:
        if dev == "cuda": info["gpu"] = torch.cuda.get_device_name(0)
        elif platform.system() == "Darwin": info["cpu"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    except Exception:
        pass
    res = {"info": info, "ms_per_frame": {}, "workload_wall_s": {}}

    # ---- YOLO
    from ultralytics import YOLO
    for name in a.models:
        try:
            m = YOLO(name)
            m.predict(frames[0], verbose=False, imgsz=640, device=dev)
            t0 = time.perf_counter()
            for f in frames:
                m.predict(f, verbose=False, imgsz=640, device=dev, classes=[0, 2, 3, 5, 7, 9, 11])
            ms = (time.perf_counter() - t0) / len(frames) * 1000
            res["ms_per_frame"][name] = round(ms, 1)
            res["workload_wall_s"][name] = round(ms / 1000 * WORKLOAD["labelled_frames"], 1)
            print(f"{name:12s} {ms:7.1f} ms/frame on {dev}")
        except Exception as e:
            print(name, "failed:", str(e)[:120])

    # ---- OCR on a sign-sized crop (RapidOCR, pip-only; upscaled x3 as in drive_probe ocr)
    try:
        from rapidocr_onnxruntime import RapidOCR
        import rapidocr_onnxruntime as _r
        eng = RapidOCR()
        im = cv2.imread(frames[0]); H, W = im.shape[:2]; crop = im[H // 3: H // 3 + 70, W // 2 - 60: W // 2 + 60]
        crop = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_LANCZOS4)
        eng(crop)
        t0 = time.perf_counter()
        for _ in range(10): eng(crop)
        ms = (time.perf_counter() - t0) / 10 * 1000
        res["ms_per_frame"]["rapidocr_crop"] = round(ms, 1); res["info"]["rapidocr"] = getattr(_r, "__version__", "?")
        print(f"rapidocr     {ms:7.1f} ms/crop (v{res['info']['rapidocr']})")
    except Exception as e:
        print("rapidocr failed:", str(e)[:120], "(pip install rapidocr-onnxruntime)")

    # ---- optical flow on a pair
    g0 = cv2.cvtColor(cv2.imread(frames[0]), cv2.COLOR_BGR2GRAY); g1 = cv2.cvtColor(cv2.imread(frames[1]), cv2.COLOR_BGR2GRAY)
    t0 = time.perf_counter()
    for _ in range(20):
        p = cv2.goodFeaturesToTrack(g0, 200, 0.01, 5); cv2.calcOpticalFlowPyrLK(g0, g1, p, None)
    ms_lk = (time.perf_counter() - t0) / 20 * 1000
    t0 = time.perf_counter()
    for _ in range(5): cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 3, 21, 3, 5, 1.2, 0)
    ms_fb = (time.perf_counter() - t0) / 5 * 1000
    res["ms_per_frame"]["lk_flow_pair"] = round(ms_lk, 1); res["ms_per_frame"]["farneback_pair"] = round(ms_fb, 1)
    res["workload_wall_s"]["lk_flow_pairs"] = round(ms_lk / 1000 * WORKLOAD["frame_pairs"], 1)
    print(f"LK flow      {ms_lk:7.1f} ms/pair    Farneback {ms_fb:7.1f} ms/pair")

    # ---- Jev reference for the same workload
    j = WORKLOAD
    res["jev"] = {"requests": j["jev_requests"], "tokens": j["jev_tokens"], "usd": j["jev_usd"],
                  "wall_s_sequential": round(j["jev_requests"] * j["jev_ms_median"] / 1000, 1),
                  "wall_s_with_workers": round(j["jev_requests"] * j["jev_ms_median"] / 1000 / j["jev_workers"], 1),
                  "usd_per_request": round(j["jev_usd"] / j["jev_requests"], 6)}
    res["coverage"] = COVERS
    out = Path(a.frames).parent / "bench.json"; out.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("info", "ms_per_frame", "workload_wall_s", "jev")}, indent=2)); print("->", out)


if __name__ == "__main__":
    main()
