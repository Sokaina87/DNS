"""Mesure de la cadence (exigence ≥ 15 images/s) et du coût de chaque étape.

python tools/benchmark_fps.py --source video.mp4 [--eye-model cnn] [--night on]
python tools/benchmark_fps.py --source 0 --seconds 30      # webcam
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dms.config import load_config  # noqa: E402
from dms.pipeline import DMSPipeline  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0")
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--eye-model", choices=["ear", "cnn"], default="ear")
    ap.add_argument("--night", choices=["auto", "on", "off"], default="off")
    a = ap.parse_args()
    cfg = load_config()
    cfg.eye_model = a.eye_model
    cfg.preprocess.night_mode = a.night
    cfg.calibration.duration_s = 2.0
    cfg.calibration.min_samples = 10
    src = int(a.source) if a.source.isdigit() else a.source
    cap = cv2.VideoCapture(src)
    pipe = DMSPipeline(cfg)
    tims, t0 = [], time.perf_counter()
    while time.perf_counter() - t0 < a.seconds:
        ok, frame = cap.read()
        if not ok:
            break
        r = pipe.process(frame, time.perf_counter() - t0)
        if not r.calibrating:
            tims.append(r.timings)
    cap.release()
    pipe.close()
    if not tims:
        raise SystemExit("Pas assez d'images.")
    print(f"Résolution {frame.shape[1]}x{frame.shape[0]} · modèle yeux {a.eye_model} · nuit {a.night}")
    for k in ("pre", "mesh", "cnn", "total"):
        v = np.array([t.get(k, np.nan) for t in tims], float)
        if np.isnan(v).all():
            continue
        print(f"  {k:6s} moyenne {np.nanmean(v):6.2f} ms   p95 {np.nanpercentile(v, 95):6.2f} ms")
    tot = np.array([t["total"] for t in tims])
    print(f"Cadence de traitement possible : {1000 / tot.mean():.1f} img/s "
          f"(p95 {1000 / np.percentile(tot, 95):.1f}) — objectif ≥ 15")


if __name__ == "__main__":
    main()
