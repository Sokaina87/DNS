"""Exécution hors-ligne du pipeline sur une vidéo (temps = temps vidéo)."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd

from dms.calibration import DriverProfile
from dms.config import DMSConfig
from dms.pipeline import DMSPipeline


def iter_frames(path: str, stride: int = 1, max_seconds: float | None = None):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and 1 < fps < 240 else 30.0
    i = 0
    try:
        while True:
            ok = cap.grab()
            if not ok:
                break
            t = i / fps
            if max_seconds is not None and t > max_seconds:
                break
            if i % stride == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                yield t, frame
            i += 1
    finally:
        cap.release()


def calibrate_on(path: str, cfg: DMSConfig, transform: Callable | None = None,
                 skip_s: float = 0.0) -> DriverProfile:
    """Calibration sur les premières secondes d'une vidéo (sujet éveillé)."""
    pipe = DMSPipeline(cfg)
    try:
        for t, frame in iter_frames(path, max_seconds=skip_s + cfg.calibration.duration_s + 30):
            if t < skip_s:
                continue
            if transform is not None:
                frame = transform(frame)
            pipe.process(frame, t)
            if pipe.calib.done:
                return pipe.profile
    finally:
        pipe.close()
    raise RuntimeError(f"Calibration impossible sur {path} (visage non détecté ?)")


def run_video(path: str, cfg: DMSConfig, profile: DriverProfile | None = None,
              transform: Callable | None = None, stride: int = 1,
              max_seconds: float | None = None, out_csv: str | Path | None = None):
    """Retourne (DataFrame image par image, profil utilisé)."""
    pipe = DMSPipeline(cfg, profile=profile)
    rows = []
    try:
        for t, frame in iter_frames(path, stride, max_seconds):
            if transform is not None:
                frame = transform(frame)
            rows.append(pipe.process(frame, t).to_row())
        prof = pipe.profile
    finally:
        pipe.close()
    df = pd.DataFrame(rows)
    if out_csv:
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False, quoting=csv.QUOTE_MINIMAL)
        if prof is not None:
            prof.save(Path(out_csv).with_suffix(".profile.json"))
    return df, prof


# --- Dégradations synthétiques pour l'étude de robustesse --------------------
def low_light(factor: float = 0.35, gamma: float = 1.6, noise_sigma: float = 6.0, seed: int = 0):
    """Simule un faible éclairage : assombrissement non linéaire + bruit capteur."""
    rng = np.random.default_rng(seed)
    lut = np.array([np.clip(255 * factor * (i / 255) ** gamma, 0, 255) for i in range(256)],
                   dtype=np.uint8)

    def f(frame):
        out = cv2.LUT(frame, lut).astype(np.float32)
        if noise_sigma > 0:
            out += rng.normal(0, noise_sigma, out.shape).astype(np.float32)
        return np.clip(out, 0, 255).astype(np.uint8)
    return f


def to_ir_like(frame):
    """Approximation d'une image proche IR : monochrome + contraste local."""
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def compose(*fs):
    def f(frame):
        for g in fs:
            frame = g(frame)
        return frame
    return f
