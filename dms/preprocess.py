"""Pré-traitement image : mode nuit (faible éclairage) et entrée caméra infrarouge.

Mode nuit = correction gamma + CLAHE sur la luminance (espace LAB). En mode
"auto", il ne s'active que si la luminance moyenne passe sous un seuil
(avec hystérésis pour éviter le clignotement).
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import PreprocessConfig


def brightness(frame_bgr: np.ndarray) -> float:
    small = cv2.resize(frame_bgr, (80, 60), interpolation=cv2.INTER_AREA)
    gray = small if small.ndim == 2 else cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return float(gray.mean())


class Preprocessor:
    def __init__(self, cfg: PreprocessConfig):
        self.cfg = cfg
        self._clahe = cv2.createCLAHE(clipLimit=cfg.clahe_clip,
                                      tileGridSize=(cfg.clahe_grid, cfg.clahe_grid))
        # sortie = 255 * (entrée/255)^gamma  (gamma < 1 éclaircit les zones sombres)
        self._lut = np.array([((i / 255.0) ** cfg.gamma) * 255 for i in range(256)],
                             dtype=np.uint8)
        self.night_active = cfg.night_mode == "on"

    def __call__(self, frame: np.ndarray) -> tuple[np.ndarray, float, bool]:
        if frame.ndim == 2 or self.cfg.ir_input:
            gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        lum = brightness(frame)

        mode = self.cfg.night_mode
        if mode == "on":
            self.night_active = True
        elif mode == "off":
            self.night_active = False
        else:  # auto avec hystérésis de 10 niveaux
            thr = self.cfg.low_light_threshold
            if self.night_active and lum > thr + 10:
                self.night_active = False
            elif not self.night_active and lum < thr:
                self.night_active = True

        if self.night_active:
            frame = self.enhance(frame)
        return frame, lum, self.night_active

    def enhance(self, frame: np.ndarray) -> np.ndarray:
        frame = cv2.LUT(frame, self._lut)
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = self._clahe.apply(l)
        return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
