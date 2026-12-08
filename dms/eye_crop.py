"""Extraction de vignettes d'yeux alignées (pour le classifieur CNN)."""
from __future__ import annotations

import cv2
import numpy as np

from .landmarks import LEFT_EYE, RIGHT_EYE

EYE_SIZE = 64


def crop_eye(gray: np.ndarray, pts: np.ndarray, idx: list[int], size: int = EYE_SIZE,
             scale: float = 1.7) -> np.ndarray:
    """Vignette carrée size×size centrée sur l'œil, redressée selon la ligne des coins."""
    a, b = pts[idx[0]][:2], pts[idx[3]][:2]
    center = (a + b) / 2.0
    width = float(np.linalg.norm(b - a))
    side = max(width * scale, 8.0)
    angle = float(np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0])))
    if angle > 90:
        angle -= 180
    elif angle < -90:
        angle += 180
    M = cv2.getRotationMatrix2D((float(center[0]), float(center[1])), angle, size / side)
    M[0, 2] += size / 2.0 - center[0]
    M[1, 2] += size / 2.0 - center[1]
    return cv2.warpAffine(gray, M, (size, size), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def crop_both_eyes(frame_bgr: np.ndarray, pts: np.ndarray, size: int = EYE_SIZE):
    gray = frame_bgr if frame_bgr.ndim == 2 else cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return crop_eye(gray, pts, LEFT_EYE, size), crop_eye(gray, pts, RIGHT_EYE, size)
