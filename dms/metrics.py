"""Indicateurs géométriques instantanés : EAR, MAR et pose de la tête."""
from __future__ import annotations

import cv2
import numpy as np

from .landmarks import LEFT_EYE, RIGHT_EYE, MOUTH_CORNERS, MOUTH_VERTICAL, POSE_IDX


def _d(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a[:2] - b[:2]))


def eye_aspect_ratio(pts: np.ndarray, idx: list[int]) -> float:
    """EAR = (|p2-p6| + |p3-p5|) / (2 |p1-p4|)   (Soukupová & Čech, 2016)."""
    p1, p2, p3, p4, p5, p6 = (pts[i] for i in idx)
    horiz = _d(p1, p4)
    if horiz < 1e-6:
        return 0.0
    return (_d(p2, p6) + _d(p3, p5)) / (2.0 * horiz)


def ears(pts: np.ndarray) -> tuple[float, float]:
    return eye_aspect_ratio(pts, LEFT_EYE), eye_aspect_ratio(pts, RIGHT_EYE)


def mouth_aspect_ratio(pts: np.ndarray) -> float:
    """MAR = moyenne des 3 ouvertures verticales internes / largeur de la bouche."""
    horiz = _d(pts[MOUTH_CORNERS[0]], pts[MOUTH_CORNERS[1]])
    if horiz < 1e-6:
        return 0.0
    vert = np.mean([_d(pts[a], pts[b]) for a, b in MOUTH_VERTICAL])
    return float(vert / horiz)


# Modèle 3D générique (mm) dans le repère caméra OpenCV (x droite, y bas, z avant)
# pour les points POSE_IDX = nez, menton, œil D ext., œil G ext., bouche D, bouche G.
MODEL_3D = np.array([
    (0.0, 0.0, 0.0),          # 1   bout du nez
    (0.0, 330.0, 65.0),       # 152 menton
    (-225.0, -170.0, 135.0),  # 33  coin externe œil droit (gauche image)
    (225.0, -170.0, 135.0),   # 263 coin externe œil gauche
    (-150.0, 150.0, 125.0),   # 61  coin bouche droit
    (150.0, 150.0, 125.0),    # 291 coin bouche gauche
], dtype=np.float64)


class HeadPoseEstimator:
    """Estimation de pose par PnP (cv2.solvePnP) → (pitch, yaw, roll) en degrés.

    pitch > 0 : tête qui s'incline vers le bas ; roll : inclinaison latérale.
    Seuls les écarts à la pose de calibration sont exploités ensuite, ce qui
    rend la méthode peu sensible au modèle 3D générique.
    """

    EYE_SPAN_MM = 450.0   # distance entre coins externes des yeux dans MODEL_3D

    def estimate(self, pts: np.ndarray, frame_shape) -> tuple[float, float, float]:
        h, w = frame_shape[:2]
        f = float(w)
        cam = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], dtype=np.float64)
        img_pts = np.array([pts[i][:2] for i in POSE_IDX], dtype=np.float64)
        dist = np.zeros(4)
        # Initialisation à chaque image sur une pose FRONTALE plausible (distance estimée
        # par l'écart inter-oculaire). Sans cela, le PnP peut converger vers la solution
        # « miroir » (roulis ≈ 180°) et y rester si l'on réutilise la pose précédente.
        eye_px = max(float(np.linalg.norm(img_pts[2] - img_pts[3])), 1.0)
        z0 = f * self.EYE_SPAN_MM / eye_px
        nose = img_pts[0]
        tvec0 = np.array([[(nose[0] - w / 2) * z0 / f], [(nose[1] - h / 2) * z0 / f], [z0]])
        ok, rvec, tvec = cv2.solvePnP(MODEL_3D, img_pts, cam, dist, rvec=np.zeros((3, 1)),
                                      tvec=tvec0, useExtrinsicGuess=True,
                                      flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok or tvec[2, 0] <= 0:
            return float("nan"), float("nan"), float("nan")
        rmat, _ = cv2.Rodrigues(rvec)
        angles, *_ = cv2.RQDecomp3x3(rmat)
        # Repère caméra (y vers le bas) : rotation +x = normale du visage vers le bas
        # → pitch positif = tête qui tombe (vérifié par tests/test_metrics.py)
        pitch, yaw, roll = (wrap_deg(float(a)) for a in angles)
        return pitch, yaw, roll

    def reset(self) -> None:  # conservé pour compatibilité (l'estimateur est sans état)
        pass


def wrap_deg(a: float) -> float:
    """Ramène un angle (ou un écart d'angles) dans ]-180, 180]."""
    return (a + 180.0) % 360.0 - 180.0
