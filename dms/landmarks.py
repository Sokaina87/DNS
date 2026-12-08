"""Détection du visage et des 478 points clés faciaux (MediaPipe Face Mesh).

Deux backends :
  * "tasks"     : MediaPipe Tasks FaceLandmarker (API actuelle, modèle .task téléchargé)
  * "solutions" : ancienne API mp.solutions.face_mesh (si encore présente)
Les deux renvoient un tableau numpy (N, 3) en PIXELS (x, y) + z relatif.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")

# --- Indices Face Mesh -------------------------------------------------------
# Ordre p1..p6 de Soukupová & Čech : coin ext., haut x2, coin int., bas x2
RIGHT_EYE = [33, 160, 158, 133, 153, 144]     # œil droit du sujet (à gauche de l'image)
LEFT_EYE = [362, 385, 387, 263, 373, 380]     # œil gauche du sujet
RIGHT_EYE_CONTOUR = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
LEFT_EYE_CONTOUR = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
# Bouche (lèvres internes) : coins 78/308, paires verticales
MOUTH_CORNERS = (78, 308)
MOUTH_VERTICAL = [(81, 178), (13, 14), (311, 402)]
# Points pour solvePnP : nez, menton, coin ext. œil D, coin ext. œil G, coins bouche
POSE_IDX = [1, 152, 33, 263, 61, 291]


def ensure_model(path: str | Path) -> Path:
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[DMS] Téléchargement du modèle FaceLandmarker → {path}")
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


class FaceLandmarkDetector:
    """Encapsule MediaPipe. `process(frame_bgr, t_s)` → landmarks (N,3) px ou None."""

    def __init__(self, model_path: str | Path = "models/face_landmarker.task",
                 backend: str = "auto", min_conf: float = 0.5):
        import mediapipe as mp
        self._mp = mp
        self.backend = None
        self._last_ts_ms = -1

        if backend in ("auto", "tasks"):
            try:
                from mediapipe.tasks.python import BaseOptions, vision
                model = ensure_model(model_path)
                opts = vision.FaceLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(model)),
                    running_mode=vision.RunningMode.VIDEO,
                    num_faces=1,
                    min_face_detection_confidence=min_conf,
                    min_face_presence_confidence=min_conf,
                    min_tracking_confidence=min_conf,
                )
                self._lm = vision.FaceLandmarker.create_from_options(opts)
                self.backend = "tasks"
            except Exception as exc:  # pragma: no cover - dépend de l'install
                if backend == "tasks":
                    raise
                print(f"[DMS] Backend tasks indisponible ({exc}), essai 'solutions'.")

        if self.backend is None:
            self._fm = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False, max_num_faces=1, refine_landmarks=True,
                min_detection_confidence=min_conf, min_tracking_confidence=min_conf)
            self.backend = "solutions"

    def process(self, frame_bgr: np.ndarray, t_s: float) -> np.ndarray | None:
        h, w = frame_bgr.shape[:2]
        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        if self.backend == "tasks":
            ts_ms = int(round(t_s * 1000))
            if ts_ms <= self._last_ts_ms:           # timestamps strictement croissants
                ts_ms = self._last_ts_ms + 1
            self._last_ts_ms = ts_ms
            img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            res = self._lm.detect_for_video(img, ts_ms)
            if not res.face_landmarks:
                return None
            pts = res.face_landmarks[0]
            arr = np.array([(p.x, p.y, p.z) for p in pts], dtype=np.float32)
        else:
            res = self._fm.process(rgb)
            if not res.multi_face_landmarks:
                return None
            arr = np.array([(p.x, p.y, p.z) for p in res.multi_face_landmarks[0].landmark],
                           dtype=np.float32)
        arr[:, 0] *= w
        arr[:, 1] *= h
        arr[:, 2] *= w
        return arr

    def close(self) -> None:
        if self.backend == "tasks":
            self._lm.close()
        else:
            self._fm.close()
