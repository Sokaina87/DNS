"""Alertes graduées : visuelles (niveaux 1-3) puis sonores (niveaux 2-3).

Niveau 0 NORMAL    : rien
Niveau 1 VIGILANCE : bandeau jaune
Niveau 2 ALERTE    : bandeau orange clignotant + bip périodique
Niveau 3 DANGER    : écran encadré rouge + alarme rapide et aiguë
"""
from __future__ import annotations

import sys
import threading
import time

import cv2
import numpy as np

from .config import AlertConfig

LEVEL_COLORS = [(80, 200, 80), (0, 215, 255), (0, 140, 255), (0, 0, 255)]   # BGR
LEVEL_NAMES = ["NORMAL", "VIGILANCE", "ALERTE", "DANGER"]
LEVEL_MSGS = ["", "Signes de fatigue : restez attentif",
              "Fatigue detectee : faites une pause", "REVEILLEZ-VOUS ! Arretez-vous"]


def _beep(freq: int, ms: int) -> None:
    if sys.platform.startswith("win"):
        import winsound
        winsound.Beep(int(freq), int(ms))
    else:
        sys.stdout.write("\a")
        sys.stdout.flush()
        time.sleep(ms / 1000)


class SoundAlarm:
    """Thread non bloquant : le traitement vidéo n'est jamais ralenti par le son."""

    def __init__(self, cfg: AlertConfig):
        self.cfg = cfg
        self.level = 0
        self.muted = not cfg.sound
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def set_level(self, level: int) -> None:
        self.level = level

    def _run(self) -> None:
        c = self.cfg
        while not self._stop.is_set():
            lvl = 0 if self.muted else self.level
            if lvl >= 3:
                _beep(c.beep_freq_l3, c.beep_ms_l3)
                self._stop.wait(c.period_l3_s)
            elif lvl == 2:
                _beep(c.beep_freq_l2, c.beep_ms_l2)
                self._stop.wait(c.period_l2_s)
            else:
                self._stop.wait(0.05)

    def close(self) -> None:
        self._stop.set()


def draw_overlay(frame: np.ndarray, r, profile=None, calib_msg: str | None = None,
                 calib_progress: float = 0.0, muted: bool = False) -> np.ndarray:
    """Dessine les points du visage, les indicateurs, la jauge de score et l'alerte."""
    out = frame
    h, w = out.shape[:2]
    if r.landmarks is not None:
        from .landmarks import LEFT_EYE_CONTOUR, RIGHT_EYE_CONTOUR
        eye_col = (0, 0, 255) if r.eye_closed else (0, 255, 0)
        for idx in (LEFT_EYE_CONTOUR, RIGHT_EYE_CONTOUR):
            poly = r.landmarks[idx, :2].astype(np.int32)
            cv2.polylines(out, [poly], True, eye_col, 1, cv2.LINE_AA)
        mouth = r.landmarks[[78, 81, 13, 311, 308, 402, 14, 178], :2].astype(np.int32)
        cv2.polylines(out, [mouth], True, (255, 0, 255) if r.mouth_open else (255, 200, 0),
                      1, cv2.LINE_AA)

    # Panneau d'information
    panel = out.copy()
    cv2.rectangle(panel, (0, 0), (270, 230), (20, 20, 20), -1)
    cv2.addWeighted(panel, 0.55, out, 0.45, 0, out)
    lines = [f"FPS {r.fps:5.1f}   lum {r.brightness:5.1f}{'  NUIT' if r.night else ''}"]
    if r.face:
        thr = f"/{profile.ear_thr:.2f}" if profile else ""
        mthr = f"/{profile.mar_thr:.2f}" if profile else ""
        lines += [f"EAR  {r.ear:.3f}{thr}  {'FERME' if r.eye_closed else ''}",
                  f"MAR  {r.mar:.3f}{mthr}",
                  f"Tete  pitch {r.pitch_dev:+5.1f}  roll {r.roll_dev:+5.1f}"]
    else:
        lines += ["VISAGE NON DETECTE", "", ""]
    ind = r.indicators
    if ind is not None:
        lines += [f"PERCLOS {100 * ind.perclos:4.1f} %   ferm. {ind.closure_dur:3.1f}s",
                  f"Baillements {ind.yawn_count}   Hochements {ind.nod_count}",
                  f"Clignements {ind.blink_rate:4.1f}/min",
                  f"Modele yeux : {r.eye_source}{'   (muet)' if muted else ''}"]
    for i, s in enumerate(lines):
        cv2.putText(out, s, (8, 22 + 25 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255),
                    1, cv2.LINE_AA)

    if calib_msg:
        cv2.rectangle(out, (0, h - 70), (w, h), (60, 30, 0), -1)
        cv2.putText(out, calib_msg, (10, h - 42), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1, cv2.LINE_AA)
        cv2.rectangle(out, (10, h - 25), (10 + int((w - 20) * calib_progress), h - 12),
                      (0, 200, 255), -1)
        return out

    # Jauge de score
    x0, y0, bw, bh = w - 40, 20, 22, h - 120
    cv2.rectangle(out, (x0, y0), (x0 + bw, y0 + bh), (200, 200, 200), 1)
    fill = int(bh * min(r.score, 100) / 100)
    cv2.rectangle(out, (x0 + 1, y0 + bh - fill), (x0 + bw - 1, y0 + bh - 1),
                  LEVEL_COLORS[r.level], -1)
    cv2.putText(out, f"{r.score:3.0f}", (x0 - 8, y0 + bh + 20), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 1, cv2.LINE_AA)

    # Alerte visuelle graduée
    lvl = r.level
    blink_on = int(time.time() * 4) % 2 == 0
    if lvl >= 1 and (lvl < 2 or blink_on or lvl == 3):
        col = LEVEL_COLORS[lvl]
        cv2.rectangle(out, (0, h - 60), (w, h), col, -1)
        cv2.putText(out, f"{LEVEL_NAMES[lvl]} - {LEVEL_MSGS[lvl]}", (12, h - 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    if lvl == 3:
        thick = 14 if blink_on else 6
        cv2.rectangle(out, (0, 0), (w - 1, h - 1), (0, 0, 255), thick)
    if r.indicators is not None and r.indicators.face_lost_dur > 0:
        cv2.putText(out, f"Visage perdu depuis {r.indicators.face_lost_dur:.1f}s",
                    (w // 2 - 140, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
    return out
