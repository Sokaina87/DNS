"""Calibration au démarrage : adaptation des seuils à chaque conducteur.

Phase 1 (obligatoire, ~8 s) : regard vers la route, yeux ouverts, bouche fermée.
   → EAR ouvert de référence, MAR au repos, pose de référence (pitch/yaw/roll).
Phase 2 (optionnelle, ~3 s) : yeux fermés.
   → EAR fermé ; le seuil est alors interpolé entre fermé et ouvert, ce qui
     corrige le biais des lunettes / yeux bridés / angle de caméra.
Les statistiques sont robustes (médiane, MAD) pour ignorer les clignements.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

from .config import CalibrationConfig


@dataclass
class DriverProfile:
    name: str = "default"
    ear_open: float = 0.30
    ear_closed: float | None = None
    ear_thr: float = 0.21
    mar_rest: float = 0.05
    mar_thr: float = 0.50
    pitch0: float = 0.0
    yaw0: float = 0.0
    roll0: float = 0.0
    pitch_delta: float = 15.0
    roll_delta: float = 18.0
    n_samples: int = 0

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "DriverProfile":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


def _mad(x: np.ndarray) -> float:
    return float(np.median(np.abs(x - np.median(x)))) * 1.4826


def fit_profile(neutral: np.ndarray, cfg: CalibrationConfig, closed: np.ndarray | None = None,
                name: str = "default") -> DriverProfile:
    """neutral/closed : tableaux (n, 5) colonnes [ear, mar, pitch, yaw, roll]."""
    neutral = np.asarray(neutral, dtype=float)
    neutral = neutral[~np.isnan(neutral).any(axis=1)]
    if len(neutral) == 0:
        raise ValueError("Aucun échantillon de calibration valide (visage non détecté ?)")
    ear, mar = neutral[:, 0], neutral[:, 1]
    # On écarte les clignements : on garde les EAR au-dessus du 20e percentile
    ear_open = float(np.median(ear[ear >= np.percentile(ear, 20)]))

    ear_closed = None
    if closed is not None and len(closed) >= 5:
        c = np.asarray(closed, dtype=float)[:, 0]
        c = c[~np.isnan(c)]
        if len(c) and np.median(c) < ear_open * 0.9:
            ear_closed = float(np.median(c))
    if ear_closed is not None:
        ear_thr = ear_closed + cfg.ear_interp * (ear_open - ear_closed)
    else:
        ear_thr = cfg.ear_ratio * ear_open
    ear_thr = float(np.clip(ear_thr, cfg.ear_abs_min, cfg.ear_abs_max))

    mar_rest = float(np.median(mar))
    mar_thr = max(cfg.mar_abs_min, mar_rest + max(cfg.mar_margin, cfg.mar_mad_k * _mad(mar)))

    pitch0, yaw0, roll0 = (float(np.median(neutral[:, k])) for k in (2, 3, 4))
    # Écart toléré élargi si la pose de référence est elle-même bruitée
    pitch_delta = max(cfg.pitch_delta_deg, 4 * _mad(neutral[:, 2]))
    roll_delta = max(cfg.roll_delta_deg, 4 * _mad(neutral[:, 4]))

    return DriverProfile(name=name, ear_open=ear_open, ear_closed=ear_closed, ear_thr=ear_thr,
                         mar_rest=mar_rest, mar_thr=float(mar_thr), pitch0=pitch0, yaw0=yaw0,
                         roll0=roll0, pitch_delta=float(pitch_delta),
                         roll_delta=float(roll_delta), n_samples=len(neutral))


class Calibrator:
    """Machine à états temporelle utilisée en direct et en hors-ligne."""

    NEUTRAL, PAUSE, CLOSED, DONE = "neutral", "pause", "closed", "done"

    def __init__(self, cfg: CalibrationConfig, with_closed_eyes: bool = False,
                 name: str = "default"):
        self.cfg = cfg
        self.with_closed = with_closed_eyes
        self.name = name
        self.reset()

    def reset(self) -> None:
        self.phase = self.NEUTRAL
        self.t0 = None
        self.neutral: list = []
        self.closed: list = []
        self.profile: DriverProfile | None = None

    @property
    def done(self) -> bool:
        return self.phase == self.DONE

    def progress(self, t: float) -> float:
        if self.t0 is None:
            return 0.0
        if self.phase == self.NEUTRAL:
            return min(1.0, (t - self.t0) / self.cfg.duration_s)
        if self.phase == self.CLOSED:
            return min(1.0, (t - self.t0) / self.cfg.closed_eyes_duration_s)
        return 1.0

    def instruction(self) -> str:
        return {
            self.NEUTRAL: "CALIBRATION : regardez la route, yeux ouverts, bouche fermee",
            self.PAUSE: "Preparez-vous a FERMER les yeux...",
            self.CLOSED: "CALIBRATION : gardez les yeux FERMES",
            self.DONE: "Calibration terminee",
        }[self.phase]

    def feed(self, t: float, sample: tuple | None) -> bool:
        """sample = (ear, mar, pitch, yaw, roll) ou None si pas de visage. Retourne done."""
        if self.done:
            return True
        if self.t0 is None:
            self.t0 = t
        if self.phase == self.NEUTRAL:
            if sample is not None:
                self.neutral.append(sample)
            if t - self.t0 >= self.cfg.duration_s and len(self.neutral) >= self.cfg.min_samples:
                if self.with_closed:
                    self.phase, self.t0 = self.PAUSE, t
                else:
                    self._finish()
        elif self.phase == self.PAUSE:
            if t - self.t0 >= 1.5:
                self.phase, self.t0 = self.CLOSED, t
        elif self.phase == self.CLOSED:
            if sample is not None:
                self.closed.append(sample)
            if t - self.t0 >= self.cfg.closed_eyes_duration_s:
                self._finish()
        return self.done

    def _finish(self) -> None:
        closed = np.array(self.closed) if self.closed else None
        # On ignore la 1re demi-seconde de la phase "yeux fermés" (temps de réaction)
        if closed is not None and len(closed) > 10:
            closed = closed[len(closed) // 6:]
        self.profile = fit_profile(np.array(self.neutral), self.cfg, closed, self.name)
        self.phase = self.DONE
