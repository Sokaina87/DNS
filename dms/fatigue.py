"""Indicateurs temporels (PERCLOS, bâillements, hochements) et score de fatigue.

Tout est indexé par le TEMPS (secondes) et non par le numéro d'image : les
résultats restent valides quelle que soit la cadence (15, 25, 30 fps...).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .calibration import DriverProfile
from .config import IndicatorConfig, ScoreConfig


def _clip01(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


@dataclass
class Indicators:
    perclos: float = 0.0
    closure_dur: float = 0.0
    blink_rate: float = 0.0          # clignements / min
    yawning: bool = False
    yawn_count: int = 0              # dans la fenêtre
    head_down: bool = False
    head_down_dur: float = 0.0
    nod_count: int = 0               # dans la fenêtre
    face_lost_dur: float = 0.0
    events: list = field(default_factory=list)   # événements apparus à cette image


class IndicatorTracker:
    def __init__(self, cfg: IndicatorConfig):
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self._closed_hist: deque = deque()   # (t, dt, closed)
        self._closed_sum = 0.0
        self._total_sum = 0.0
        self._closure_start = None
        self._blinks: deque = deque()
        self._mouth_start = None
        self._yawn_registered = False
        self._yawns: deque = deque()
        self._head_start = None
        self._nod_registered = False
        self._nods: deque = deque()
        self._face_lost_start = None
        self._last_t = None

    def update(self, t: float, face: bool, eye_closed: bool, mouth_open: bool,
               head_down: bool) -> Indicators:
        c = self.cfg
        ind = Indicators()
        dt = 0.0 if self._last_t is None else min(max(t - self._last_t, 0.0), 0.5)
        self._last_t = t

        # --- Perte du visage ----------------------------------------------
        if not face:
            if self._face_lost_start is None:
                self._face_lost_start = t
            ind.face_lost_dur = t - self._face_lost_start
            # Si la tête était déjà penchée, on considère qu'elle est tombée
            head_down = self._head_start is not None
            eye_closed = False
            mouth_open = False
        else:
            self._face_lost_start = None

        # --- PERCLOS (fenêtre glissante pondérée par dt) -------------------
        if face:
            self._closed_hist.append((t, dt, eye_closed))
            self._total_sum += dt
            self._closed_sum += dt if eye_closed else 0.0
        while self._closed_hist and t - self._closed_hist[0][0] > c.perclos_window_s:
            _, odt, oc = self._closed_hist.popleft()
            self._total_sum -= odt
            self._closed_sum -= odt if oc else 0.0
        if self._total_sum >= c.perclos_min_window_s:
            ind.perclos = max(0.0, self._closed_sum / self._total_sum)

        # --- Fermeture continue / clignements -----------------------------
        if face and eye_closed:
            if self._closure_start is None:
                self._closure_start = t
            ind.closure_dur = t - self._closure_start
        elif face and self._closure_start is not None:
            dur = t - self._closure_start
            if dur < c.slow_closure_s:
                self._blinks.append(t)
                ind.events.append(("blink", dur))
            else:
                ind.events.append(("slow_closure", dur))
            self._closure_start = None
        while self._blinks and t - self._blinks[0] > c.blink_window_s:
            self._blinks.popleft()
        ind.blink_rate = len(self._blinks) * 60.0 / c.blink_window_s

        # --- Bâillements ---------------------------------------------------
        if mouth_open:
            if self._mouth_start is None:
                self._mouth_start, self._yawn_registered = t, False
            if not self._yawn_registered and t - self._mouth_start >= c.yawn_min_duration_s:
                self._yawns.append(t)
                self._yawn_registered = True
                ind.events.append(("yawn", t - self._mouth_start))
            ind.yawning = self._yawn_registered
        else:
            self._mouth_start = None
        while self._yawns and t - self._yawns[0] > c.yawn_window_s:
            self._yawns.popleft()
        ind.yawn_count = len(self._yawns)

        # --- Inclinaison de la tête ----------------------------------------
        if head_down:
            if self._head_start is None:
                self._head_start, self._nod_registered = t, False
            ind.head_down_dur = t - self._head_start
            ind.head_down = True
            if not self._nod_registered and ind.head_down_dur >= c.nod_min_duration_s:
                self._nods.append(t)
                self._nod_registered = True
                ind.events.append(("nod", ind.head_down_dur))
        else:
            self._head_start = None
        while self._nods and t - self._nods[0] > c.nod_window_s:
            self._nods.popleft()
        ind.nod_count = len(self._nods)
        return ind


class FatigueScorer:
    """Fusion des 3 indicateurs → score 0..100 → niveau d'alerte 0..3.

    Fusion de type « OU probabiliste » : score = 100 (1 - Π (1 - w_i · s_i)), où
    s_i ∈ [0,1] est la sous-note normalisée de chaque indicateur. Un indicateur
    saturé seul donne un score égal à 100·w_i ; plusieurs indicateurs se renforcent.
    Règles prioritaires : micro-sommeil (yeux fermés ≥ 1,5 s) ou tête tombée
    (≥ 2 s) → score ≥ override_score (niveau 3 immédiat).
    """

    LEVEL_NAMES = ["NORMAL", "VIGILANCE", "ALERTE", "DANGER"]

    def __init__(self, cfg: ScoreConfig, icfg: IndicatorConfig):
        self.cfg, self.icfg = cfg, icfg
        self.reset()

    def reset(self) -> None:
        self.score = 0.0
        self.level = 0
        self._level_since = 0.0
        self._last_t = None

    def components(self, ind: Indicators) -> dict:
        c = self.icfg
        span = max(c.microsleep_s - c.slow_closure_s, 1e-3)
        eye = max(_clip01(ind.perclos / c.perclos_critical),
                  _clip01((ind.closure_dur - c.slow_closure_s) / span))
        yawn = _clip01(ind.yawn_count / c.yawn_critical_count)
        head = max(_clip01(ind.nod_count / c.nod_critical_count),
                   _clip01(ind.head_down_dur / c.head_down_critical_s))
        return {"eye": eye, "yawn": yawn, "head": head}

    def raw_score(self, ind: Indicators) -> tuple[float, dict]:
        comp = self.components(ind)
        w = {"eye": self.cfg.w_eye, "yawn": self.cfg.w_yawn, "head": self.cfg.w_head}
        # w = score atteint par un indicateur saturé SEUL : yeux 70 (niveau 2),
        # tête 60 (niveau 2), bâillements 40 (niveau 1) ; leur cumul → niveau 3.
        prod = 1.0
        for k, s in comp.items():
            prod *= 1.0 - min(0.99, w[k]) * s
        raw = 100.0 * (1.0 - prod)
        if (ind.closure_dur >= self.icfg.microsleep_s
                or ind.head_down_dur >= self.icfg.head_down_critical_s):
            raw = max(raw, self.cfg.override_score)
        return raw, comp

    def update(self, t: float, ind: Indicators) -> tuple[float, int, dict]:
        raw, comp = self.raw_score(ind)
        dt = 0.0 if self._last_t is None else max(0.0, t - self._last_t)
        self._last_t = t
        tau = self.cfg.tau_up_s if raw > self.score else self.cfg.tau_down_s
        alpha = 1.0 - np.exp(-dt / tau) if dt > 0 else 0.0
        if raw >= self.cfg.override_score:
            alpha = 1.0     # pas de retard sur les situations critiques
        self.score += alpha * (raw - self.score)

        thr = self.cfg.level_thresholds
        target = sum(self.score >= x for x in thr)
        if target > self.level:
            self.level, self._level_since = target, t
        elif target < self.level:
            held = t - self._level_since >= self.cfg.min_level_hold_s
            if held and self.score < thr[self.level - 1] - self.cfg.hysteresis:
                self.level, self._level_since = self.level - 1, t
        return self.score, self.level, comp
