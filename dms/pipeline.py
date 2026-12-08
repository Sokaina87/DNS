"""Pipeline complet image → indicateurs → score → niveau d'alerte.

Utilisé à l'identique en direct (webcam) et hors-ligne (évaluation sur vidéos),
ce qui garantit que les métriques mesurées correspondent au système réel.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .calibration import Calibrator, DriverProfile
from .config import DMSConfig
from .eye_crop import crop_both_eyes
from .fatigue import FatigueScorer, IndicatorTracker, Indicators
from .landmarks import FaceLandmarkDetector
from .metrics import HeadPoseEstimator, ears, mouth_aspect_ratio, wrap_deg
from .preprocess import Preprocessor


@dataclass
class FrameResult:
    t: float
    face: bool = False
    landmarks: np.ndarray | None = None
    ear: float = float("nan")
    ear_l: float = float("nan")
    ear_r: float = float("nan")
    mar: float = float("nan")
    pitch: float = float("nan")
    yaw: float = float("nan")
    roll: float = float("nan")
    pitch_dev: float = 0.0
    roll_dev: float = 0.0
    eye_closed: bool = False
    eye_closed_prob: float = float("nan")
    mouth_open: bool = False
    head_down: bool = False
    indicators: Indicators | None = None
    score: float = 0.0
    level: int = 0
    comp: dict = field(default_factory=dict)
    fps: float = 0.0
    brightness: float = 0.0
    night: bool = False
    calibrating: bool = False
    eye_source: str = "ear"
    timings: dict = field(default_factory=dict)

    def to_row(self) -> dict:
        ind = self.indicators or Indicators()
        return {
            "t": round(self.t, 4), "face": int(self.face), "ear": self.ear, "ear_l": self.ear_l,
            "ear_r": self.ear_r, "mar": self.mar, "pitch": self.pitch, "yaw": self.yaw,
            "roll": self.roll, "pitch_dev": self.pitch_dev, "roll_dev": self.roll_dev,
            "eye_closed": int(self.eye_closed), "eye_closed_prob": self.eye_closed_prob,
            "mouth_open": int(self.mouth_open), "head_down": int(self.head_down),
            "perclos": ind.perclos, "closure_dur": ind.closure_dur, "blink_rate": ind.blink_rate,
            "yawn_count": ind.yawn_count, "nod_count": ind.nod_count,
            "head_down_dur": ind.head_down_dur, "face_lost_dur": ind.face_lost_dur,
            "s_eye": self.comp.get("eye", 0.0), "s_yawn": self.comp.get("yawn", 0.0),
            "s_head": self.comp.get("head", 0.0), "score": self.score, "level": self.level,
            "calibrating": int(self.calibrating), "brightness": self.brightness,
            "night": int(self.night), "fps": self.fps,
            "ms_total": self.timings.get("total", 0.0),
        }


class _EMA:
    def __init__(self, tau: float):
        self.tau, self.v, self.t = tau, None, None

    def __call__(self, x: float, t: float) -> float:
        if x != x:          # NaN
            return x
        if self.v is None or self.tau <= 0:
            self.v = x
        else:
            a = 1.0 - np.exp(-max(t - self.t, 0.0) / self.tau)
            self.v += a * (x - self.v)
        self.t = t
        return self.v

    def reset(self):
        self.v = self.t = None


class DMSPipeline:
    def __init__(self, cfg: DMSConfig, profile: DriverProfile | None = None,
                 calib_closed_eyes: bool = False, driver: str = "default",
                 detector: FaceLandmarkDetector | None = None):
        self.cfg = cfg
        self.pre = Preprocessor(cfg.preprocess)
        self.detector = detector or FaceLandmarkDetector(cfg.landmarker_model)
        self.pose = HeadPoseEstimator()
        self.calib = Calibrator(cfg.calibration, calib_closed_eyes, driver)
        self.tracker = IndicatorTracker(cfg.indicators)
        self.scorer = FatigueScorer(cfg.score, cfg.indicators)
        tau = cfg.indicators.ema_tau_s
        self._ema = {k: _EMA(tau) for k in ("mar", "pitch", "yaw", "roll")}
        self.cnn = None
        if cfg.eye_model == "cnn":
            from .eye_cnn import EyeStateCNN
            self.cnn = EyeStateCNN(cfg.cnn_weights)
        self.profile = profile
        if profile is not None:
            self.calib.profile, self.calib.phase = profile, Calibrator.DONE
        self._fps = 0.0
        self._last_wall = None

    # ------------------------------------------------------------------
    def recalibrate(self) -> None:
        self.calib.reset()
        self.profile = None
        self.tracker.reset()
        self.scorer.reset()

    def set_profile(self, profile: DriverProfile) -> None:
        self.profile = profile
        self.calib.profile, self.calib.phase = profile, Calibrator.DONE

    @property
    def calibrating(self) -> bool:
        return not self.calib.done

    # ------------------------------------------------------------------
    def process(self, frame: np.ndarray, t: float) -> FrameResult:
        w0 = time.perf_counter()
        tim = {}
        r = FrameResult(t=t, eye_source=self.cfg.eye_model)

        img, r.brightness, r.night = self.pre(frame)
        tim["pre"] = (time.perf_counter() - w0) * 1000
        w1 = time.perf_counter()
        pts = self.detector.process(img, t)
        tim["mesh"] = (time.perf_counter() - w1) * 1000
        r.face = pts is not None

        if r.face:
            r.landmarks = pts
            r.ear_l, r.ear_r = ears(pts)
            r.ear = 0.5 * (r.ear_l + r.ear_r)
            r.mar = self._ema["mar"](mouth_aspect_ratio(pts), t)
            p, y, ro = self.pose.estimate(pts, img.shape)
            r.pitch = self._ema["pitch"](p, t)
            r.yaw = self._ema["yaw"](y, t)
            r.roll = self._ema["roll"](ro, t)
        else:
            self.pose.reset()

        # --- Calibration ------------------------------------------------
        if not self.calib.done:
            sample = (r.ear, r.mar, r.pitch, r.yaw, r.roll) if r.face else None
            if self.calib.feed(t, sample):
                self.profile = self.calib.profile
            r.calibrating = not self.calib.done
            if r.calibrating:
                tim["total"] = (time.perf_counter() - w0) * 1000
                r.timings = tim
                r.fps = self._update_fps()
                return r

        prof = self.profile
        if r.face:
            # État des yeux : seuil EAR calibré ou CNN
            if self.cnn is not None:
                w2 = time.perf_counter()
                probs = self.cnn.predict_closed_prob(list(crop_both_eyes(img, pts)))
                r.eye_closed_prob = float(np.mean(probs))
                r.eye_closed = r.eye_closed_prob >= self.cfg.cnn_closed_prob
                tim["cnn"] = (time.perf_counter() - w2) * 1000
            else:
                r.eye_closed = r.ear < prof.ear_thr
            r.mouth_open = r.mar > prof.mar_thr
            r.pitch_dev = wrap_deg(r.pitch - prof.pitch0)
            r.roll_dev = wrap_deg(r.roll - prof.roll0)
            r.head_down = (r.pitch_dev > prof.pitch_delta
                           or r.pitch_dev < -1.3 * prof.pitch_delta
                           or abs(r.roll_dev) > prof.roll_delta)

        r.indicators = self.tracker.update(t, r.face, r.eye_closed, r.mouth_open, r.head_down)
        r.score, r.level, r.comp = self.scorer.update(t, r.indicators)
        tim["total"] = (time.perf_counter() - w0) * 1000
        r.timings = tim
        r.fps = self._update_fps()
        return r

    def _update_fps(self) -> float:
        now = time.perf_counter()
        if self._last_wall is not None:
            inst = 1.0 / max(now - self._last_wall, 1e-6)
            self._fps = inst if self._fps == 0 else 0.9 * self._fps + 0.1 * inst
        self._last_wall = now
        return self._fps

    def close(self) -> None:
        self.detector.close()
