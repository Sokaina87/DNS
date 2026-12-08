"""Configuration centrale du DMS (Driver Monitoring System).

Toutes les valeurs sont surchargeables via un fichier YAML (--config).
Les seuils "absolus" ne servent que de garde-fous : les seuils réellement
utilisés sont adaptés à chaque conducteur par la calibration.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class CalibrationConfig:
    duration_s: float = 8.0            # phase "regard neutre, yeux ouverts, bouche fermée"
    closed_eyes_duration_s: float = 3.0  # phase optionnelle "yeux fermés"
    min_samples: int = 60
    # Seuil EAR sans phase yeux fermés : fraction de l'EAR ouvert de référence
    ear_ratio: float = 0.72
    # Avec phase yeux fermés : seuil = fermé + k * (ouvert - fermé)   (P70 ~ k=0.3..0.4)
    ear_interp: float = 0.35
    ear_abs_min: float = 0.10
    ear_abs_max: float = 0.32
    # Seuil MAR = base + max(mar_margin, mar_mad_k * MAD)
    mar_margin: float = 0.30
    mar_mad_k: float = 8.0
    mar_abs_min: float = 0.35
    # Écarts angulaires autorisés autour de la pose de référence (degrés)
    pitch_delta_deg: float = 15.0
    roll_delta_deg: float = 18.0


@dataclass
class IndicatorConfig:
    perclos_window_s: float = 60.0
    perclos_min_window_s: float = 10.0
    perclos_critical: float = 0.15      # PERCLOS >= 15 % : somnolence (littérature P80)
    slow_closure_s: float = 0.5         # au-delà : fermeture "lente" (≠ clignement)
    microsleep_s: float = 1.5           # au-delà : micro-sommeil
    yawn_min_duration_s: float = 1.2    # bouche ouverte au-delà du seuil pendant >= x s
    yawn_window_s: float = 180.0
    yawn_critical_count: int = 3
    nod_min_duration_s: float = 0.4     # tête penchée >= x s = hochement
    head_down_critical_s: float = 2.0   # tête penchée en continu >= x s
    nod_window_s: float = 60.0
    nod_critical_count: int = 3
    ema_tau_s: float = 0.10             # lissage EAR/MAR/angles
    blink_window_s: float = 60.0


@dataclass
class ScoreConfig:
    # Fusion "OU probabiliste" : score = 100·(1 - Π(1 - w_i·s_i)).
    # w_i = score obtenu quand l'indicateur i est saturé seul.
    w_eye: float = 0.70
    w_yawn: float = 0.40
    w_head: float = 0.60
    tau_up_s: float = 0.3               # montée rapide du score
    tau_down_s: float = 4.0             # descente lente
    override_score: float = 85.0        # micro-sommeil / tête tombée → danger immédiat
    level_thresholds: tuple = (30.0, 55.0, 75.0)  # niveaux 1, 2, 3
    hysteresis: float = 6.0
    min_level_hold_s: float = 2.0
    face_lost_alert_s: float = 2.5


@dataclass
class PreprocessConfig:
    night_mode: str = "auto"            # auto | on | off
    low_light_threshold: float = 70.0   # luminance moyenne (0-255) sous laquelle on active
    clahe_clip: float = 3.0
    clahe_grid: int = 8
    gamma: float = 0.6                  # < 1 éclaircit
    ir_input: bool = False              # caméra IR (mono) : conversion gris → 3 canaux


@dataclass
class AlertConfig:
    sound: bool = True
    beep_freq_l2: int = 880
    beep_freq_l3: int = 1600
    beep_ms_l2: int = 180
    beep_ms_l3: int = 300
    period_l2_s: float = 1.5
    period_l3_s: float = 0.45


@dataclass
class DMSConfig:
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    indicators: IndicatorConfig = field(default_factory=IndicatorConfig)
    score: ScoreConfig = field(default_factory=ScoreConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    alert: AlertConfig = field(default_factory=AlertConfig)
    eye_model: str = "ear"              # ear | cnn
    cnn_weights: str = "models/eye_cnn.pt"
    cnn_closed_prob: float = 0.5
    landmarker_model: str = "models/face_landmarker.task"

    def to_dict(self) -> dict:
        return asdict(self)


def _update(obj: Any, data: dict) -> None:
    for f in fields(obj):
        if f.name not in data:
            continue
        cur = getattr(obj, f.name)
        val = data[f.name]
        if is_dataclass(cur) and isinstance(val, dict):
            _update(cur, val)
        elif isinstance(cur, tuple):
            setattr(obj, f.name, tuple(val))
        else:
            setattr(obj, f.name, val)


def load_config(path: str | Path | None = None) -> DMSConfig:
    cfg = DMSConfig()
    if path:
        with open(path, "r", encoding="utf-8") as fh:
            _update(cfg, yaml.safe_load(fh) or {})
    return cfg
