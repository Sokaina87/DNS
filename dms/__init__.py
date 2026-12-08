"""DMS intelligent : surveillance de la fatigue du conducteur."""
import sys as _sys

# Console Windows (cp1252) : forcer l'UTF-8 pour les accents et symboles (≥, Δ…)
for _s in (_sys.stdout, _sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

from .config import DMSConfig, load_config  # noqa: E402
from .calibration import DriverProfile  # noqa: E402

__all__ = ["DMSConfig", "load_config", "DriverProfile"]
