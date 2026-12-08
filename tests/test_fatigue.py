import numpy as np

from dms.calibration import Calibrator, fit_profile
from dms.config import CalibrationConfig, IndicatorConfig, ScoreConfig
from dms.fatigue import FatigueScorer, IndicatorTracker
from evaluation.event_metrics import alert_events, match_events, summarize

FPS = 30.0


def simulate(states, fps=FPS):
    """states : liste de (durée_s, eye_closed, mouth_open, head_down)."""
    tr, sc = IndicatorTracker(IndicatorConfig()), FatigueScorer(ScoreConfig(), IndicatorConfig())
    t, out = 0.0, []
    for dur, eye, mouth, head in states:
        for _ in range(int(dur * fps)):
            ind = tr.update(t, True, eye, mouth, head)
            s, lvl, _ = sc.update(t, ind)
            out.append((t, ind, s, lvl))
            t += 1 / fps
    return out


def blinking(duration, period=4.0, blink=0.2):
    seq = []
    for _ in range(int(duration / period)):
        seq += [(period - blink, False, False, False), (blink, True, False, False)]
    return seq


def test_alert_driver_stays_normal():
    res = simulate(blinking(120))
    assert max(r[3] for r in res) == 0
    assert res[-1][1].perclos < 0.08
    assert 10 <= res[-1][1].blink_rate <= 20


def test_microsleep_triggers_danger_fast():
    pre = blinking(28)                       # 7 cycles de 4 s → fermeture à t = 28 s
    res = simulate(pre + [(2.5, True, False, False)])
    lv3 = [r[0] for r in res if r[3] == 3]
    assert lv3, "aucune alerte niveau 3"
    delay = lv3[0] - 28.0
    assert 0.5 < delay <= 1.6, delay         # micro-sommeil = 1,5 s


def test_perclos_value():
    # 1 s fermé toutes les 5 s → PERCLOS ≈ 20 %
    seq = [(4.0, False, False, False), (1.0, True, False, False)] * 14
    res = simulate(seq)
    assert abs(res[-1][1].perclos - 0.2) < 0.03


def test_yawns_and_nods_accumulate():
    seq = blinking(20)
    for _ in range(3):
        seq += [(2.0, False, True, False), (10.0, False, False, False)]
    for _ in range(3):
        seq += [(0.8, False, False, True), (3.0, False, False, False)]
    res = simulate(seq)
    last = res[-1][1]
    assert last.yawn_count == 3 and last.nod_count == 3
    assert max(r[3] for r in res) >= 2


def test_level_hysteresis_no_flicker():
    seq = blinking(20) + [(2.0, True, False, False)] + blinking(8)
    res = simulate(seq)
    levels = [r[3] for r in res]
    changes = sum(1 for a, b in zip(levels, levels[1:]) if a != b)
    assert changes <= 6


def test_calibration_profile():
    rng = np.random.default_rng(0)
    neutral = np.column_stack([rng.normal(0.30, 0.01, 300), rng.normal(0.05, 0.01, 300),
                               rng.normal(5, 1, 300), rng.normal(0, 1, 300), rng.normal(2, 1, 300)])
    neutral[::30, 0] = 0.08     # clignements
    p = fit_profile(neutral, CalibrationConfig())
    assert abs(p.ear_open - 0.30) < 0.01
    assert 0.19 < p.ear_thr < 0.24
    assert p.mar_thr >= 0.35
    closed = np.column_stack([rng.normal(0.08, 0.01, 60)] + [np.zeros(60)] * 4)
    p2 = fit_profile(neutral, CalibrationConfig(), closed)
    assert p2.ear_closed is not None and 0.14 < p2.ear_thr < 0.19

    cal = Calibrator(CalibrationConfig(duration_s=2, min_samples=10))
    for i in range(90):
        cal.feed(i / 30, (0.3, 0.05, 0.0, 0.0, 0.0))
    assert cal.done and cal.profile.n_samples >= 60


def test_event_metrics():
    t = np.arange(0, 100, 0.1)
    level = np.zeros_like(t, dtype=int)
    level[(t > 31) & (t < 40)] = 2      # vraie alerte, délai 1 s
    level[(t > 70) & (t < 72)] = 2      # fausse alerte
    alerts = alert_events(t, level, 2)
    assert len(alerts) == 2
    r = match_events(alerts, [(30.0, 45.0)], duration=100.0)
    assert r["n_detected"] == 1 and r["n_false_alerts"] == 1
    assert abs(r["delays"][0] - 1.1) < 0.15
    s = summarize([r])
    assert s["precision"] == 0.5 and s["recall"] == 1.0


def test_always_on_alert_is_not_rewarded():
    t = np.arange(0, 100, 0.1)
    level = np.full(len(t), 2)
    alerts = alert_events(t, level, 2)
    r = match_events(alerts, [(30.0, 45.0)], duration=100.0)
    s = summarize([r])
    assert s["recall"] == 1.0 and s["precision"] == 0.0
    assert s["false_alert_time_ratio"] > 0.95
