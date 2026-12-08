"""Métriques événementielles : précision, rappel, délai d'alerte, fausses alertes/heure.

Définitions (à reprendre telles quelles dans le rapport) :
  * Épisode de vérité terrain : intervalle [s, e] annoté (fatigue simulée/réelle).
  * Alerte : intervalle continu où le niveau ≥ L (L = 2 par défaut, 1re alerte
    sonore) ; deux alertes séparées de moins de `merge_gap` s sont fusionnées.
  * Une alerte est VRAIE si son DÉBUT tombe dans [s - pre_tol, e + post_tol]
    d'un épisode, FAUSSE sinon (une alerte permanente commencée avant
    l'épisode reste donc fausse).
  * Un épisode est DÉTECTÉ si au moins une alerte débute dans cette fenêtre
    (ou si une alerte est déjà active au début de l'épisode, délai 0).
  * Délai = début de la 1re alerte associée − début de l'épisode (≥ -pre_tol).
  * Précision = alertes vraies / alertes ; Rappel = épisodes détectés / épisodes.
  * Taux de fausses alertes = alertes fausses / heure de conduite hors épisode,
    complété par la part du temps hors épisode passée en alerte.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def alert_events(t: np.ndarray, level: np.ndarray, min_level: int = 2,
                 merge_gap: float = 3.0, valid: np.ndarray | None = None):
    on = level >= min_level
    if valid is not None:
        on &= valid
    events, start, last = [], None, None
    for ti, o in zip(t, on):
        if o and start is None:
            start = ti
        elif not o and start is not None:
            events.append([start, ti])
            start = None
        last = ti
    if start is not None:
        events.append([start, last])
    merged = []
    for s, e in events:
        if merged and s - merged[-1][1] <= merge_gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(float(s), float(e)) for s, e in merged]


def match_events(alerts, episodes, duration: float, eval_start: float = 0.0,
                 pre_tol: float = 2.0, post_tol: float = 5.0) -> dict:
    """alerts / episodes : listes de (start, end). duration : durée évaluée (s)."""
    episodes = [(max(s, eval_start), e) for s, e in episodes if e > eval_start]
    tp_alerts, delays = 0, []
    detected = np.zeros(len(episodes), dtype=bool)
    for a_s, a_e in alerts:
        hit = False
        for k, (s, e) in enumerate(episodes):
            if s - pre_tol <= a_s <= e + post_tol:          # alerte déclenchée par l'épisode
                hit = True
                if not detected[k]:
                    detected[k] = True
                    delays.append(a_s - s)
            elif a_s < s - pre_tol and a_e >= s and not detected[k]:
                # Alerte déjà active avant l'épisode : l'épisode est couvert (délai 0)
                # mais l'alerte elle-même n'est pas justifiée → reste comptée fausse.
                detected[k] = True
                delays.append(0.0)
        tp_alerts += hit
    n_alerts = len(alerts)
    fp = n_alerts - tp_alerts
    # Temps hors épisode (avec tolérances) et temps passé en alerte pendant ce temps
    grid = np.arange(eval_start, duration, 0.1)
    in_ep = np.zeros(len(grid), dtype=bool)
    for s, e in episodes:
        in_ep |= (grid >= s - pre_tol) & (grid <= e + post_tol)
    in_al = np.zeros(len(grid), dtype=bool)
    for s, e in alerts:
        in_al |= (grid >= s) & (grid <= e)
    neg_hours = float((~in_ep).sum()) * 0.1 / 3600.0
    return {
        "n_episodes": len(episodes), "n_detected": int(detected.sum()),
        "n_alerts": n_alerts, "n_true_alerts": tp_alerts, "n_false_alerts": fp,
        "delays": delays, "neg_hours": neg_hours, "eval_hours": (duration - eval_start) / 3600,
        "neg_alert_hours": float((in_al & ~in_ep).sum()) * 0.1 / 3600.0,
    }


def frame_metrics(t: np.ndarray, level: np.ndarray, episodes, min_level: int, valid: np.ndarray):
    gt = np.zeros(len(t), dtype=bool)
    for s, e in episodes:
        gt |= (t >= s) & (t <= e)
    pred = level >= min_level
    gt, pred = gt[valid], pred[valid]
    tp = int((gt & pred).sum())
    fp = int((~gt & pred).sum())
    fn = int((gt & ~pred).sum())
    return tp, fp, fn


def summarize(rows: list[dict]) -> dict:
    """Agrège des résultats `match_events` (+ clés frame_tp/fp/fn) sur plusieurs vidéos."""
    if not rows:
        return {}
    df = pd.DataFrame(rows)
    n_al, n_tp = df.n_alerts.sum(), df.n_true_alerts.sum()
    n_ep, n_det = df.n_episodes.sum(), df.n_detected.sum()
    delays = [d for ds in df.delays for d in ds]
    prec = n_tp / n_al if n_al else float("nan")
    rec = n_det / n_ep if n_ep else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if n_al and n_ep and (prec + rec) > 0 else float("nan")
    neg_h = df.neg_hours.sum()
    out = {
        "videos": len(df), "episodes": int(n_ep), "detected": int(n_det), "alerts": int(n_al),
        "false_alerts": int(df.n_false_alerts.sum()),
        "precision": prec, "recall": rec, "f1": f1,
        "delay_mean_s": float(np.mean(delays)) if delays else float("nan"),
        "delay_median_s": float(np.median(delays)) if delays else float("nan"),
        "false_alerts_per_h": df.n_false_alerts.sum() / neg_h if neg_h > 0 else float("nan"),
        # part du temps « normal » passée en alerte (pénalise une alerte qui ne s'arrête pas)
        "false_alert_time_ratio": df.neg_alert_hours.sum() / neg_h if neg_h > 0 else float("nan"),
        "hours": float(df.eval_hours.sum()),
    }
    if "frame_tp" in df:
        tp, fp, fn = df.frame_tp.sum(), df.frame_fp.sum(), df.frame_fn.sum()
        out["frame_precision"] = tp / (tp + fp) if tp + fp else float("nan")
        out["frame_recall"] = tp / (tp + fn) if tp + fn else float("nan")
    if "face_rate" in df:
        out["face_rate"] = float(df.face_rate.mean())
    if "fps" in df:
        out["fps_mean"] = float(df.fps.mean())
    return out
