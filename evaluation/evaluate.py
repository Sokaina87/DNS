"""Évaluation du DMS sur un ensemble de vidéos annotées.

Mesures : précision et rappel des épisodes de fatigue, délai de déclenchement,
taux de fausses alertes (par heure), + métriques image par image et cadence.
Résultats ventilés par source, lunettes et éclairage.

python -m evaluation.evaluate --metadata data/metadata.csv --tag baseline
python -m evaluation.evaluate --tag cnn --eye-model cnn
python -m evaluation.evaluate --tag own --filter source=own --stride 2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from dms.calibration import DriverProfile
from dms.config import DMSConfig, load_config
from evaluation.event_metrics import alert_events, frame_metrics, match_events, summarize
from evaluation.runner import calibrate_on, run_video

FATIGUE_LABELS = ("drowsy", "microsleep", "yawn", "nod")


def read_meta(path: str, filters: list[str] | None = None) -> pd.DataFrame:
    meta = pd.read_csv(path, dtype=str).fillna("")
    for f in filters or []:
        k, v = f.split("=", 1)
        meta = meta[meta[k].isin(v.split(","))]
    return meta.reset_index(drop=True)


def read_episodes(path: str, labels=FATIGUE_LABELS, merge_gap: float = 2.0):
    if not path or not Path(path).exists():
        return []
    ann = pd.read_csv(path)
    if ann.empty:
        return []
    ann = ann[ann["label"].isin(labels)].sort_values("start_s")
    eps = []
    for s, e in zip(ann.start_s, ann.end_s):
        if eps and s - eps[-1][1] <= merge_gap:
            eps[-1][1] = max(eps[-1][1], e)
        else:
            eps.append([float(s), float(e)])
    return [tuple(x) for x in eps]


def evaluate(meta: pd.DataFrame, cfg: DMSConfig, tag: str, levels=(1, 2, 3),
             transform: Callable | None = None, stride: int = 1,
             max_seconds: float | None = None, rerun: bool = False,
             labels=FATIGUE_LABELS, out_root: str = "results", plots: bool = True) -> pd.DataFrame:
    out = Path(out_root) / tag
    run_dir = out / "runs"
    run_dir.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2, default=str))
    paths = dict(zip(meta.video, meta.path))
    calib_cache: dict[str, DriverProfile] = {}
    rows = []

    for i, m in meta.iterrows():
        vid = m.video
        csv_path = run_dir / f"{vid}.csv"
        print(f"[EVAL:{tag}] ({i + 1}/{len(meta)}) {vid}")
        try:
            if csv_path.exists() and not rerun:
                df = pd.read_csv(csv_path)
            else:
                profile = None
                cv = m.get("calib_video", "")
                if cv:
                    if cv not in calib_cache and cv in paths:
                        calib_cache[cv] = calibrate_on(paths[cv], cfg, transform)
                    profile = calib_cache.get(cv)
                df, _ = run_video(m.path, cfg, profile, transform, stride, max_seconds, csv_path)
        except Exception as exc:
            print(f"   ! échec : {exc}")
            continue
        if df.empty:
            continue

        t = df.t.to_numpy()
        valid = df.calibrating.to_numpy() == 0
        eval_start = float(t[valid][0]) if valid.any() else float(t[-1])
        duration = float(t[-1])
        episodes = read_episodes(m.annotation, labels)
        if max_seconds:
            episodes = [(s, min(e, max_seconds)) for s, e in episodes if s < max_seconds]
        face_rate = float(df.face[valid].mean()) if valid.any() else float("nan")
        fps = float(df.ms_total.median())
        fps = 1000.0 / fps if fps > 0 else float("nan")

        for L in levels:
            alerts = alert_events(t, df.level.to_numpy(), L, valid=valid)
            res = match_events(alerts, episodes, duration, eval_start)
            tp, fp, fn = frame_metrics(t, df.level.to_numpy(), episodes, L, valid)
            vl = m.get("video_label", "")
            rows.append({**{k: m.get(k, "") for k in
                            ("video", "subject", "glasses", "lighting", "source", "video_label")},
                         "level": L, **res, "frame_tp": tp, "frame_fp": fp, "frame_fn": fn,
                         "face_rate": face_rate, "fps": fps, "first_alert_s":
                         alerts[0][0] if alerts else np.nan,
                         "video_pos": int(vl in ("10", "yawn")) if vl not in ("", "5") else np.nan,
                         "video_pred": int(len(alerts) > 0)})
        if plots:
            try:
                from evaluation.plots import plot_timeline
                plot_timeline(df, episodes, out / "plots" / f"{vid}.png", vid)
            except Exception as exc:  # les graphiques ne doivent pas bloquer l'évaluation
                print(f"   (graphique impossible : {exc})")

    per = pd.DataFrame(rows)
    if per.empty:
        print("Aucun résultat.")
        return per
    per.to_csv(out / "per_video.csv", index=False)
    write_summary(per, out, tag)
    return per


def write_summary(per: pd.DataFrame, out: Path, tag: str) -> pd.DataFrame:
    groups = [("tout", None), ("source", "source"), ("lunettes", "glasses"),
              ("eclairage", "lighting")]
    lines = [f"# Résultats — {tag}\n"]
    summ = []
    for L, dL in per.groupby("level"):
        lines.append(f"\n## Alerte de niveau ≥ {L}\n")
        lines.append("| groupe | valeur | vidéos | épisodes | précision | rappel | F1 | "
                     "délai moy. (s) | délai méd. (s) | fausses alertes/h | % temps normal en alerte | "
                     "préc. image | rappel image | taux visage | fps |")
        lines.append("|" + "---|" * 15)
        for gname, col in groups:
            parts = [("—", dL)] if col is None else [(v, g) for v, g in dL.groupby(col) if v != ""]
            for val, g in parts:
                s = summarize(g.drop(columns=["video_pos", "video_pred"]).to_dict("records"))
                s.update({"level": L, "group": gname, "value": val})
                summ.append(s)
                f = lambda x, p=2: "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{p}f}"
                lines.append(f"| {gname} | {val} | {s['videos']} | {s['episodes']} | "
                             f"{f(s['precision'])} | {f(s['recall'])} | {f(s['f1'])} | "
                             f"{f(s['delay_mean_s'], 1)} | {f(s['delay_median_s'], 1)} | "
                             f"{f(s['false_alerts_per_h'], 1)} | "
                             f"{f(100 * s['false_alert_time_ratio'], 1)} | "
                             f"{f(s.get('frame_precision'))} | "
                             f"{f(s.get('frame_recall'))} | {f(s.get('face_rate'))} | "
                             f"{f(s.get('fps_mean'), 0)} |")
        vl = dL.dropna(subset=["video_pos"])
        if len(vl):
            tp = int(((vl.video_pos == 1) & (vl.video_pred == 1)).sum())
            fp = int(((vl.video_pos == 0) & (vl.video_pred == 1)).sum())
            fn = int(((vl.video_pos == 1) & (vl.video_pred == 0)).sum())
            tn = int(((vl.video_pos == 0) & (vl.video_pred == 0)).sum())
            lines.append(f"\nClassification par vidéo (étiquettes globales) : TP={tp} FP={fp} "
                         f"FN={fn} TN={tn} — précision {tp / max(tp + fp, 1):.2f}, "
                         f"rappel {tp / max(tp + fn, 1):.2f}")
    sdf = pd.DataFrame(summ)
    sdf.to_csv(out / "summary.csv", index=False)
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return sdf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", default="data/metadata.csv")
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--config", default=None)
    ap.add_argument("--eye-model", choices=["ear", "cnn"], default=None)
    ap.add_argument("--night", choices=["auto", "on", "off"], default=None)
    ap.add_argument("--filter", action="append", help="ex. source=own  ou glasses=1")
    ap.add_argument("--levels", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--labels", default=",".join(FATIGUE_LABELS))
    ap.add_argument("--stride", type=int, default=1, help="1 image sur N (accélère)")
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--rerun", action="store_true")
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.eye_model:
        cfg.eye_model = a.eye_model
    if a.night:
        cfg.preprocess.night_mode = a.night
    meta = read_meta(a.metadata, a.filter)
    evaluate(meta, cfg, a.tag, a.levels, None, a.stride, a.max_seconds, a.rerun,
             tuple(a.labels.split(",")), plots=not a.no_plots)


if __name__ == "__main__":
    main()
