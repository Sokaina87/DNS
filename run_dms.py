"""Application temps réel : surveillance de la fatigue par webcam (ou vidéo).

Exemples :
    python run_dms.py                               # webcam 0, calibration au démarrage
    python run_dms.py --driver salma --calib-closed # calibration 2 phases, profil sauvegardé
    python run_dms.py --driver salma                # réutilise profiles/salma.json
    python run_dms.py --source video.mp4 --log out.csv
    python run_dms.py --eye-model cnn               # yeux classés par le CNN
    python run_dms.py --night on --ir               # caméra infrarouge / mode nuit

Touches : q/Échap quitter · c recalibrer · m couper le son · n mode nuit (auto/on/off)
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2

from dms.alerts import SoundAlarm, draw_overlay
from dms.calibration import DriverProfile
from dms.config import load_config
from dms.pipeline import DMSPipeline


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--source", default="0", help="index webcam ou chemin vidéo")
    ap.add_argument("--config", default=None, help="fichier YAML de configuration")
    ap.add_argument("--driver", default=None, help="nom du conducteur (profil sauvegardé)")
    ap.add_argument("--recalibrate", action="store_true", help="ignorer le profil existant")
    ap.add_argument("--calib-closed", action="store_true",
                    help="ajouter la phase de calibration yeux fermés")
    ap.add_argument("--eye-model", choices=["ear", "cnn"], default=None)
    ap.add_argument("--night", choices=["auto", "on", "off"], default=None)
    ap.add_argument("--ir", action="store_true", help="caméra infrarouge (image monochrome)")
    ap.add_argument("--mute", action="store_true")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--log", default=None, help="CSV des mesures image par image")
    ap.add_argument("--record", default=None, help="enregistrer la vidéo annotée (mp4)")
    ap.add_argument("--no-display", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    if args.eye_model:
        cfg.eye_model = args.eye_model
    if args.night:
        cfg.preprocess.night_mode = args.night
    if args.ir:
        cfg.preprocess.ir_input = True
    if args.mute:
        cfg.alert.sound = False

    profile = None
    profile_path = Path("profiles") / f"{args.driver}.json" if args.driver else None
    if profile_path and profile_path.exists() and not args.recalibrate:
        profile = DriverProfile.load(profile_path)
        print(f"[DMS] Profil chargé : {profile_path}")

    src = int(args.source) if args.source.isdigit() else args.source
    is_cam = isinstance(src, int)
    cap = cv2.VideoCapture(src, cv2.CAP_DSHOW) if is_cam and hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(src)
    if is_cam:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened():
        raise SystemExit(f"Impossible d'ouvrir la source {args.source}")
    vid_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    pipe = DMSPipeline(cfg, profile=profile, calib_closed_eyes=args.calib_closed,
                       driver=args.driver or "default")
    alarm = SoundAlarm(cfg.alert)
    print(f"[DMS] Backend landmarks : {pipe.detector.backend} · modèle yeux : {cfg.eye_model}")

    log_fh = writer = None
    if args.log:
        Path(args.log).parent.mkdir(parents=True, exist_ok=True)
        log_fh = open(args.log, "w", newline="", encoding="utf-8")
    rec = None
    t_start = time.perf_counter()
    frame_idx = 0
    night_modes = ["auto", "on", "off"]
    saved = profile is not None

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if is_cam:
                frame = cv2.flip(frame, 1)                 # effet miroir
                t = time.perf_counter() - t_start
            else:
                t = frame_idx / vid_fps
            frame_idx += 1

            r = pipe.process(frame, t)
            alarm.set_level(r.level if not r.calibrating else 0)

            if pipe.calib.done and not saved and profile_path:
                pipe.profile.save(profile_path)
                print(f"[DMS] Profil sauvegardé : {profile_path} → {pipe.profile}")
                saved = True
            elif pipe.calib.done and not saved:
                print(f"[DMS] Calibration : {pipe.profile}")
                saved = True

            if log_fh is not None:
                row = r.to_row()
                if writer is None:
                    writer = csv.DictWriter(log_fh, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)

            if args.no_display and rec is None and not args.record:
                continue
            vis = draw_overlay(pipe.pre.enhance(frame) if r.night else frame, r, pipe.profile,
                               pipe.calib.instruction() if r.calibrating else None,
                               pipe.calib.progress(t), alarm.muted)
            if args.record:
                if rec is None:
                    h, w = vis.shape[:2]
                    rec = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"),
                                          vid_fps if not is_cam else 20, (w, h))
                rec.write(vis)
            if args.no_display:
                continue
            cv2.imshow("DMS - Surveillance de la fatigue", vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("c"):
                pipe.recalibrate()
                saved = False
            elif key == ord("m"):
                alarm.muted = not alarm.muted
            elif key == ord("n"):
                cur = cfg.preprocess.night_mode
                cfg.preprocess.night_mode = night_modes[(night_modes.index(cur) + 1) % 3]
                print(f"[DMS] Mode nuit : {cfg.preprocess.night_mode}")
    finally:
        alarm.close()
        cap.release()
        pipe.close()
        if rec is not None:
            rec.release()
        if log_fh:
            log_fh.close()
        cv2.destroyAllWindows()
        el = time.perf_counter() - t_start
        print(f"[DMS] {frame_idx} images en {el:.1f} s ({frame_idx / max(el, 1e-6):.1f} img/s)")


if __name__ == "__main__":
    main()
