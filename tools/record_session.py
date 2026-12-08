"""Enregistrement des vidéos du binôme avec annotation en direct.

Chaque session produit :
  data/own/videos/<id>.mp4
  data/own/annotations/<id>.csv     (start_s,end_s,label)
  + une ligne dans data/metadata.csv (sujet, lunettes, éclairage...)

Pendant l'enregistrement, l'OPÉRATEUR (pas le sujet) appuie sur :
  f : début / fin d'un épisode de fatigue simulée (somnolence générale)
  e : début / fin d'une fermeture prolongée des yeux (micro-sommeil)
  y : début / fin d'un bâillement
  h : début / fin d'une chute / inclinaison de tête
  q : fin de la session
Les temps sont exprimés en temps VIDÉO (index d'image / fps du fichier).

Exemple :
  python tools/record_session.py --subject S01 --glasses 1 --lighting normal
"""
from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import cv2

KEYS = {ord("f"): "drowsy", ord("e"): "microsleep", ord("y"): "yawn", ord("h"): "nod"}


def append_metadata(path: Path, row: dict) -> None:
    exists = path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        if not exists:
            w.writeheader()
        w.writerow(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", required=True)
    ap.add_argument("--glasses", type=int, choices=[0, 1], required=True)
    ap.add_argument("--lighting", choices=["normal", "low", "night_ir"], default="normal")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--out", default="data")
    ap.add_argument("--notes", default="")
    args = ap.parse_args()

    root = Path(args.out)
    vid_dir, ann_dir = root / "own" / "videos", root / "own" / "annotations"
    vid_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)
    sid = f"{args.subject}_g{args.glasses}_{args.lighting}_{datetime.now():%Y%m%d_%H%M%S}"

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, args.fps)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("Caméra indisponible")
    h, w = frame.shape[:2]
    writer = cv2.VideoWriter(str(vid_dir / f"{sid}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                             args.fps, (w, h))

    open_ev: dict[str, float] = {}
    events: list[tuple[float, float, str]] = []
    n = 0
    t0 = time.perf_counter()
    next_t = t0
    print(f"[REC] Session {sid} — f/e/y/h pour annoter, q pour terminer")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        # Cadence constante : on duplique/saute des images pour coller à --fps
        now = time.perf_counter()
        while next_t <= now:
            writer.write(frame)
            n += 1
            next_t += 1.0 / args.fps
        tv = n / args.fps
        vis = frame.copy()
        cv2.putText(vis, f"REC {tv:6.1f}s  {sid}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 255), 2)
        for i, (lab, ts) in enumerate(open_ev.items()):
            cv2.putText(vis, f"[{lab}] depuis {tv - ts:4.1f}s", (10, 55 + 25 * i),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
        cv2.imshow("Enregistrement", vis)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k in KEYS:
            lab = KEYS[k]
            if lab in open_ev:
                events.append((open_ev.pop(lab), tv, lab))
                print(f"  {lab}: {events[-1][0]:.2f} → {tv:.2f}s")
            else:
                open_ev[lab] = tv
    tv = n / args.fps
    for lab, ts in open_ev.items():
        events.append((ts, tv, lab))
    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    ann = ann_dir / f"{sid}.csv"
    with open(ann, "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["start_s", "end_s", "label"])
        for s, e, lab in sorted(events):
            wr.writerow([f"{s:.3f}", f"{e:.3f}", lab])
    append_metadata(root / "metadata.csv", {
        "video": sid, "path": str(vid_dir / f"{sid}.mp4"), "annotation": str(ann),
        "subject": args.subject, "glasses": args.glasses, "lighting": args.lighting,
        "source": "own", "calib_video": "", "video_label": "", "notes": args.notes})
    print(f"[REC] {n} images ({tv:.1f}s), {len(events)} événements → {ann}")


if __name__ == "__main__":
    main()
