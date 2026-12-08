"""Annotation (ou correction) a posteriori d'une vidéo : épisodes de fatigue.

  espace : pause / lecture         a / d : reculer / avancer de 1 s (A/D : 5 s)
  f e y h : début/fin d'un épisode (drowsy, microsleep, yawn, nod)
  u : annuler le dernier épisode   s : sauvegarder   q : sauvegarder et quitter

python tools/annotate_video.py data/own/videos/X.mp4 [--out data/own/annotations/X.csv]
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2

KEYS = {ord("f"): "drowsy", ord("e"): "microsleep", ord("y"): "yawn", ord("h"): "nod"}


def load(path: Path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as fh:
        return [(float(r["start_s"]), float(r["end_s"]), r["label"]) for r in csv.DictReader(fh)]


def save(path: Path, events):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["start_s", "end_s", "label"])
        for s, e, lab in sorted(events):
            w.writerow([f"{s:.3f}", f"{e:.3f}", lab])
    print(f"[ANN] {len(events)} épisodes → {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    vp = Path(args.video)
    out = Path(args.out) if args.out else vp.parent.parent / "annotations" / f"{vp.stem}.csv"
    cap = cv2.VideoCapture(str(vp))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    events, open_ev = load(out), {}
    paused, idx = False, 0
    frame = None
    while True:
        if not paused or frame is None:
            ok, frame = cap.read()
            if not ok:
                paused = True
                cap.set(cv2.CAP_PROP_POS_FRAMES, max(nfr - 1, 0))
                ok, frame = cap.read()
                if not ok:
                    break
            idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        t = idx / fps
        vis = frame.copy()
        cv2.putText(vis, f"{t:7.2f}s / {nfr / fps:.1f}s {'PAUSE' if paused else ''}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        active = [lab for s, e, lab in events if s <= t <= e] + [f"{k}..." for k in open_ev]
        cv2.putText(vis, " ".join(active), (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 255), 2)
        cv2.imshow("Annotation", vis)
        k = cv2.waitKey(int(1000 / fps) if not paused else 30) & 0xFF
        if k == ord(" "):
            paused = not paused
        elif k in (ord("a"), ord("d"), ord("A"), ord("D")):
            step = {ord("a"): -1, ord("d"): 1, ord("A"): -5, ord("D"): 5}[k]
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(nfr - 1, idx + int(step * fps))))
            frame = None
        elif k in KEYS:
            lab = KEYS[k]
            if lab in open_ev:
                s = open_ev.pop(lab)
                events.append((min(s, t), max(s, t), lab))
            else:
                open_ev[lab] = t
        elif k == ord("u") and events:
            print("[ANN] annulé :", events.pop())
        elif k == ord("s"):
            save(out, events)
        elif k == ord("q"):
            save(out, events)
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
