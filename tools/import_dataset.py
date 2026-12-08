"""Import d'un dataset public de somnolence dans le format commun du projet.

Format commun : data/metadata.csv (une ligne par vidéo) + annotations CSV
(start_s,end_s,label). Formats pris en charge :

  nthu  : NTHU-DDD (labels image par image *_drowsiness.txt, scénarios
          glasses / noglasses / sunglasses / night_glasses / night_noglasses)
          → épisodes temporels précis ; idéal pour l'étude de robustesse.
  rldd  : UTA Real-Life Drowsiness Dataset (<sujet>/0|5|10.mov)
          → étiquette par vidéo (0 éveillé, 5 peu vigilant, 10 somnolent) ;
            calibration sur la vidéo « 0 » du même sujet.
  yawdd : YawDD (…-FemaleGlasses-Yawning.avi) → étiquette par vidéo (bâillement).

python tools/import_dataset.py --format nthu --root D:/datasets/NTHU-DDD
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import cv2

VIDEO_EXT = {".avi", ".mp4", ".mov", ".mkv", ".m4v"}


def video_fps(path: Path) -> float:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    return fps if 1 < fps < 240 else 30.0


def video_duration(path: Path) -> float:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    return n / fps if fps > 0 else 0.0


def frames_to_episodes(labels: str, fps: float, min_dur: float = 1.0, gap: float = 0.5):
    eps, start = [], None
    for i, ch in enumerate(labels + "0"):
        if ch == "1" and start is None:
            start = i
        elif ch != "1" and start is not None:
            eps.append([start / fps, i / fps])
            start = None
    merged = []
    for s, e in eps:
        if merged and s - merged[-1][1] <= gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged if e - s >= min_dur]


def write_ann(path: Path, episodes, label="drowsy"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["start_s", "end_s", "label"])
        for s, e in episodes:
            w.writerow([f"{s:.3f}", f"{e:.3f}", label])


def import_nthu(root: Path, out: Path):
    rows = []
    for vid in sorted(p for p in root.rglob("*") if p.suffix.lower() in VIDEO_EXT):
        scen = vid.parent.name.lower()
        subj = vid.parent.parent.name
        # Fichier de labels : <sujet>_<scénario>_<comportement>_drowsiness.txt (même dossier
        # ou dossier d'annotations séparé selon la version) — recherche tolérante.
        cands = list(vid.parent.glob(f"*{vid.stem}*drowsiness*.txt")) or \
            list(root.rglob(f"{subj}_{scen}_{vid.stem}*drowsiness*.txt"))
        if not cands:
            print(f"  (pas de labels pour {vid})")
            continue
        labels = re.sub(r"[^01]", "", cands[0].read_text())
        fps = video_fps(vid)
        vid_id = f"nthu_{subj}_{scen}_{vid.stem}"
        ann = out / "nthu" / "annotations" / f"{vid_id}.csv"
        write_ann(ann, frames_to_episodes(labels, fps))
        rows.append({"video": vid_id, "path": str(vid), "annotation": str(ann), "subject": subj,
                     "glasses": int("glasses" in scen and "no" not in scen),
                     "lighting": "night_ir" if "night" in scen else "normal",
                     "source": "nthu", "calib_video": "", "video_label": "",
                     "notes": scen})
    return rows


def import_rldd(root: Path, out: Path):
    rows = []
    vids = sorted(p for p in root.rglob("*") if p.suffix.lower() in VIDEO_EXT)
    by_subj: dict[str, dict[str, Path]] = {}
    for v in vids:
        if v.stem in {"0", "5", "10"}:
            by_subj.setdefault(f"{v.parent.parent.name}_{v.parent.name}", {})[v.stem] = v
    for subj, d in by_subj.items():
        for lab, v in d.items():
            vid_id = f"rldd_{subj}_{lab}"
            ann = out / "rldd" / "annotations" / f"{vid_id}.csv"
            write_ann(ann, [(0.0, video_duration(v))] if lab == "10" else [])
            rows.append({"video": vid_id, "path": str(v), "annotation": str(ann),
                         "subject": subj, "glasses": "", "lighting": "normal",
                         "source": "rldd", "calib_video": f"rldd_{subj}_0" if "0" in d and lab != "0" else "",
                         "video_label": lab, "notes": ""})
    return rows


def import_yawdd(root: Path, out: Path):
    rows = []
    for v in sorted(p for p in root.rglob("*") if p.suffix.lower() in VIDEO_EXT):
        name = v.stem
        glasses = 0 if "NoGlasses" in name else int("Glasses" in name or "SunGlasses" in name)
        lab = "yawn" if "Yawning" in name else ("talking" if "Talking" in name else "normal")
        vid_id = f"yawdd_{v.parent.name}_{name}".replace(" ", "_")
        ann = out / "yawdd" / "annotations" / f"{vid_id}.csv"
        write_ann(ann, [])
        rows.append({"video": vid_id, "path": str(v), "annotation": str(ann),
                     "subject": name.split("-")[0] + "_" + v.parent.name, "glasses": glasses,
                     "lighting": "normal", "source": "yawdd", "calib_video": "",
                     "video_label": lab, "notes": ""})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", choices=["nthu", "rldd", "yawdd"], required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    rows = {"nthu": import_nthu, "rldd": import_rldd, "yawdd": import_yawdd}[args.format](root, out)
    meta = out / "metadata.csv"
    existing = []
    if meta.exists():
        with open(meta, encoding="utf-8") as fh:
            existing = [r for r in csv.DictReader(fh) if r["source"] != args.format]
    allrows = existing + rows
    fields = ["video", "path", "annotation", "subject", "glasses", "lighting", "source",
              "calib_video", "video_label", "notes"]
    with open(meta, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(allrows)
    print(f"[IMPORT] {len(rows)} vidéos {args.format} ajoutées → {meta}")


if __name__ == "__main__":
    main()
