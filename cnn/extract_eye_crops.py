"""Extraction de vignettes d'yeux depuis les vidéos (pour entraîner / tester le CNN).

Pour chaque image retenue, les deux yeux sont découpés (alignés, 64×64, gris)
et indexés dans data/eyes/index.csv avec l'EAR et le seuil calibré.
Une étiquette FAIBLE est proposée à partir de l'EAR (avec marge, sinon
"unsure") ; pour un test équitable EAR vs CNN, il faut une vérité terrain
MANUELLE → utiliser ensuite cnn/label_eyes.py.

python -m cnn.extract_eye_crops --metadata data/metadata.csv --filter source=own --every 10
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2

from dms.config import load_config
from dms.eye_crop import crop_both_eyes
from dms.pipeline import DMSPipeline
from evaluation.evaluate import read_meta
from evaluation.runner import iter_frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", default="data/metadata.csv")
    ap.add_argument("--filter", action="append")
    ap.add_argument("--out", default="data/eyes")
    ap.add_argument("--every", type=int, default=10, help="1 image sur N si yeux ouverts")
    ap.add_argument("--max-seconds", type=float, default=None)
    a = ap.parse_args()

    cfg = load_config()
    out = Path(a.out)
    (out / "img").mkdir(parents=True, exist_ok=True)
    idx_path = out / "index.csv"
    new = not idx_path.exists()
    fh = open(idx_path, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(fh, fieldnames=["path", "video", "subject", "glasses", "lighting", "t",
                                       "eye", "ear", "ear_thr", "weak_label", "label"])
    if new:
        w.writeheader()
    meta = read_meta(a.metadata, a.filter)
    for _, m in meta.iterrows():
        pipe = DMSPipeline(cfg)
        n = 0
        for i, (t, frame) in enumerate(iter_frames(m.path, 1, a.max_seconds)):
            r = pipe.process(frame, t)
            if r.calibrating or not r.face:
                continue
            thr = pipe.profile.ear_thr
            near_closed = min(r.ear_l, r.ear_r) < 1.15 * thr
            if not near_closed and i % a.every:
                continue
            img, _, _ = pipe.pre(frame)
            for eye, crop, ear in zip("LR", crop_both_eyes(img, r.landmarks), (r.ear_l, r.ear_r)):
                weak = "closed" if ear < 0.85 * thr else ("open" if ear > 1.15 * thr else "unsure")
                p = out / "img" / m.video / f"{i:06d}_{eye}.png"
                p.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(p), crop)
                w.writerow({"path": str(p), "video": m.video, "subject": m.subject,
                            "glasses": m.glasses, "lighting": m.lighting, "t": round(t, 3),
                            "eye": eye, "ear": round(ear, 4), "ear_thr": round(thr, 4),
                            "weak_label": weak, "label": ""})
                n += 1
        pipe.close()
        fh.flush()
        print(f"[EYES] {m.video}: {n} vignettes")
    fh.close()


if __name__ == "__main__":
    main()
