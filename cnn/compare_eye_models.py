"""Comparaison EAR (seuil calibré) vs CNN sur l'état des yeux.

Niveau 1 — classification image par image, sur les vignettes étiquetées À LA MAIN
(data/eyes/index.csv, colonne label) : précision / rappel / F1 de la classe « fermé »,
ventilés par lunettes et éclairage, + coût de calcul.
Niveau 2 — système complet : lancer
    python -m evaluation.evaluate --tag ear
    python -m evaluation.evaluate --tag cnn --eye-model cnn
puis ce script avec --systems ear cnn pour mettre les deux résumés côte à côte.

python -m cnn.compare_eye_models --index data/eyes/index.csv --systems ear cnn
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from cnn.train_eye_cnn import metrics
from dms.eye_cnn import EyeStateCNN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/eyes/index.csv")
    ap.add_argument("--weights", default="models/eye_cnn.pt")
    ap.add_argument("--systems", nargs="*", default=[], help="tags evaluate.py à comparer")
    ap.add_argument("--level", type=int, default=2)
    a = ap.parse_args()
    out = Path("results") / "cnn"
    out.mkdir(parents=True, exist_ok=True)
    md = ["# Comparaison EAR vs CNN\n"]

    df = pd.read_csv(a.index, dtype={"label": str}).fillna({"label": ""})
    df = df[df.label.isin(["open", "closed"])].reset_index(drop=True)
    if len(df):
        cnn = EyeStateCNN(a.weights)
        crops = [cv2.imread(p, cv2.IMREAD_GRAYSCALE) for p in df.path]
        t0 = time.perf_counter()
        probs = np.concatenate([cnn.predict_closed_prob(crops[i:i + 256])
                                for i in range(0, len(crops), 256)])
        ms_per_crop = (time.perf_counter() - t0) * 1000 / len(df)
        df["p_cnn"] = probs
        df["p_ear"] = (df.ear < df.ear_thr).astype(float)     # règle du pipeline
        y = (df.label == "open").astype(int).to_numpy()
        rows = []
        for name, g in [("tout", df)] + [(f"lunettes={v}", x) for v, x in df.groupby("glasses")] \
                + [(f"eclairage={v}", x) for v, x in df.groupby("lighting")]:
            yy = (g.label == "open").astype(int).to_numpy()
            for model in ("ear", "cnn"):
                rows.append({"groupe": name, "modele": model,
                             **metrics(yy, g[f"p_{model}"].to_numpy())})
        tab = pd.DataFrame(rows)
        tab.to_csv(out / "eye_state_comparison.csv", index=False)
        md += ["## Classification de l'état de l'œil (vignettes étiquetées à la main)\n",
               f"{len(df)} vignettes, {int((y == 0).sum())} fermées.\n",
               tab.to_markdown(index=False, floatfmt=".3f")]
        # Courbe précision-rappel de l'EAR (balayage du seuil relatif) vs CNN
        try:
            from sklearn.metrics import average_precision_score
            ap_ear = average_precision_score(y == 0, -(df.ear / df.ear_thr))
            ap_cnn = average_precision_score(y == 0, df.p_cnn)
            md.append(f"\nAire sous la courbe précision-rappel (classe fermé) : "
                      f"EAR {ap_ear:.3f} · CNN {ap_cnn:.3f}")
        except Exception:
            pass
        md.append(f"\nTemps CNN : {ms_per_crop:.2f} ms / vignette "
                  f"(lot) — l'EAR est quasi gratuit une fois les points clés obtenus.")
    else:
        md.append("_Aucune vignette étiquetée manuellement : lancer cnn/label_eyes.py._")

    if a.systems:
        md.append(f"\n## Système complet (alerte niveau ≥ {a.level})\n")
        rows = []
        for tag in a.systems:
            p = Path("results") / tag / "summary.csv"
            if p.exists():
                s = pd.read_csv(p)
                s = s[(s.level == a.level) & (s.group == "tout")]
                rows += [{"systeme": tag, **r} for r in s.to_dict("records")]
        if rows:
            cols = ["systeme", "videos", "episodes", "precision", "recall", "f1",
                    "delay_mean_s", "false_alerts_per_h", "fps_mean"]
            md.append(pd.DataFrame(rows)[cols].to_markdown(index=False, floatfmt=".2f"))
    (out / "comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
