"""Étude de robustesse (extension obligatoire) : lunettes et faible éclairage.

Deux volets complémentaires :

1. Conditions RÉELLES (métadonnées des vidéos) : résultats ventilés
   avec / sans lunettes et éclairage normal / faible / nuit IR.
   → produit automatiquement par evaluate.py (tableaux par groupe), repris ici.

2. Dégradations CONTRÔLÉES appliquées aux vidéos en éclairage normal :
   niveaux d'assombrissement croissants (+ bruit capteur) et image
   monochrome type IR, chacune SANS puis AVEC le mode nuit (gamma + CLAHE).
   Mesures : taux de détection du visage, séparabilité EAR ouvert/fermé,
   précision / rappel / délai / fausses alertes.

python -m evaluation.robustness --metadata data/metadata.csv --filter lighting=normal --stride 2
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from dms.config import load_config
from evaluation.evaluate import evaluate, read_meta
from evaluation.plots import bar_compare
from evaluation.runner import compose, low_light, to_ir_like

CONDITIONS = {
    "reference": None,
    "sombre_50": low_light(0.50, 1.3, 4.0),
    "sombre_30": low_light(0.30, 1.6, 6.0),
    "sombre_15": low_light(0.15, 1.9, 8.0),
    "ir_sombre_30": compose(to_ir_like, low_light(0.30, 1.6, 6.0)),
}


def ear_separability(run_dir: Path) -> float:
    """Écart normalisé (d') entre l'EAR des images « ouvert » et « fermé » prédites.

    Sert d'indicateur de qualité du signal indépendant des annotations.
    """
    vals = []
    for f in run_dir.glob("*.csv"):
        if f.name.endswith(".profile.csv"):
            continue
        df = pd.read_csv(f)
        df = df[(df.face == 1) & (df.calibrating == 0)]
        if len(df) < 50 or df.eye_closed.sum() < 5:
            continue
        o, c = df.ear[df.eye_closed == 0], df.ear[df.eye_closed == 1]
        sd = ((o.var() + c.var()) / 2) ** 0.5
        if sd > 0:
            vals.append((o.mean() - c.mean()) / sd)
    return float(pd.Series(vals).mean()) if vals else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", default="data/metadata.csv")
    ap.add_argument("--config", default=None)
    ap.add_argument("--filter", action="append")
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    ap.add_argument("--level", type=int, default=2)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--rerun", action="store_true")
    a = ap.parse_args()

    meta = read_meta(a.metadata, a.filter)
    out = Path("results") / "robustness"
    rows = []
    for cond in a.conditions:
        for night in ("off", "auto"):
            if cond == "reference" and night == "auto":
                continue
            cfg = load_config(a.config)
            cfg.preprocess.night_mode = night
            tag = f"robustness/{cond}_nuit-{night}"
            per = evaluate(meta, cfg, tag, (a.level,), CONDITIONS[cond], a.stride,
                           a.max_seconds, a.rerun, plots=False)
            if per.empty:
                continue
            s = pd.read_csv(Path("results") / tag / "summary.csv")
            for _, r in s.iterrows():
                rows.append({"condition": cond, "mode_nuit": night, **r.to_dict(),
                             "ear_dprime": ear_separability(Path("results") / tag / "runs")
                             if r["group"] == "tout" else float("nan")})
    res = pd.DataFrame(rows)
    if res.empty:
        print("Aucun résultat.")
        return
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "robustness_summary.csv", index=False)

    overall = res[res.group == "tout"].copy()
    cols = ["condition", "mode_nuit", "face_rate", "ear_dprime", "precision", "recall", "f1",
            "delay_mean_s", "false_alerts_per_h"]
    md = ["# Étude de robustesse — dégradations contrôlées\n",
          f"Niveau d'alerte évalué : ≥ {a.level}\n",
          overall[cols].to_markdown(index=False, floatfmt=".2f")]
    glasses = res[res.group == "lunettes"]
    if len(glasses):
        md += ["\n\n## Par port de lunettes\n",
               glasses[["condition", "mode_nuit", "value", "videos", "face_rate", "precision",
                        "recall", "delay_mean_s", "false_alerts_per_h"]]
               .rename(columns={"value": "lunettes"}).to_markdown(index=False, floatfmt=".2f")]
    (out / "robustness.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))

    for metric in ("face_rate", "recall", "f1"):
        tab = overall.pivot_table(index="condition", columns="mode_nuit", values=metric)
        tab = tab.reindex([c for c in a.conditions if c in tab.index])
        bar_compare(tab, metric, out / f"{metric}.png",
                    f"{metric} selon l'éclairage (mode nuit off / auto)")


if __name__ == "__main__":
    main()
