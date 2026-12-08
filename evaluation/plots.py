"""Graphiques : chronogramme des indicateurs, du score et des épisodes annotés."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

LEVEL_COLORS = ["#2a9d8f", "#e9c46a", "#f4a261", "#e63946"]


def plot_timeline(df, episodes, out_png: Path, title: str = "", thresholds=(30, 55, 75)):
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    prof = None
    pj = out_png.parent.parent / "runs" / f"{out_png.stem}.profile.json"
    if pj.exists():
        prof = json.loads(pj.read_text())
    t = df.t.to_numpy()
    fig, ax = plt.subplots(4, 1, figsize=(13, 8.5), sharex=True)
    series = [("ear", "EAR", prof and prof["ear_thr"]), ("mar", "MAR", prof and prof["mar_thr"]),
              ("pitch_dev", "Δ tangage (°)", prof and prof["pitch_delta"])]
    for a, (col, lab, thr) in zip(ax[:3], series):
        a.plot(t, df[col], lw=0.7, color="#264653")
        if thr:
            a.axhline(thr, color="#e76f51", ls="--", lw=1, label="seuil calibré")
            a.legend(loc="upper right", fontsize=8, frameon=False)
        a.set_ylabel(lab)
    ax[3].plot(t, df.score, color="#1d3557", lw=1)
    for k, th in enumerate(thresholds):
        ax[3].axhline(th, color=LEVEL_COLORS[k + 1], ls=":", lw=1)
    lvl = df.level.to_numpy()
    for L in (1, 2, 3):
        ax[3].fill_between(t, 0, 100, where=lvl == L, color=LEVEL_COLORS[L], alpha=0.25, step="post",
                           linewidth=0)
    ax[3].set_ylim(0, 100)
    ax[3].set_ylabel("score fatigue")
    ax[3].set_xlabel("temps (s)")
    calib = df.calibrating.to_numpy() == 1
    for a in ax:
        for s, e in episodes:
            a.axvspan(s, e, color="#6c757d", alpha=0.18, lw=0)
        if calib.any():
            a.axvspan(t[calib][0], t[calib][-1], color="#a8dadc", alpha=0.3, lw=0)
        a.spines[["top", "right"]].set_visible(False)
    ax[0].set_title(f"{title}   (gris = épisodes annotés, bleu = calibration)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def bar_compare(table, metric: str, out_png: Path, title: str):
    """table : DataFrame index = condition, colonnes = variantes (ex. nuit off/auto)."""
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(table.index))
    k = len(table.columns)
    w = 0.8 / max(k, 1)
    palette = ["#264653", "#2a9d8f", "#e9c46a", "#e76f51"]
    for j, col in enumerate(table.columns):
        ax.bar(x + (j - (k - 1) / 2) * w, table[col].to_numpy(), w, label=str(col),
               color=palette[j % len(palette)])
    ax.set_xticks(x, table.index, rotation=0)
    ax.set_ylabel(metric)
    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
