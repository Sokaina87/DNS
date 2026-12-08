"""Entraînement du CNN œil ouvert / fermé.

Données :
  --mrl DIR   : MRL Eye Dataset (≈85 000 vignettes IR, http://mrl.cs.vsb.cz/eyedataset)
                nom : sXXXX_IIIII_genre_lunettes_etat_reflets_eclairage_capteur.png
                (etat 0 = fermé, 1 = ouvert ; lunettes 0/1 ; éclairage 0 = mauvais)
  --own INDEX : vignettes extraites des vidéos du binôme (label manuel, sinon
                weak_label si --use-weak).
Séparation train / val / test PAR SUJET (aucun sujet commun) pour éviter la fuite.

python -m cnn.train_eye_cnn --mrl D:/datasets/mrlEyes_2018_01 --own data/eyes/index.csv --epochs 8
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from dms.eye_cnn import INPUT_SIZE, build_model, normalize


def load_mrl(root: str) -> pd.DataFrame:
    rows = []
    for p in Path(root).rglob("*.png"):
        parts = p.stem.split("_")
        if len(parts) < 8:
            continue
        rows.append({"path": str(p), "subject": parts[0], "glasses": int(parts[3]),
                     "y": int(parts[4]), "reflections": int(parts[5]),
                     "lighting": "good" if parts[6] == "1" else "bad", "source": "mrl"})
    return pd.DataFrame(rows)


def load_own(index: str, use_weak: bool) -> pd.DataFrame:
    df = pd.read_csv(index, dtype=str).fillna("")
    lab = df.label.where(df.label != "", df.weak_label if use_weak else "")
    df = df[lab.isin(["open", "closed"])].copy()
    df["y"] = (lab[df.index] == "open").astype(int)
    df["glasses"] = pd.to_numeric(df.glasses, errors="coerce").fillna(0).astype(int)
    df["reflections"] = 0
    df["manual"] = df.label != ""
    df["source"] = "own"
    return df[["path", "subject", "glasses", "y", "reflections", "lighting", "source", "manual"]]


def split_by_subject(df: pd.DataFrame, seed: int, val=0.15, test=0.2):
    rng = np.random.default_rng(seed)
    out = []
    for src, g in df.groupby("source"):
        subs = np.array(sorted(g.subject.unique()))
        rng.shuffle(subs)
        n = len(subs)
        n_test = max(1, int(round(n * test))) if n >= 3 else 0
        n_val = max(1, int(round(n * val))) if n >= 3 else 0
        part = {s: "test" for s in subs[:n_test]}
        part.update({s: "val" for s in subs[n_test:n_test + n_val]})
        g = g.copy()
        g["split"] = g.subject.map(part).fillna("train")
        out.append(g)
    return pd.concat(out, ignore_index=True)


def load_images(paths) -> np.ndarray:
    arr = np.zeros((len(paths), INPUT_SIZE, INPUT_SIZE), np.uint8)
    for i, p in enumerate(paths):
        im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if im is not None:
            arr[i] = cv2.resize(im, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
    return arr


def augment(img: np.ndarray, rng) -> np.ndarray:
    """Augmentations ciblées robustesse : géométrie, luminosité/gamma, flou, bruit."""
    if rng.random() < 0.5:
        img = img[:, ::-1]
    ang, sc = rng.uniform(-15, 15), rng.uniform(0.85, 1.15)
    tx, ty = rng.uniform(-4, 4, 2)
    M = cv2.getRotationMatrix2D((INPUT_SIZE / 2, INPUT_SIZE / 2), ang, sc)
    M[:, 2] += (tx, ty)
    img = cv2.warpAffine(np.ascontiguousarray(img), M, (INPUT_SIZE, INPUT_SIZE),
                         borderMode=cv2.BORDER_REFLECT)
    x = img.astype(np.float32) / 255.0
    x = np.clip(x ** rng.uniform(0.6, 1.8) * rng.uniform(0.4, 1.3) + rng.uniform(-0.1, 0.1), 0, 1)
    if rng.random() < 0.3:
        x = cv2.GaussianBlur(x, (3, 3), rng.uniform(0.3, 1.2))
    if rng.random() < 0.4:
        x = np.clip(x + rng.normal(0, rng.uniform(0.01, 0.06), x.shape), 0, 1)
    return (x * 255).astype(np.uint8)


def batches(X, y, bs, rng=None, aug=False):
    idx = np.arange(len(X))
    if rng is not None:
        rng.shuffle(idx)
    for s in range(0, len(idx), bs):
        b = idx[s:s + bs]
        imgs = [augment(X[i], rng) if aug else X[i] for i in b]
        yield np.stack([normalize(im) for im in imgs])[:, None], y[b]


def evaluate(model, X, y, torch, bs=512):
    model.eval()
    probs = []
    with torch.inference_mode():
        for xb, _ in batches(X, y, bs):
            probs.append(torch.softmax(model(torch.from_numpy(xb)), 1)[:, 0].numpy())
    return np.concatenate(probs) if probs else np.zeros(0)


def metrics(y_open, p_closed, thr=0.5):
    """Classe positive = FERMÉ (c'est elle qui déclenche les alertes)."""
    gt = y_open == 0
    pred = p_closed >= thr
    tp, fp, fn = (gt & pred).sum(), (~gt & pred).sum(), (gt & ~pred).sum()
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return {"n": int(len(gt)), "acc": float((gt == pred).mean()) if len(gt) else float("nan"),
            "precision_closed": float(prec), "recall_closed": float(rec),
            "f1_closed": float(2 * prec * rec / max(prec + rec, 1e-9))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mrl", default=None)
    ap.add_argument("--own", default=None)
    ap.add_argument("--use-weak", action="store_true",
                    help="utiliser aussi les étiquettes faibles EAR pour l'apprentissage")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-per-source", type=int, default=None, help="sous-échantillonnage")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="models/eye_cnn.pt")
    a = ap.parse_args()

    import torch
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    parts = []
    if a.mrl:
        parts.append(load_mrl(a.mrl))
    if a.own:
        parts.append(load_own(a.own, a.use_weak))
    if not parts:
        raise SystemExit("Donner --mrl et/ou --own")
    df = pd.concat(parts, ignore_index=True)
    if a.max_per_source:
        df = df.groupby("source", group_keys=False).apply(
            lambda g: g.sample(min(len(g), a.max_per_source), random_state=a.seed))
    df = split_by_subject(df.reset_index(drop=True), a.seed)
    # Les étiquettes faibles ne servent jamais au test
    if "manual" in df:
        weak_test = (df.source == "own") & (df.split == "test") & (df.manual != True)  # noqa: E712
        df.loc[weak_test, "split"] = "train"
    print(df.groupby(["source", "split"]).y.agg(["count", "mean"]))

    X = load_images(df.path.tolist())
    y = df.y.to_numpy().astype(np.int64)
    tr, va, te = (df.split == s for s in ("train", "val", "test"))

    model = build_model()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, a.lr, total_steps=a.epochs * (int(tr.sum()) // a.bs + 1))
    # pondération des classes (déséquilibre ouvert/fermé)
    cnt = np.bincount(y[tr.to_numpy()], minlength=2)
    wts = torch.tensor(cnt.sum() / (2 * np.maximum(cnt, 1)), dtype=torch.float32)
    lossf = torch.nn.CrossEntropyLoss(weight=wts)
    best, best_state = -1, None
    for ep in range(a.epochs):
        model.train()
        t0, tot, nb = time.time(), 0.0, 0
        for xb, yb in batches(X[tr.to_numpy()], y[tr.to_numpy()], a.bs, rng, aug=True):
            opt.zero_grad()
            loss = lossf(model(torch.from_numpy(xb)), torch.from_numpy(yb))
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
            nb += 1
        vm = metrics(y[va.to_numpy()], evaluate(model, X[va.to_numpy()], y[va.to_numpy()], torch))
        print(f"epoch {ep + 1}/{a.epochs} loss {tot / max(nb, 1):.4f} val {vm} ({time.time() - t0:.0f}s)")
        score = vm["f1_closed"] if va.any() else -ep
        if score > best:
            best = score
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)

    # --- Test, ventilé par condition -----------------------------------------
    dte = df[te].copy()
    dte["p_closed"] = evaluate(model, X[te.to_numpy()], y[te.to_numpy()], torch)
    report = {"global": metrics(dte.y.to_numpy(), dte.p_closed.to_numpy())}
    for col in ("source", "glasses", "lighting", "reflections"):
        for v, g in dte.groupby(col):
            report[f"{col}={v}"] = metrics(g.y.to_numpy(), g.p_closed.to_numpy())
    # temps d'inférence (2 yeux = 1 lot de 2)
    model.eval()
    x2 = torch.from_numpy(np.stack([normalize(X[0])] * 2)[:, None])
    with torch.inference_mode():
        for _ in range(5):
            model(x2)
        t0 = time.perf_counter()
        for _ in range(100):
            model(x2)
    report["inference_ms_per_frame"] = (time.perf_counter() - t0) * 10

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "meta": {"input": INPUT_SIZE, "classes": ["closed", "open"]}},
               a.out)
    res = Path("results") / "cnn"
    res.mkdir(parents=True, exist_ok=True)
    (res / "cnn_test_report.json").write_text(json.dumps(report, indent=2))
    dte.to_csv(res / "cnn_test_predictions.csv", index=False)
    print(json.dumps(report, indent=2))
    print(f"[CNN] modèle → {a.out}")


if __name__ == "__main__":
    main()
