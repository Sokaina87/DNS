"""Étiquetage manuel rapide des vignettes d'yeux (vérité terrain pour le test).

  o : ouvert   c : fermé   x : inexploitable   b : retour   q : sauver et quitter
Les vignettes déjà étiquetées sont sautées. Par défaut on présente d'abord
les cas « unsure » et « closed » (les plus informatifs), puis un échantillon d'« open ».

python -m cnn.label_eyes --index data/eyes/index.csv
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/eyes/index.csv")
    ap.add_argument("--open-sample", type=float, default=0.3)
    a = ap.parse_args()
    df = pd.read_csv(a.index, dtype={"label": str}).fillna({"label": ""})
    rng = np.random.default_rng(0)
    todo = df[df.label == ""]
    pri = todo[todo.weak_label != "open"].index.tolist()
    opn = todo[todo.weak_label == "open"].index.tolist()
    opn = list(rng.choice(opn, int(len(opn) * a.open_sample), replace=False)) if opn else []
    order = pri + opn
    rng.shuffle(order)       # mélange : l'annotateur ne voit pas l'étiquette faible
    k = 0
    keys = {ord("o"): "open", ord("c"): "closed", ord("x"): "bad"}
    while 0 <= k < len(order):
        i = order[k]
        img = cv2.imread(df.at[i, "path"], cv2.IMREAD_GRAYSCALE)
        if img is None:
            k += 1
            continue
        big = cv2.resize(img, (256, 256), interpolation=cv2.INTER_NEAREST)
        big = cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)
        cv2.putText(big, f"{k + 1}/{len(order)}  o/c/x  b  q", (5, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.imshow("Etiquetage yeux", big)
        key = cv2.waitKey(0) & 0xFF
        if key == ord("q"):
            break
        if key == ord("b"):
            k = max(0, k - 1)
            continue
        if key in keys:
            df.at[i, "label"] = keys[key]
            k += 1
            if k % 50 == 0:
                df.to_csv(a.index, index=False)
    df.to_csv(a.index, index=False)
    cv2.destroyAllWindows()
    print(df.label.replace("", "non étiqueté").value_counts())


if __name__ == "__main__":
    main()
