#!/usr/bin/env python3
"""O'qitishsiz bazaviy usullar bilan solishtirish (experiments.py dagi aynan shu bo'linmalarda):

  - "hajm": xavf = la + ld (katta commit xavfliroq) - AUC uchun;
  - "eng kichik birinchi": 1 / (la + ld) (Yang va boshq., FSE 2016) - effort-aware uchun.

Model natijalari experiments.json (within-project va cross-project LOPO, 10 seed o'rtachasi) dan
olinadi; loyiha darajasida Wilcoxon va Cliff's delta (n = loyihalar soni).

    python size_baseline.py data_issue/*.csv --model-dir model_issue > logs/size_baseline_issue.md
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

import jitdp
from experiments import cliffs_delta, magnitude
from train import temporal_split


def base_metrics(te):
    y = te["buggy"].to_numpy()
    size = (te["la"] + te["ld"]).to_numpy().astype(float)
    if y.sum() == 0 or y.sum() == len(y):
        return None
    r20, popt = jitdp.effort_metrics(y, 1.0 / np.maximum(size, 1), size)
    return {"auc": float(roc_auc_score(y, size)), "recall@20%effort": r20, "popt": popt}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--model-dir", default="model_issue")
    ap.add_argument("--train-frac", type=float, default=0.8)
    ap.add_argument("--immature-days", type=int, default=90)
    args = ap.parse_args()
    df = pd.concat([pd.read_csv(p) for p in args.csv], ignore_index=True)
    ex = json.load(open(os.path.join(args.model_dir, "experiments.json"), encoding="utf-8"))
    best = json.load(open(os.path.join(args.model_dir, "metrics.json"), encoding="utf-8"))["best"]

    rows = {"within": {}, "cross": {}}
    for proj, g in df.groupby("project"):
        _, te = temporal_split(g, args.train_frac, args.immature_days)
        rows["within"][proj] = base_metrics(te)
        # LOPO: chetda qolgan loyihaning yetilgan tarixi (experiments.py bilan bir xil)
        g2 = g.sort_values("time")
        g2 = g2[g2["time"] <= g2["time"].max() - args.immature_days * 86400]
        rows["cross"][proj] = base_metrics(g2)

    print(f"Model: `{best}` (train.py tanlagan). Bazaviy usullar o'qitilmaydi.\n")
    for key, title in (("within", "Within-project"), ("cross", "Cross-project LOPO")):
        projs = [p for p in ex[key] if rows[key].get(p)]
        print(f"### {title} (loyiha darajasi, n={len(projs)})\n")
        print("| Metrika | Model | Bazaviy usul | Wilcoxon p | Cliff's δ (model > bazaviy +) | Kattalik |")
        print("| --- | --- | --- | --- | --- | --- |")
        for k, bname in (("auc", "hajm (la+ld)"), ("recall@20%effort", "eng kichik birinchi"),
                         ("popt", "eng kichik birinchi")):
            m = np.array([np.nanmean([r[k] for r in ex[key][p]["runs"][best]]) for p in projs])
            b = np.array([rows[key][p][k] for p in projs])
            ok = ~np.isnan(m) & ~np.isnan(b)
            m, b = m[ok], b[ok]
            p = wilcoxon(m, b).pvalue if not np.allclose(m, b) else float("nan")
            d = cliffs_delta(m, b)
            print(f"| {k} ({bname}) | {m.mean():.3f} | {b.mean():.3f} | {p:.3g} | {d:+.3f} | {magnitude(d)} |")
        print()
        wins = sum(np.nanmean([r["auc"] for r in ex[key][p]["runs"][best]]) > rows[key][p]["auc"] for p in projs)
        print(f"AUC bo'yicha model hajmdan yaxshi bo'lgan loyihalar: {wins} / {len(projs)}\n")


if __name__ == "__main__":
    main()
