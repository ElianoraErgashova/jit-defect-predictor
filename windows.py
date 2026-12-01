#!/usr/bin/env python3
"""Bir nechta vaqt oynasida baholash (xalqaro maqola, 5-band).

Har bir loyihaning yetilgan tarixi (oxirgi --immature-days kun tashlangan) uchun cutoff'lar
f = 0.5, 0.6, 0.7, 0.8, 0.9: test = (f, f + 0.1] oralig'idagi commit'lar, o'qitish = cutoff'gacha
bo'lgan HAMMA commit'lar (kengayib boruvchi oyna). O'qitish belgilari doim realistik
(train.realistic_labels: cutoff'da ma'lum bo'lgan tuzatishlar; oxirgi wait kun noma'lumlari chiqariladi).

  - within: faqat shu loyihaning o'tmishi;
  - cross (vaqtga mos): boshqa loyihalarning cutoff'dan OLDINGI commit'lari (oddiy LOPO'dagi
    loyihalar orasidagi kelajak ma'lumoti muammosi yo'q).

Usullar va ko'rsatkichlar baselines.py dagi bilan bir xil. Statistika (bloklar = loyiha x oyna):
Friedman testi + Nemenyi critical difference (Demšar, JMLR 2006) o'rtacha o'rinlar bo'yicha va
Model (zichlik) ga nisbatan Wilcoxon + Holm.

    python windows.py data_issue/*.csv --model-dir model_issue_rt -o logs/windows_issue
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, studentized_range

from baselines import evaluate_split, project_table
from train import realistic_labels, temporal_split

CUTS = [0.5, 0.6, 0.7, 0.8, 0.9]
WIDTH = 0.1


def mature(g, days):
    g = g.sort_values("time")
    return g[g["time"] <= g["time"].max() - days * 86400]


def ok(*parts):
    return all(p["buggy"].nunique() == 2 for p in parts)


def friedman_nemenyi(blocks, methods, metric, higher=True):
    """blocks: [{usul: {metrika: qiymat}}]. Qaytaradi: (Friedman p, o'rtacha o'rinlar, CD)."""
    M = np.array([[b[m][metric] for m in methods] for b in blocks], float)
    M = M[~np.isnan(M).any(1)]
    n, k = M.shape
    ranks = np.array([rankdata(-r if higher else r) for r in M])  # 1 = eng yaxshi
    p = float(friedmanchisquare(*M.T).pvalue)
    q = studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2)
    cd = q * np.sqrt(k * (k + 1) / (6 * n))
    return p, dict(zip(methods, ranks.mean(0))), float(cd), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--model-dir", default="model_issue_rt")
    ap.add_argument("--immature-days", type=int, default=90)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("-o", "--out", required=True)
    args = ap.parse_args()
    df = pd.concat([pd.read_csv(p) for p in args.csv], ignore_index=True)
    best = json.load(open(os.path.join(args.model_dir, "metrics.json"), encoding="utf-8"))["best"]
    mat = {p: mature(g, args.immature_days) for p, g in df.groupby("project")}
    res = {"best": best, "cuts": CUTS, "width": WIDTH, "seeds": args.seeds, "within": {}, "cross": {}}
    for proj, g in mat.items():
        n = len(g)
        for f in CUTS:
            a, b = int(n * f), int(n * (f + WIDTH)) if f + WIDTH < 1 else n
            te = g.iloc[a:b]
            cutoff = te["time"].iloc[0]
            key = f"{proj}@{f:.1f}"
            tr = realistic_labels(g.iloc[:a], cutoff, args.immature_days)
            fi, va = temporal_split(tr, 0.8, 0)
            if ok(fi, va, te):
                res["within"][key] = evaluate_split(fi, va, tr, te, args.seeds, best)
            src = pd.concat([s[s["time"] < cutoff] for p, s in mat.items() if p != proj])
            src = realistic_labels(src, cutoff, args.immature_days)
            sfi, sva = temporal_split(src, 0.8, 0)
            if len(src) and ok(sfi, sva, te):
                res["cross"][key] = evaluate_split(sfi, sva, src, te, args.seeds, best)
            print(f"{key}: test {len(te)}, within train {len(tr)}, cross train {len(src)}", file=sys.stderr)

    metrics = ["auc", "f1", "mcc", "recall@20%effort", "popt", "pci@20%", "ifa"]
    ref = f"Model ({best}), zichlik"
    md = [f"Model: `{best}` ({args.model_dir}); oynalar: cutoff {CUTS}, test kengligi {WIDTH}; "
          f"o'qitish belgilari realistik; seed {args.seeds}.", ""]
    res["friedman"] = {}
    for key, title in (("within", "Within-project"), ("cross", "Cross-project (vaqtga mos)")):
        blocks = list(res[key].values())
        t, tests = project_table(res[key], ref, metrics)
        res[f"tests_{key}"] = tests
        md += [f"### {title}: {len(blocks)} ta loyiha x oyna", "", t, ""]
        res["friedman"][key] = {}
        for metric, methods in (
                ("auc", [m for m in blocks[0] if "zichlik" not in m and "CBS" not in m]),
                ("popt", [m for m in blocks[0] if m != "Hajm (la+ld)"]),
                ("recall@20%effort", [m for m in blocks[0] if m != "Hajm (la+ld)"])):
            p, ranks, cd, n = friedman_nemenyi(blocks, methods, metric)
            res["friedman"][key][metric] = {"p": p, "ranks": ranks, "cd": cd, "n": n}
            md += [f"Friedman ({metric}, n={n}): p = {p:.3g}; Nemenyi CD (α=0.05) = {cd:.3f}. "
                   "O'rtacha o'rin (1 = eng yaxshi; farq CD dan kichik bo'lsa, ahamiyatli emas):", "",
                   "| Usul | o'rtacha o'rin |", "| --- | --- |"]
            md += [f"| {m} | {r:.2f} |" for m, r in sorted(ranks.items(), key=lambda x: x[1])] + [""]
    with open(args.out + ".json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False, default=float)
    with open(args.out + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
