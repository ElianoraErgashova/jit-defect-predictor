#!/usr/bin/env python3
"""Inson va AI hukmlari mosligi: foiz va Cohen's kappa.

    python agreement.py logs/label_review.csv logs/human_review_original.csv
"""
import sys

import pandas as pd
from sklearn.metrics import cohen_kappa_score

ai = pd.read_csv(sys.argv[1], encoding="utf-8-sig")
hu = pd.read_csv(sys.argv[2], encoding="utf-8-sig")
m = ai.merge(hu, on=["project", "idx", "bic"], suffixes=("_ai", "_human"))
m = m[m["verdict_human"].fillna("").str.strip() != ""]
m["verdict_human"] = m["verdict_human"].str.strip().str.upper()
if m.empty:
    sys.exit("Inson hukmlari hali kiritilmagan (verdict ustuni bo'sh).")
print(f"Baholangan: {len(m)} ta")
print(f"Moslik: {100 * (m.verdict_ai == m.verdict_human).mean():.1f}%")
print(f"Cohen's kappa: {cohen_kappa_score(m.verdict_ai, m.verdict_human):.3f}")
print("\nInson hukmlari bo'yicha aniqlik (TP/n):")
for p, g in m.groupby("project"):
    print(f"  {p}: {100 * (g.verdict_human == 'TP').mean():.1f}% (n={len(g)})")
print(f"  JAMI: {100 * (m.verdict_human == 'TP').mean():.1f}% (n={len(m)})")
print("\nFarq qilgan holatlar:")
print(pd.crosstab(m.verdict_ai, m.verdict_human, rownames=["AI"], colnames=["Inson"]))
for _, r in m[m.verdict_ai != m.verdict_human].iterrows():
    print(f"  {r.project} #{r.idx} {r.bic}: AI={r.verdict_ai}, inson={r.verdict_human} | AI sababi: {r.reason}")
