#!/usr/bin/env python3
"""Qo'lda baholash CSV faylidan SZZ belgilari aniqligini hisoblaydi.

    python label_precision.py logs/label_review.csv
"""
import sys
import pandas as pd

d = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "logs/label_review.csv")
t = d.pivot_table(index="project", columns="verdict", values="idx", aggfunc="count", fill_value=0)
t.loc["JAMI"] = t.sum()
t["n"] = t[["TP", "FP", "UNCLEAR"]].sum(axis=1)
t["TP/n %"] = (100 * t["TP"] / t["n"]).round(1)
t["TP/(TP+FP) %"] = (100 * t["TP"] / (t["TP"] + t["FP"])).round(1)
print("| Loyiha | TP | FP | Noaniq | n | Aniqlik TP/n | Aniqlik TP/(TP+FP) |")
print("| --- | --- | --- | --- | --- | --- | --- |")
for p, r in t.iterrows():
    print(f"| {p} | {int(r.TP)} | {int(r.FP)} | {int(r.UNCLEAR)} | {int(r.n)} | {r['TP/n %']}% | {r['TP/(TP+FP) %']}% |")
