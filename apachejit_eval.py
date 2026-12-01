#!/usr/bin/env python3
"""Ochiq benchmark: ApacheJIT (Keshavarz va Nagappan, MSR 2022; CC-BY-4.0) da bir xil protsedura.

Ma'lumot: external/apachejit/apachejit_total.csv (github.com/harsh8398/apachejit, dataset/).
Bo'linish: dataset mualliflari tavsiya qilgan vaqt bo'linishi - o'qitish 2003-2016 yillar,
test 2017-2019 yillar (ularning apachejit_test_large.csv bilan bir xil davr). O'qitish ichida
fit/val = har bir loyiha bo'yicha vaqt tartibida 80/20. Model validatsiya AUC bo'yicha tanlanadi.

Farqlar (cheklov sifatida hisobotda): ApacheJIT'da lt (o'zgarishdan oldingi qatorlar soni) yo'q,
shuning uchun 13 ta Kamei xususiyati ishlatiladi; tuzatish sanasi berilmagani uchun o'qitish
belgilari "oracle" (realistik rejim qo'llanmaydi). Datasetni mualliflari tuzatish commit'larining
bir qismini (kirituvchisi topilganlarini) olib tashlagan, shuning uchun `fix` xususiyati bizning
datasetlarimizdagidan boshqacha taqsimlangan.

    python apachejit_eval.py -o logs/apachejit
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from baselines import evaluate_split, project_table
from train import F, models, temporal_split

RENAME = {"commit_id": "hash", "author_date": "time", "ent": "entropy", "aexp": "exp",
          "arexp": "rexp", "asexp": "sexp"}
FEATS = [f for f in F if f != "lt"]


def load(path):
    df = pd.read_csv(path).rename(columns=RENAME)
    for c in ("buggy", "fix"):
        df[c] = df[c].astype(str).str.lower().eq("true").astype(int)
    df["project"] = df["project"].str.replace("apache/", "", regex=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="external/apachejit/apachejit_total.csv")
    ap.add_argument("--train-until", type=int, default=2016)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("-o", "--out", required=True)
    args = ap.parse_args()
    df = load(args.csv)
    train, test = df[df["year"] <= args.train_until], df[df["year"] > args.train_until]
    fit, val = temporal_split(train, 0.8, 0)
    info = {p: {"n": int(len(g)), "buggy": float(g["buggy"].mean()),
                "train": int((g["year"] <= args.train_until).sum()), "test": int((g["year"] > args.train_until).sum())}
            for p, g in df.groupby("project")}
    print(f"o'qitish {len(train)} ({train['buggy'].mean():.3f}), test {len(test)} ({test['buggy'].mean():.3f})",
          file=sys.stderr)

    val_auc = {}
    for name, m in models(0, signed=True).items():
        m.fit(fit[FEATS], fit["buggy"])
        val_auc[name] = float(roc_auc_score(val["buggy"], m.predict_proba(val[FEATS])[:, 1]))
    best = max(val_auc, key=val_auc.get)
    print(f"validatsiya AUC: {val_auc} -> {best}", file=sys.stderr)

    res = {"best": best, "val_auc": val_auc, "projects": info, "train_until": args.train_until,
           "n_train": len(train), "n_test": len(test),
           "buggy_train": float(train["buggy"].mean()), "buggy_test": float(test["buggy"].mean()),
           "pooled": evaluate_split(fit, val, train, test, args.seeds, best, FEATS, signed=True), "within": {}}
    for proj in sorted(df["project"].unique()):
        tr, te = train[train["project"] == proj], test[test["project"] == proj]
        fi, va = temporal_split(tr, 0.8, 0)
        if len(te) == 0 or min(fi["buggy"].nunique(), va["buggy"].nunique(), te["buggy"].nunique()) < 2:
            print(f"! {proj}: bir sinfli yoki bo'sh qism, o'tkazib yuborildi", file=sys.stderr)
            continue
        print(f"[within] {proj}", file=sys.stderr)
        res["within"][proj] = evaluate_split(fi, va, tr, te, args.seeds, best, FEATS, signed=True)

    metrics = ["auc", "f1", "mcc", "recall@20%effort", "popt", "pci@20%", "ifa"]
    md = [f"ApacheJIT: {len(df)} commit, {df['project'].nunique()} loyiha. O'qitish ≤{args.train_until} "
          f"({len(train)} commit, xatoli {train['buggy'].mean():.1%}), test >{args.train_until} "
          f"({len(test)} commit, xatoli {test['buggy'].mean():.1%}). Xususiyatlar: {len(FEATS)} ta (lt yo'q).",
          "", "Validatsiya AUC (seed 0): " + ", ".join(f"{k} {v:.3f}" for k, v in val_auc.items()) +
          f" → tanlangan: `{best}`.", "", "| Loyiha | commit | xatoli ulush | o'qitish | test |",
          "| --- | --- | --- | --- | --- |"]
    md += [f"| {p} | {v['n']} | {v['buggy']:.1%} | {v['train']} | {v['test']} |" for p, v in info.items()]
    md += ["", "### Pooled (barcha loyihalar, rasmiy yil bo'linishi)", "",
           "| Usul | " + " | ".join(metrics) + " |", "|" + " --- |" * (len(metrics) + 1)]
    for mth, v in res["pooled"].items():
        md.append(f"| {mth} | " + " | ".join("–" if np.isnan(v[k]) else f"{v[k]:.3f}" for k in metrics) + " |")
    t, tests = project_table(res["within"], f"Model ({best}), zichlik", metrics)
    res["tests_within"] = tests
    md += ["", f"### Within-project (loyihalar o'rtachasi, n={len(res['within'])})", "", t]
    with open(args.out + ".json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False, default=float)
    with open(args.out + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
