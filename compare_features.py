#!/usr/bin/env python3
"""Xususiyatlar to'plamlarini solishtirish: A = 14 Kamei (process) metrikasi,
B = A + statik kod metrikalari (code_metrics.py, lizard).

Protsedura train.py / experiments.py bilan bir xil: vaqt bo'yicha bo'lish, chegara va model
tanlovi faqat validatsiyada, 10 seed. Pooled, within-project va cross-project (LOPO).

    python compare_features.py --data data --metrics data_code -o model_code --seeds 10
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.inspection import permutation_importance

from code_metrics import CODE_FEATURES
from experiments import METRICS, cliffs_delta, magnitude, run
from train import F, add_labels_arg, temporal_split

SETS = {"A_kamei": list(F), "B_kamei_code": list(F) + CODE_FEATURES}


def load(data_dir, metrics_dir):
    parts = []
    for p in sorted(glob.glob(os.path.join(data_dir, "*.csv"))):
        name = os.path.splitext(os.path.basename(p))[0]
        d = pd.read_csv(p)
        m = pd.read_csv(os.path.join(metrics_dir, f"{name}_metrics.csv"))
        merged = d.merge(m, on="hash", how="left", validate="one_to_one")
        assert merged[CODE_FEATURES].notna().all().all(), name
        parts.append(merged)
    return pd.concat(parts, ignore_index=True)


def paired(a, b):
    """B vs A: Wilcoxon signed-rank (juftlangan) va Cliff's delta (B > A ijobiy)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    diff = b - a
    p = float("nan")
    if not np.allclose(diff, 0):
        try:
            p = float(wilcoxon(b, a).pvalue)
        except ValueError:
            pass
    d = float(cliffs_delta(b, a))
    return {"A": float(a.mean()), "B": float(b.mean()), "p": p, "delta": d,
            "magnitude": magnitude(d), "n": len(a)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--metrics", default="data_code")
    ap.add_argument("-o", "--out", default="model_code")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--train-frac", type=float, default=0.8)
    ap.add_argument("--immature-days", type=int, default=90)
    add_labels_arg(ap)
    args = ap.parse_args()
    df = load(args.data, args.metrics)
    os.makedirs(args.out, exist_ok=True)
    res = {"sets": SETS, "labels": args.labels, "pooled": {}, "within": {}, "cross": {}}

    # pooled
    train, test = temporal_split(df, args.train_frac, args.immature_days, args.labels)
    fit, val = temporal_split(train, 0.8, 0)
    kept = {}
    for s, feats in SETS.items():
        kept[s] = {}
        print(f"[pooled] {s}", file=sys.stderr)
        res["pooled"][s] = run(fit, val, train, test, args.seeds, feats, signed=True, keep=kept[s])
    # loyiha bo'yicha
    for proj, g in df.groupby("project"):
        tr, te = temporal_split(g, args.train_frac, args.immature_days, args.labels)
        fi, va = temporal_split(tr, 0.8, 0)
        if min(fi["buggy"].nunique(), va["buggy"].nunique(), te["buggy"].nunique()) < 2:
            continue
        res["within"][proj] = {s: run(fi, va, tr, te, args.seeds, f, signed=True) for s, f in SETS.items()}
        print(f"[within] {proj}", file=sys.stderr)
    for proj in sorted(df["project"].unique()):
        src, tgt = df[df["project"] != proj], df[df["project"] == proj]
        tgt = tgt[tgt["time"] <= tgt["time"].max() - args.immature_days * 86400]
        src_tr, _ = temporal_split(src, 1.0, args.immature_days)
        fi, va = temporal_split(src_tr, 0.8, 0)
        res["cross"][proj] = {s: run(fi, va, src_tr, tgt, args.seeds, f, signed=True) for s, f in SETS.items()}
        print(f"[cross] {proj}", file=sys.stderr)

    # model tanlovi: har bir to'plam uchun validatsiya AUC (pooled) bo'yicha
    sel = {s: max(r, key=lambda n: np.mean([x["val_auc"] for x in r[n]])) for s, r in res["pooled"].items()}
    res["selected"] = sel
    models = list(res["pooled"]["A_kamei"])

    # B vs A har bir model uchun
    stats = {"pooled": {}, "within": {}, "cross": {}, "within_project_level": {},
             "cross_project_level": {}}
    for m in models:
        stats["pooled"][m] = {k: paired([r[k] for r in res["pooled"]["A_kamei"][m]],
                                        [r[k] for r in res["pooled"]["B_kamei_code"][m]]) for k in METRICS}
        for key in ("within", "cross"):
            a = {k: [] for k in METRICS}; b = {k: [] for k in METRICS}
            pa = {k: [] for k in METRICS}; pb = {k: [] for k in METRICS}
            for v in res[key].values():
                for k in METRICS:
                    xa = [r[k] for r in v["A_kamei"][m]]; xb = [r[k] for r in v["B_kamei_code"][m]]
                    a[k] += xa; b[k] += xb
                    pa[k].append(float(np.nanmean(xa))); pb[k].append(float(np.nanmean(xb)))
            stats[key][m] = {k: paired(a[k], b[k]) for k in METRICS}
            stats[f"{key}_project_level"][m] = {k: paired(pa[k], pb[k]) for k in METRICS}
    res["stats"] = stats

    # B to'plamida tanlangan model uchun permutation importance (pooled test, seed 0)
    mb = kept["B_kamei_code"][sel["B_kamei_code"]]
    imp = permutation_importance(mb, test[SETS["B_kamei_code"]], test["buggy"], scoring="roc_auc",
                                 n_repeats=10, random_state=0)
    res["perm_importance_B"] = sorted(zip(SETS["B_kamei_code"], imp.importances_mean.tolist()),
                                      key=lambda x: -x[1])
    res["n"] = {"train": len(train), "test": len(test)}

    json.dump(res, open(os.path.join(args.out, "compare.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)

    # markdown
    def tbl(runs_by_set):
        out = ["| To'plam | Model | " + " | ".join(METRICS) + " |", "|" + " --- |" * (len(METRICS) + 2)]
        for s, runs in runs_by_set.items():
            for m, rs in runs.items():
                out.append(f"| {s} | {m} | " + " | ".join(
                    f"{np.nanmean([r[k] for r in rs]):.3f} ± {np.nanstd([r[k] for r in rs]):.3f}"
                    for k in METRICS) + " |")
        return "\n".join(out)

    md = [f"## Pooled (train {len(train)}, test {len(test)})", tbl(res["pooled"]),
          f"\nValidatsiya AUC bo'yicha tanlangan: A = {sel['A_kamei']}, B = {sel['B_kamei_code']}"]
    md.append("\n## Within-project va cross-project: AUC va Popt (o'rtacha 10 seed)")
    md.append("| Sozlama | Loyiha | Model | AUC A | AUC B | Popt A | Popt B |")
    md.append("| --- | --- | --- | --- | --- | --- | --- |")
    for key in ("within", "cross"):
        for proj, v in res[key].items():
            for m in models:
                f = lambda s, k: np.nanmean([r[k] for r in v[s][m]])
                md.append(f"| {key} | {proj} | {m} | {f('A_kamei','auc'):.3f} | {f('B_kamei_code','auc'):.3f} | "
                          f"{f('A_kamei','popt'):.3f} | {f('B_kamei_code','popt'):.3f} |")
    nw, nc = len(res["within"]), len(res["cross"])
    for key, title in (("pooled", "Pooled (n=10 seed)"), ("within", f"Within ({nw}x10 juft)"),
                       ("cross", f"Cross ({nc}x10 juft)"), ("within_project_level", f"Within, loyiha darajasi (n={nw})"),
                       ("cross_project_level", f"Cross, loyiha darajasi (n={nc})")):
        md += [f"\n### B vs A: {title}", "| Model | Metrika | A | B | Wilcoxon p | Cliff's δ (B>A +) | Kattalik |",
               "| --- | --- | --- | --- | --- | --- | --- |"]
        for m in models:
            for k in ("auc", "f1", "mcc", "recall@20%effort", "popt"):
                s = stats[key][m][k]
                md.append(f"| {m} | {k} | {s['A']:.3f} | {s['B']:.3f} | {s['p']:.3g} | {s['delta']:+.3f} | {s['magnitude']} |")
    md += ["\n## Permutation importance (B, " + sel["B_kamei_code"] + ", pooled test, ΔAUC)",
           "| # | Xususiyat | ΔAUC |", "| --- | --- | --- |"]
    md += [f"| {i+1} | {n} | {v:+.4f} |" for i, (n, v) in enumerate(res["perm_importance_B"])]
    open(os.path.join(args.out, "compare.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md[:12]))


if __name__ == "__main__":
    main()
