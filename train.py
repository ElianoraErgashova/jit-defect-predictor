#!/usr/bin/env python3
"""Modellarni vaqt bo'yicha bo'lingan ma'lumotda o'qitadi va solishtiradi.

    python train.py data/*.csv -o model
"""
import argparse
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (f1_score, matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

import jitdp

F = jitdp.FEATURES


def models(seed, signed=False):
    """signed=True: manfiy bo'lishi mumkin bo'lgan xususiyatlar uchun jitdp.slog1p
    (manfiy bo'lmagan qiymatlarda np.log1p bilan bir xil natija beradi)."""
    fn = jitdp.slog1p if signed else np.log1p
    log = lambda: ("log", FunctionTransformer(fn))
    out = {
        "Logistik regressiya": Pipeline([log(), ("sc", StandardScaler()), ("m", LogisticRegression(
            max_iter=2000, class_weight="balanced"))]),
        "Random Forest": Pipeline([log(), ("m", RandomForestClassifier(
            n_estimators=300, min_samples_leaf=3, class_weight="balanced",
            n_jobs=-1, random_state=seed))]),
        "HistGradientBoosting": Pipeline([log(), ("m", HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, class_weight="balanced", early_stopping=False,
            random_state=seed))]),
    }
    try:
        from lightgbm import LGBMClassifier
        out["LightGBM"] = Pipeline([log(), ("m", LGBMClassifier(
            n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, class_weight="balanced", random_state=seed, verbose=-1))])
    except ImportError:
        if seed == 0:
            print("! lightgbm o'rnatilmagan: LightGBM solishtiruvdan tushib qoldi", file=sys.stderr)
    return out


LABELS = ("oracle", "realistic")


def add_labels_arg(ap):
    ap.add_argument("--labels", choices=LABELS, default="oracle",
                    help="realistic: o'qitish belgilari faqat test boshlanishigacha ma'lum bo'lgan "
                         "tuzatishlardan (CSV'da fix_time ustuni kerak); oracle: butun tarix bo'yicha")


def realistic_labels(tr, cutoff, wait_days):
    """O'qitish qismi belgilarini `cutoff` (test davrining boshlanishi) paytidagi holatga keltiradi.

    - buggy=1 faqat uni topgan eng erta tuzatish cutoff'dan OLDIN bo'lsa (aks holda bu belgi o'qitish
      paytida hali ma'lum emas edi);
    - cutoff'dan oldingi oxirgi `wait_days` kundagi, hali xatoli deb topilmagan commit'lar o'qitishdan
      chiqariladi: ularning "toza" ekani hali ma'lum emas (butun dataset uchun ishlatilgan
      immature_days qoidasining o'zi, shu cutoff'ga nisbatan)."""
    if "fix_time" not in tr.columns:
        raise SystemExit("--labels realistic uchun CSV'da fix_time ustuni kerak (mine.py bilan qayta yig'ing)")
    tr = tr.copy()
    known = tr["fix_time"].notna() & (tr["fix_time"] < cutoff)
    tr["buggy"] = (tr["buggy"].astype(bool) & known).astype(int)
    young = tr["time"] > cutoff - wait_days * 86400
    return tr[~(young & (tr["buggy"] == 0))]


def temporal_split(df, frac, immature_days, labels="oracle"):
    """Har bir loyiha alohida: oxirgi `immature_days` kun tashlanadi (belgilar hali to'liq emas),
    qolganining dastlabki `frac` qismi o'qitish, oxiri test.
    labels="realistic": o'qitish qismi belgilari test boshlanishidagi holatda (realistic_labels);
    test belgilari o'zgarmaydi."""
    tr, te = [], []
    for _, g in df.groupby("project"):
        g = g.sort_values("time")
        g = g[g["time"] <= g["time"].max() - immature_days * 86400]
        k = int(len(g) * frac)
        a, b = g.iloc[:k], g.iloc[k:]
        if labels == "realistic" and len(b):
            a = realistic_labels(a, b["time"].iloc[0], immature_days)
        tr.append(a)
        te.append(b)
    return pd.concat(tr), pd.concat(te)


def best_threshold(y, p):
    grid = np.linspace(0.05, 0.95, 37)
    return float(max(grid, key=lambda t: f1_score(y, p >= t, zero_division=0)))


def evaluate(y, p, thr, effort):
    pred = p >= thr
    r20, popt = jitdp.effort_metrics(y, p, effort)
    return {
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "auc": roc_auc_score(y, p) if len(set(y)) > 1 else float("nan"),
        "mcc": matthews_corrcoef(y, pred),
        "recall@20%effort": r20,
        "popt": popt,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("-o", "--out", default="model")
    ap.add_argument("--train-frac", type=float, default=0.8)
    ap.add_argument("--immature-days", type=int, default=90)
    ap.add_argument("--seeds", type=int, default=10)
    add_labels_arg(ap)
    args = ap.parse_args()

    df = pd.concat([pd.read_csv(p) for p in args.csv], ignore_index=True)
    train, test = temporal_split(df, args.train_frac, args.immature_days, args.labels)
    fit, val = temporal_split(train, 0.8, 0)
    for name, part in (("o'qitish", train), ("test", test)):
        print(f"{name}: {len(part)} commit, xato kirituvchi {part['buggy'].mean() * 100:.1f}%")
    if train["buggy"].nunique() < 2 or test["buggy"].nunique() < 2:
        sys.exit("Belgilangan xatolar yetarli emas: tuzatish commit'lari topilmadi yoki tarix juda qisqa.")

    eff_te = (test["la"] + test["ld"]).to_numpy()
    results, runs = {}, {}
    for seed in range(args.seeds):
        for name, model in models(seed).items():
            model.fit(fit[F], fit["buggy"])
            thr = best_threshold(val["buggy"].to_numpy(), model.predict_proba(val[F])[:, 1])
            val_auc = roc_auc_score(val["buggy"], model.predict_proba(val[F])[:, 1])
            model.fit(train[F], train["buggy"])
            m = evaluate(test["buggy"].to_numpy(), model.predict_proba(test[F])[:, 1], thr, eff_te)
            m["val_auc"] = val_auc
            runs.setdefault(name, []).append(m)
            if seed == 0:
                results[name] = (model, thr)

    summary = {n: {k: {"mean": float(np.nanmean([r[k] for r in rs])),
                       "std": float(np.nanstd([r[k] for r in rs]))}
                   for k in rs[0]} for n, rs in runs.items()}
    # Eng yaxshi model test bo'yicha emas, validatsiya AUC bo'yicha tanlanadi
    best = max(summary, key=lambda n: summary[n]["val_auc"]["mean"])
    model, thr = results[best]

    imp = permutation_importance(model, test[F], test["buggy"], scoring="roc_auc",
                                 n_repeats=10, random_state=0)
    importance = sorted(zip(F, imp.importances_mean.tolist()), key=lambda x: -x[1])

    os.makedirs(args.out, exist_ok=True)
    # SHAP LinearExplainer uchun fon to'plami: faqat o'qitish qismidan
    background = train[F].sample(min(500, len(train)), random_state=0).reset_index(drop=True)
    joblib.dump({"model": model, "features": F, "threshold": thr, "name": best,
                 "background": background},
                os.path.join(args.out, "model.joblib"))
    meta = {"best": best, "threshold": thr, "n_train": len(train), "n_test": len(test),
            "buggy_share_train": float(train["buggy"].mean()),
            "buggy_share_test": float(test["buggy"].mean()),
            "projects": sorted(df["project"].unique().tolist()), "seeds": args.seeds, "labels": args.labels,
            "metrics": summary, "permutation_importance": importance}
    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    cols = ["precision", "recall", "f1", "auc", "mcc", "recall@20%effort", "popt"]
    lines = ["| Model | " + " | ".join(cols) + " |", "|" + " --- |" * (len(cols) + 1)]
    for n, s in summary.items():
        lines.append(f"| {n} | " + " | ".join(
            f"{s[c]['mean']:.3f} ± {s[c]['std']:.3f}" for c in cols) + " |")
    table = "\n".join(lines)
    with open(os.path.join(args.out, "results.md"), "w", encoding="utf-8") as f:
        f.write(table + "\n")
    print("\n" + table)
    print(f"\nTanlangan model: {best} (chegara {thr:.2f}) -> {args.out}/model.joblib")
    print("Eng muhim xususiyatlar:", ", ".join(f"{k} ({v:+.3f})" for k, v in importance[:5]))


if __name__ == "__main__":
    main()


