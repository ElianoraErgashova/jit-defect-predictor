#!/usr/bin/env python3
"""Giperparametrlarni sozlash (xalqaro maqola, 6-band): standart sozlamalar va sozlangan modellar.

Protsedura (test hech qachon tanlovda ishlatilmaydi):
  - har bir model oilasi uchun nomzodlar = standart sozlama (train.models) + tasodifiy qidiruv
    (ParameterSampler, random_state=0, --n-iter ta; LR uchun to'liq panjara);
  - nomzod fit qismida o'qitiladi, validatsiya AUC bo'yicha eng yaxshisi tanlanadi (fit/val =
    o'qitish ichida vaqt tartibida 80/20, train.py dagi bilan bir xil);
  - tanlangan sozlama bilan train.py protsedurasi: chegara fit/val da (F1), so'ng butun o'qitish
    qismida qayta o'qitiladi va testda bir marta baholanadi. Standart sozlama ham aynan shunday.
  - "Validatsiya bo'yicha eng yaxshi oila": oilalar ichidan validatsiya AUC bo'yicha (standart va
    sozlangan uchun alohida).

Sozlamalar: pooled va within-project (o'qitish belgilari --labels), cross-project LOPO
(experiments.py dagi bilan bir xil: manba loyihalar butun yetilgan tarixi bilan). Bitta seed (0).
Loyiha darajasida: standart va sozlangan Wilcoxon (Holm) va Cliff's delta.

    python tune.py data_issue/*.csv --labels realistic -o logs/tuning_issue_rt
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import ParameterGrid, ParameterSampler
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

import jitdp
from baselines import holm
from experiments import cliffs_delta, magnitude
from train import F, add_labels_arg, best_threshold, temporal_split

DEFAULTS = {  # train.models() dagi qiymatlar
    "Logistik regressiya": {"C": 1.0, "class_weight": "balanced"},
    "Random Forest": {"n_estimators": 300, "min_samples_leaf": 3, "max_features": "sqrt",
                      "max_depth": None, "class_weight": "balanced"},
    "HistGradientBoosting": {"max_iter": 300, "learning_rate": 0.05, "max_leaf_nodes": 31,
                             "min_samples_leaf": 20, "l2_regularization": 0.0, "class_weight": "balanced"},
    "LightGBM": {"n_estimators": 400, "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 20,
                 "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 0.0, "class_weight": "balanced"},
}
SPACES = {
    "Logistik regressiya": {"C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0], "class_weight": ["balanced", None]},
    "Random Forest": {"n_estimators": [100, 300, 500], "min_samples_leaf": [1, 3, 5, 10, 20],
                      "max_features": ["sqrt", 0.5, None], "max_depth": [None, 10, 20],
                      "class_weight": ["balanced", "balanced_subsample"]},
    "HistGradientBoosting": {"max_iter": [100, 200, 300, 500], "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
                             "max_leaf_nodes": [15, 31, 63, 127], "min_samples_leaf": [10, 20, 50, 100],
                             "l2_regularization": [0.0, 0.1, 1.0, 10.0], "class_weight": ["balanced", None]},
    "LightGBM": {"n_estimators": [100, 200, 400, 800], "learning_rate": [0.01, 0.03, 0.05, 0.1],
                 "num_leaves": [15, 31, 63, 127], "min_child_samples": [10, 20, 50, 100],
                 "subsample": [0.6, 0.8, 1.0], "colsample_bytree": [0.6, 0.8, 1.0],
                 "reg_lambda": [0.0, 1.0, 10.0], "class_weight": ["balanced", None]},
}
METRICS = ["auc", "f1", "mcc", "recall@20%effort", "popt", "popt_zichlik", "r20_zichlik"]


def make(fam, p, seed=0):
    log = ("log", FunctionTransformer(np.log1p))
    if fam == "Logistik regressiya":
        return Pipeline([log, ("sc", StandardScaler()), ("m", LogisticRegression(max_iter=2000, **p))])
    if fam == "Random Forest":
        return Pipeline([log, ("m", RandomForestClassifier(n_jobs=1, random_state=seed, **p))])
    if fam == "HistGradientBoosting":
        return Pipeline([log, ("m", HistGradientBoostingClassifier(early_stopping=False, random_state=seed, **p))])
    from lightgbm import LGBMClassifier
    return Pipeline([log, ("m", LGBMClassifier(subsample_freq=1, random_state=seed, n_jobs=1, verbose=-1, **p))])


def candidates(fam, n_iter):
    sp = SPACES[fam]
    rest = list(ParameterGrid(sp)) if fam == "Logistik regressiya" else list(ParameterSampler(sp, n_iter, random_state=0))
    out = [DEFAULTS[fam]]
    for c in rest:
        if c != DEFAULTS[fam] and c not in out:
            out.append(c)
    return out


def val_auc(fam, p, fit, val):
    m = make(fam, p).fit(fit[F], fit["buggy"])
    return float(roc_auc_score(val["buggy"], m.predict_proba(val[F])[:, 1]))


def test_eval(fam, p, fit, val, train, test):
    m = make(fam, p).fit(fit[F], fit["buggy"])
    vp = m.predict_proba(val[F])[:, 1]
    thr = best_threshold(val["buggy"].to_numpy(), vp)
    m.fit(train[F], train["buggy"])
    y = test["buggy"].to_numpy()
    pr = m.predict_proba(test[F])[:, 1]
    eff = (test["la"] + test["ld"]).to_numpy().astype(float)
    r20, popt = jitdp.effort_metrics(y, pr, eff)
    r20z, poptz = jitdp.effort_metrics(y, pr / np.maximum(eff, 1), eff)
    return {"auc": float(roc_auc_score(y, pr)), "f1": float(f1_score(y, pr >= thr, zero_division=0)),
            "mcc": float(matthews_corrcoef(y, pr >= thr)), "recall@20%effort": r20, "popt": popt,
            "popt_zichlik": poptz, "r20_zichlik": r20z}


def tune_split(fit, val, train, test, n_iter, jobs, fams):
    jobs_list = [(fam, p) for fam in fams for p in candidates(fam, n_iter)]
    aucs = Parallel(n_jobs=jobs)(delayed(val_auc)(fam, p, fit, val) for fam, p in jobs_list)
    out = {}
    for fam in fams:
        rows = [(p, a) for (f, p), a in zip(jobs_list, aucs) if f == fam]
        best_p, best_a = max(rows, key=lambda r: r[1])
        out[fam] = {"default_params": DEFAULTS[fam], "default_val_auc": rows[0][1],
                    "tuned_params": best_p, "tuned_val_auc": best_a, "n_candidates": len(rows)}
    evals = Parallel(n_jobs=jobs)(delayed(test_eval)(fam, out[fam][k], fit, val, train, test)
                                  for fam in fams for k in ("default_params", "tuned_params"))
    for i, fam in enumerate(fams):
        out[fam]["default"], out[fam]["tuned"] = evals[2 * i], evals[2 * i + 1]
    for kind in ("default", "tuned"):
        sel = max(fams, key=lambda f: out[f][f"{kind}_val_auc"])
        out[f"_best_{kind}"] = {"family": sel, **out[sel][kind]}
    return out


def ok(*parts):
    return all(p["buggy"].nunique() == 2 for p in parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--train-frac", type=float, default=0.8)
    ap.add_argument("--immature-days", type=int, default=90)
    ap.add_argument("--n-iter", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--settings", default="pooled,within,cross")
    ap.add_argument("-o", "--out", required=True)
    add_labels_arg(ap)
    args = ap.parse_args()
    try:
        import lightgbm  # noqa: F401
        fams = list(DEFAULTS)
    except ImportError:
        fams = [f for f in DEFAULTS if f != "LightGBM"]
    df = pd.concat([pd.read_csv(p) for p in args.csv], ignore_index=True)
    res = {"labels": args.labels, "n_iter": args.n_iter, "spaces": SPACES, "defaults": DEFAULTS,
           "pooled": None, "within": {}, "cross": {}}
    settings = args.settings.split(",")
    t0 = time.time()
    if "pooled" in settings:
        train, test = temporal_split(df, args.train_frac, args.immature_days, args.labels)
        fit, val = temporal_split(train, 0.8, 0)
        res["pooled"] = tune_split(fit, val, train, test, args.n_iter, args.jobs, fams)
        print(f"[pooled] {time.time() - t0:.0f}s", file=sys.stderr)
    if "within" in settings:
        for proj, g in df.groupby("project"):
            tr, te = temporal_split(g, args.train_frac, args.immature_days, args.labels)
            fi, va = temporal_split(tr, 0.8, 0)
            if not ok(fi, va, te):
                print(f"! {proj}: bir sinfli qism, o'tkazib yuborildi", file=sys.stderr)
                continue
            res["within"][proj] = tune_split(fi, va, tr, te, args.n_iter, args.jobs, fams)
            print(f"[within] {proj} {time.time() - t0:.0f}s", file=sys.stderr)
    if "cross" in settings:
        for proj in sorted(df["project"].unique()):
            src, tgt = df[df["project"] != proj], df[df["project"] == proj]
            tgt = tgt[tgt["time"] <= tgt["time"].max() - args.immature_days * 86400]
            src_tr, _ = temporal_split(src, 1.0, args.immature_days)
            fi, va = temporal_split(src_tr, 0.8, 0)
            res["cross"][proj] = tune_split(fi, va, src_tr, tgt, args.n_iter, args.jobs, fams)
            print(f"[cross] -> {proj} {time.time() - t0:.0f}s", file=sys.stderr)

    cols = ["val AUC"] + METRICS
    md = [f"Giperparametr sozlash: tasodifiy qidiruv, har oila uchun standart + {args.n_iter} nomzod "
          f"(LR: to'liq panjara); tanlov validatsiya AUC bo'yicha; o'qitish belgilari `{args.labels}` "
          "(cross LOPO: manba butun tarix bilan); seed 0. `zichlik` = ehtimollik / (la+ld) tartibi.", ""]

    def row(name, v, va):
        return f"| {name} | {va:.3f} | " + " | ".join(f"{v[k]:.3f}" for k in METRICS) + " |"

    head = ["| Model | " + " | ".join(cols) + " |", "|" + " --- |" * (len(cols) + 1)]
    if res["pooled"]:
        r = res["pooled"]
        md += ["### Pooled", ""] + head
        for fam in fams:
            md.append(row(f"{fam}, standart", r[fam]["default"], r[fam]["default_val_auc"]))
            md.append(row(f"{fam}, sozlangan", r[fam]["tuned"], r[fam]["tuned_val_auc"]))
        for kind, lab in (("default", "standart"), ("tuned", "sozlangan")):
            b = r[f"_best_{kind}"]
            md.append(row(f"**Validatsiya bo'yicha tanlangan, {lab}: {b['family']}**", b,
                          r[b["family"]][f"{kind}_val_auc"]))
        md += ["", "Tanlangan sozlamalar (pooled):", ""]
        md += [f"- {fam}: `{json.dumps(r[fam]['tuned_params'], ensure_ascii=False)}`" for fam in fams] + [""]
    res["tests"] = {}
    for key, title in (("within", "Within-project"), ("cross", "Cross-project LOPO")):
        per = res[key]
        if not per:
            continue
        projs = sorted(per)
        md += [f"### {title} (loyihalar o'rtachasi, n={len(projs)})", ""] + head
        names = fams + ["_best"]
        for fam in names:
            for kind, lab in (("default", "standart"), ("tuned", "sozlangan")):
                if fam == "_best":
                    vs = [per[p][f"_best_{kind}"] for p in projs]
                    va = [per[p][per[p][f"_best_{kind}"]["family"]][f"{kind}_val_auc"] for p in projs]
                    name = f"Validatsiya bo'yicha tanlangan oila, {lab}"
                else:
                    vs = [per[p][fam][kind] for p in projs]
                    va = [per[p][fam][f"{kind}_val_auc"] for p in projs]
                    name = f"{fam}, {lab}"
                md.append(row(name, {k: float(np.nanmean([v[k] for v in vs])) for k in METRICS}, float(np.mean(va))))
        tests = []
        for fam in names:
            for k in ("auc", "popt_zichlik"):
                if fam == "_best":
                    a = np.array([per[p]["_best_tuned"][k] for p in projs])
                    b = np.array([per[p]["_best_default"][k] for p in projs])
                else:
                    a = np.array([per[p][fam]["tuned"][k] for p in projs])
                    b = np.array([per[p][fam]["default"][k] for p in projs])
                if np.allclose(a, b):
                    pv = float("nan")
                else:
                    pv = float(wilcoxon(a, b).pvalue)
                d = float(cliffs_delta(a, b))
                tests.append({"family": "Tanlangan oila" if fam == "_best" else fam, "metric": k,
                              "tuned": float(a.mean()), "default": float(b.mean()), "p": pv, "delta": d,
                              "better": int((a > b).sum()), "worse": int((a < b).sum()), "n": len(projs)})
        for t, h in zip(tests, holm([t["p"] for t in tests])):
            t["holm"] = float(h)
        res["tests"][key] = tests
        md += ["", f"Sozlangan va standart (loyiha darajasida, Cliff's δ > 0: sozlangan yaxshiroq; "
                   f"Holm {len(tests)} ta solishtiruvga birga):", "",
               "| Oila | Metrika | standart | sozlangan | yaxshi/yomon loyihalar | Wilcoxon p | Holm p | δ | Kattalik |",
               "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        md += [f"| {t['family']} | {t['metric']} | {t['default']:.3f} | {t['tuned']:.3f} | {t['better']}/{t['worse']} | "
               f"{t['p']:.3g} | {t['holm']:.3g} | {t['delta']:+.3f} | {magnitude(t['delta'])} |" for t in tests]
        sel = {}
        for p in projs:
            sel[per[p]["_best_tuned"]["family"]] = sel.get(per[p]["_best_tuned"]["family"], 0) + 1
        md += ["", "Validatsiya bo'yicha tanlangan oila (sozlangan): " +
               ", ".join(f"{k} {v}" for k, v in sorted(sel.items(), key=lambda x: -x[1])), ""]
    res["seconds"] = time.time() - t0
    with open(args.out + ".json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False, default=float)
    with open(args.out + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
