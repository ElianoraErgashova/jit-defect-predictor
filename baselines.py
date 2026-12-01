#!/usr/bin/env python3
"""Adabiyotdagi bazaviy usullar bilan bir xil bo'linmalarda solishtirish (xalqaro maqola, 3-band).

Usullar (hammasi experiments.py dagi aynan shu bo'linmalarda; tanlov faqat validatsiyada):
  - Model: train.py tanlagan model (metrics.json "best"), ikki tartib bilan:
      "xavf" (ehtimollik) va "zichlik" (ehtimollik / o'zgargan qatorlar);
  - LR (Kamei va boshq., 2013 xususiyatlari) - xavf va zichlik;
  - LApredict (Zeng va boshq., ISSTA 2021): faqat log(la) dan logistik regressiya;
  - CBS+ (Huang, Xia, Lo, EMSE 2019): LR "xatoli" deb tasniflagan commit'lar birinchi, har bir guruh
    ichida ehtimollik / o'zgargan qatorlar bo'yicha; chegara validatsiyada (F1) tanlanadi;
  - o'qitishsiz: "hajm" (la+ld, AUC uchun) va "eng kichik birinchi" 1/(la+ld) (Yang va boshq., FSE 2016).

Effort-aware ko'rsatkichlar: Recall@20%Effort, Popt, PCI@20% (20% qator ichida ko'rib chiqilgan
commit'lar ulushi: kichik commit'larni oldinga qo'yadigan usullar ko'p commit ochishga majbur qiladi),
IFA (birinchi xatoli commit'gacha ko'rilgan toza commit'lar soni).

Loyiha darajasidagi solishtiruv: Wilcoxon (Holm tuzatishi bilan) va Cliff's delta.

    python baselines.py data_issue/*.csv --model-dir model_issue --labels realistic -o logs/baselines_issue
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, matthews_corrcoef, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

import jitdp
from experiments import cliffs_delta, magnitude
from train import F, add_labels_arg, best_threshold, models, temporal_split

EFFORT = ["recall@20%effort", "popt", "pci@20%", "ifa"]


def nanmean(v):
    v = np.asarray(v, float)
    return float("nan") if np.isnan(v).all() else float(np.nanmean(v))


def lapredict():
    return Pipeline([("log", FunctionTransformer(np.log1p)), ("sc", StandardScaler()),
                     ("m", LogisticRegression(max_iter=2000, class_weight="balanced"))])


def effort_extra(y, key, effort):
    """PCI@20%: 20% qator ichida ko'rib chiqilgan commit'lar ulushi; IFA: birinchi xatoli
    commit'gacha ko'rilgan toza commit'lar soni (tartib key bo'yicha kamayish)."""
    y, effort = np.asarray(y), np.maximum(np.asarray(effort, float), 1)
    order = np.argsort(-np.asarray(key, float), kind="stable")
    cum = np.cumsum(effort[order]) / effort.sum()
    pci = float((cum <= 0.2).mean())
    hits = np.flatnonzero(y[order] == 1)
    ifa = int(hits[0]) if len(hits) else len(y)
    return pci, ifa


def effort_all(y, key, effort):
    r20, popt = jitdp.effort_metrics(y, key, effort)
    pci, ifa = effort_extra(y, key, effort)
    return {"recall@20%effort": r20, "popt": popt, "pci@20%": pci, "ifa": ifa}


def evaluate_split(fit, val, train, test, seeds, best, feats=None, signed=False):
    """Bitta bo'linma uchun barcha usullar. Qaytaradi: {usul: {metrika: qiymat}} (seed o'rtachasi).
    feats: xususiyatlar (standart: Kamei F); signed: train.models(signed) (ishorali log)."""
    feats = feats or F
    y = test["buggy"].to_numpy()
    eff = (test["la"] + test["ld"]).to_numpy().astype(float)
    two = 0 < y.sum() < len(y)
    out = {}

    def add(name, rows):
        out[name] = {k: nanmean([r[k] for r in rows]) for k in rows[0]}

    def supervised(make, feats, n_seeds):
        res = {"xavf": [], "zichlik": [], "cbs+": []}
        for seed in range(n_seeds):
            m = make(seed)
            m.fit(fit[feats], fit["buggy"])
            thr = best_threshold(val["buggy"].to_numpy(), m.predict_proba(val[feats])[:, 1])
            m.fit(train[feats], train["buggy"])
            p = m.predict_proba(test[feats])[:, 1]
            cls = {"auc": roc_auc_score(y, p) if two else float("nan"),
                   "f1": f1_score(y, p >= thr, zero_division=0), "mcc": matthews_corrcoef(y, p >= thr)}
            dens = p / np.maximum(eff, 1)
            # CBS+: xatoli deb tasniflanganlar birinchi; guruh ichida zichlik bo'yicha
            cbs = (p >= thr).astype(float) * (dens.max() + 1) + dens
            for k, key in (("xavf", p), ("zichlik", dens), ("cbs+", cbs)):
                res[k].append({**cls, **effort_all(y, key, eff)})
        return res

    r = supervised(lambda s: models(s, signed)[best], feats, seeds)
    add(f"Model ({best}), xavf", r["xavf"])
    add(f"Model ({best}), zichlik", r["zichlik"])
    r = supervised(lambda s: models(s, signed)["Logistik regressiya"], feats, 1)
    add("LR (Kamei), xavf", r["xavf"])
    add("LR (Kamei), zichlik", r["zichlik"])
    add("CBS+ (LR)", r["cbs+"])
    r = supervised(lambda s: lapredict(), ["la"], 1)
    add("LApredict (la)", r["xavf"])
    add("LApredict (la), zichlik", r["zichlik"])
    size = eff
    add("Hajm (la+ld)", [{"auc": roc_auc_score(y, size) if two else float("nan"), "f1": float("nan"),
                          "mcc": float("nan"), **effort_all(y, size, eff)}])
    small = 1.0 / np.maximum(eff, 1)
    add("Eng kichik birinchi", [{"auc": roc_auc_score(y, small) if two else float("nan"), "f1": float("nan"),
                                 "mcc": float("nan"), **effort_all(y, small, eff)}])
    return out


def holm(ps):
    """Holm-Bonferroni: tuzatilgan p qiymatlar (kirish tartibida)."""
    ps = np.asarray(ps, float)
    ok = ~np.isnan(ps)
    adj = np.full_like(ps, np.nan)
    idx = np.flatnonzero(ok)[np.argsort(ps[ok])]
    m, run = len(idx), 0.0
    for rank, i in enumerate(idx):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj


def tested(mth):
    """Statistik test qilinadigan metrikalar: AUC tartib turiga bog'liq emas (zichlik/CBS+ variantlarida
    asl modelniki bilan bir xil), shuning uchun faqat asosiy variantda; o'qitishsiz usullar faqat o'z
    vazifasidagi metrikada. pci@20% va ifa tavsif uchun (test qilinmaydi)."""
    if mth == "Hajm (la+ld)":
        return ["auc"]
    if mth == "Eng kichik birinchi" or "zichlik" in mth or "CBS+" in mth:
        return ["recall@20%effort", "popt"]
    return ["auc", "recall@20%effort", "popt"]


def project_table(per_proj, ref, metrics):
    """per_proj: {loyiha: {usul: {metrika: qiymat}}}. ref usulni har bir boshqa usul bilan
    loyiha darajasida solishtiradi."""
    projs = sorted(per_proj)
    methods = list(per_proj[projs[0]])
    lines = ["| Usul | " + " | ".join(metrics) + " |", "|" + " --- |" * (len(metrics) + 1)]
    for mth in methods:
        vals = [np.nanmean([per_proj[p][mth][k] for p in projs]) for k in metrics]
        lines.append(f"| {mth} | " + " | ".join("–" if np.isnan(v) else f"{v:.3f}" for v in vals) + " |")
    tests = []
    for mth in methods:
        if mth == ref:
            continue
        for k in tested(mth):
            a = np.array([per_proj[p][ref][k] for p in projs], float)
            b = np.array([per_proj[p][mth][k] for p in projs], float)
            ok = ~np.isnan(a) & ~np.isnan(b)
            if ok.sum() < 2 or np.allclose(a[ok], b[ok]):
                continue
            d = cliffs_delta(a[ok], b[ok])
            tests.append([mth, k, a[ok].mean(), b[ok].mean(), float(wilcoxon(a[ok], b[ok]).pvalue), d,
                          int(ok.sum())])
    adj = holm([t[4] for t in tests])
    lines += ["", f"Loyiha darajasida: `{ref}` va boshqa usullar (Cliff's δ > 0: `{ref}` yaxshiroq). "
                  "Faqat AUC, Recall@20%Effort va Popt test qilinadi (`tested`). Holm tuzatishi barcha "
                  f"{len(tests)} ta solishtiruvga birga qo'llangan.", "",
              "| Solishtirilgan usul | Metrika | ref | usul | Wilcoxon p | Holm p | Cliff's δ | Kattalik | n |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for t, pa in zip(tests, adj):
        lines.append(f"| {t[0]} | {t[1]} | {t[2]:.3f} | {t[3]:.3f} | {t[4]:.3g} | {pa:.3g} | {t[5]:+.3f} | "
                     f"{magnitude(t[5])} | {t[6]} |")
    return "\n".join(lines), [dict(zip(["method", "metric", "ref", "other", "p", "delta", "n"], t), holm=float(pa))
                              for t, pa in zip(tests, adj)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--model-dir", default="model_issue")
    ap.add_argument("--train-frac", type=float, default=0.8)
    ap.add_argument("--immature-days", type=int, default=90)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("-o", "--out", required=True, help="chiqish prefiksi (.md va .json)")
    add_labels_arg(ap)
    args = ap.parse_args()
    df = pd.concat([pd.read_csv(p) for p in args.csv], ignore_index=True)
    best = json.load(open(os.path.join(args.model_dir, "metrics.json"), encoding="utf-8"))["best"]
    print(f"Model: {best} ({args.model_dir}/metrics.json, validatsiya bo'yicha tanlangan)", file=sys.stderr)

    res = {"best": best, "labels": args.labels, "pooled": None, "within": {}, "cross": {}}
    train, test = temporal_split(df, args.train_frac, args.immature_days, args.labels)
    fit, val = temporal_split(train, 0.8, 0)
    res["pooled"] = evaluate_split(fit, val, train, test, args.seeds, best)
    for proj, g in df.groupby("project"):
        tr, te = temporal_split(g, args.train_frac, args.immature_days, args.labels)
        fi, va = temporal_split(tr, 0.8, 0)
        if min(fi["buggy"].nunique(), va["buggy"].nunique(), te["buggy"].nunique()) < 2:
            print(f"! {proj}: bir sinfli qism, o'tkazib yuborildi", file=sys.stderr)
            continue
        print(f"[within] {proj}", file=sys.stderr)
        res["within"][proj] = evaluate_split(fi, va, tr, te, args.seeds, best)
    for proj in sorted(df["project"].unique()):
        src, tgt = df[df["project"] != proj], df[df["project"] == proj]
        tgt = tgt[tgt["time"] <= tgt["time"].max() - args.immature_days * 86400]
        src_tr, _ = temporal_split(src, 1.0, args.immature_days)
        fi, va = temporal_split(src_tr, 0.8, 0)
        print(f"[cross] -> {proj}", file=sys.stderr)
        res["cross"][proj] = evaluate_split(fi, va, src_tr, tgt, args.seeds, best)

    metrics = ["auc", "f1", "mcc"] + EFFORT
    ref = f"Model ({best}), zichlik"
    md = [f"Model: `{best}`; o'qitish belgilari: `{args.labels}`; seed: {args.seeds} (LR va LApredict "
          "deterministik, 1 marta).", "", "### Pooled (bitta vaqt bo'linmasi)", "",
          "| Usul | " + " | ".join(metrics) + " |", "|" + " --- |" * (len(metrics) + 1)]
    for mth, v in res["pooled"].items():
        md.append(f"| {mth} | " + " | ".join("–" if np.isnan(v[k]) else f"{v[k]:.3f}" for k in metrics) + " |")
    res["tests"] = {}
    for key, title in (("within", "Within-project"), ("cross", "Cross-project LOPO")):
        t, tests = project_table(res[key], ref, metrics)
        res["tests"][key] = tests
        md += ["", f"### {title} (loyihalar o'rtachasi, n={len(res[key])})", "", t]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False, default=float)
    with open(args.out + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
