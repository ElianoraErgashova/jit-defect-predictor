#!/usr/bin/env python3
"""Qo'shimcha tajribalar (train.py dan keyin ishga tushiriladi):

  a) within-project: har bir loyiha alohida, vaqt bo'yicha bo'linadi;
  b) cross-project (leave-one-project-out): qolgan loyihalarda o'qitib,
     chetda qolgan loyihaning yetilgan tarixida sinaladi;
  c) eng yaxshi model va logistik regressiya: Wilcoxon signed-rank va Cliff's delta;
  d) SHAP summary va waterfall rasmlari (figures/).

    python experiments.py data/*.csv --model-dir model --seeds 10 --fig figures

Eng yaxshi model train.py tanlagan model (validatsiya AUC bo'yicha), test natijasiga
qarab hech narsa tanlanmaydi.
"""
import argparse
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

import jitdp
from train import F, add_labels_arg, best_threshold, evaluate, models, temporal_split

METRICS = ["precision", "recall", "f1", "auc", "mcc", "recall@20%effort", "popt"]
LR = "Logistik regressiya"


def run(fit, val, train, test, seeds, feats=None, signed=False, keep=None):
    """train.py dagi protsedura: chegara fit/val da, so'ng butun train da qayta o'qitish.
    feats: xususiyatlar ro'yxati (standart: Kamei F). keep: dict berilsa, seed=0 modellari saqlanadi."""
    feats = feats or F
    eff = (test["la"] + test["ld"]).to_numpy()
    runs = {}
    for seed in range(seeds):
        for name, model in models(seed, signed).items():
            model.fit(fit[feats], fit["buggy"])
            vp = model.predict_proba(val[feats])[:, 1]
            thr = best_threshold(val["buggy"].to_numpy(), vp)
            model.fit(train[feats], train["buggy"])
            m = evaluate(test["buggy"].to_numpy(), model.predict_proba(test[feats])[:, 1], thr, eff)
            m["val_auc"] = float(roc_auc_score(val["buggy"], vp))
            runs.setdefault(name, []).append(m)
            if keep is not None and seed == 0:
                keep[name] = model
    return runs


def summarize(runs):
    return {n: {k: {"mean": float(np.nanmean([r[k] for r in rs])),
                    "std": float(np.nanstd([r[k] for r in rs]))} for k in METRICS}
            for n, rs in runs.items()}


def table(summary, first_col="Model"):
    lines = [f"| {first_col} | " + " | ".join(METRICS) + " |", "|" + " --- |" * (len(METRICS) + 1)]
    for n, s in summary.items():
        lines.append(f"| {n} | " + " | ".join(
            f"{s[c]['mean']:.3f} ± {s[c]['std']:.3f}" for c in METRICS) + " |")
    return "\n".join(lines)


def cliffs_delta(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    gt = sum((x > b).sum() for x in a)
    lt = sum((x < b).sum() for x in a)
    return (gt - lt) / (len(a) * len(b))


def magnitude(d):
    d = abs(d)
    return "negligible" if d < 0.147 else "small" if d < 0.33 else "medium" if d < 0.474 else "large"


def compare(runs, best):
    out = {}
    for k in METRICS:
        a = np.array([r[k] for r in runs[best]], float)
        b = np.array([r[k] for r in runs[LR]], float)
        diff = a - b
        if np.allclose(diff, 0):
            p = float("nan")
        else:
            try:
                p = float(wilcoxon(a, b, zero_method="wilcox").pvalue)
            except ValueError:
                p = float("nan")
        d = float(cliffs_delta(a, b))
        out[k] = {"best_mean": float(a.mean()), "lr_mean": float(b.mean()),
                  "wilcoxon_p": p, "cliffs_delta": d, "magnitude": magnitude(d), "n": len(a)}
    return out


def comparator(meta):
    """LR bilan solishtiriladigan model: train.py tanlagan eng yaxshi model; agar uning o'zi LR
    bo'lsa, LR dan boshqa modellar ichida validatsiya AUC bo'yicha eng yaxshisi (test emas)."""
    if meta["best"] != LR:
        return meta["best"]
    others = {n: m["val_auc"]["mean"] for n, m in meta["metrics"].items() if n != LR}
    return max(others, key=others.get)


def figures(bundle, test, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    os.makedirs(outdir, exist_ok=True)
    pipe = bundle["model"]
    Xt = pipe[:-1].transform(test[F])
    Xt = pd.DataFrame(np.asarray(Xt), columns=F)
    est = pipe[-1]
    if hasattr(est, "coef_"):
        bg = pd.DataFrame(np.asarray(pipe[:-1].transform(bundle["background"])), columns=F)
        explainer = shap.LinearExplainer(est, shap.maskers.Independent(bg, max_samples=len(bg)))
    else:
        explainer = shap.TreeExplainer(est)
    exp = explainer(Xt)
    if exp.values.ndim == 3:  # sinflar bo'yicha: 1-sinf (xatoli)
        exp = exp[:, :, 1]
    # Rasmda asl (log qilinmagan) qiymatlar ko'rsatiladi
    exp.data = test[F].to_numpy(dtype=float)

    shap.summary_plot(exp.values, features=test[F], feature_names=F, show=False)
    plt.title(f"SHAP summary: {bundle['name']} (test qismi, n={len(test)})")
    plt.tight_layout()
    p1 = os.path.join(outdir, "shap_summary.png")
    plt.savefig(p1, dpi=150)
    plt.close("all")

    probs = pipe.predict_proba(test[F])[:, 1]
    y = test["buggy"].to_numpy()
    idx = int(np.flatnonzero(y == 1)[np.argmax(probs[y == 1])])  # eng yuqori baholangan xatoli commit
    shap.plots.waterfall(exp[idx], max_display=14, show=False)
    plt.title(f"{test.iloc[idx]['project']} {str(test.iloc[idx]['hash'])[:10]} "
              f"(p={probs[idx]:.2f}, buggy=1)")
    plt.tight_layout()
    p2 = os.path.join(outdir, "shap_waterfall.png")
    plt.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close("all")

    mean_abs = sorted(zip(F, np.abs(exp.values).mean(0).tolist()), key=lambda x: -x[1])
    return {"summary": p1, "waterfall": p2,
            "waterfall_commit": {"project": str(test.iloc[idx]["project"]),
                                 "hash": str(test.iloc[idx]["hash"]), "prob": float(probs[idx])},
            "mean_abs_shap": mean_abs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--model-dir", default="model")
    ap.add_argument("--fig", default="figures")
    ap.add_argument("--train-frac", type=float, default=0.8)
    ap.add_argument("--immature-days", type=int, default=90)
    ap.add_argument("--seeds", type=int, default=10)
    add_labels_arg(ap)
    args = ap.parse_args()

    df = pd.concat([pd.read_csv(p) for p in args.csv], ignore_index=True)
    meta = json.load(open(os.path.join(args.model_dir, "metrics.json"), encoding="utf-8"))
    best = comparator(meta)
    print(f"Eng yaxshi model (train.py): {meta['best']}; LR bilan solishtiriladi: {best}", file=sys.stderr)
    res = {"best": meta["best"], "compared": best, "labels": args.labels}

    # c) pooled: train.py bilan bir xil bo'lish
    train, test = temporal_split(df, args.train_frac, args.immature_days, args.labels)
    fit, val = temporal_split(train, 0.8, 0)
    pooled = run(fit, val, train, test, args.seeds)
    res["pooled_runs"] = pooled
    res["stats_pooled"] = compare(pooled, best)

    # a) within-project
    res["within"] = {}
    for proj, g in df.groupby("project"):
        tr, te = temporal_split(g, args.train_frac, args.immature_days, args.labels)
        fi, va = temporal_split(tr, 0.8, 0)
        if min(fi["buggy"].nunique(), va["buggy"].nunique(), te["buggy"].nunique()) < 2:
            print(f"! {proj}: bir sinfli qism, o'tkazib yuborildi", file=sys.stderr)
            continue
        print(f"[within] {proj}: train {len(tr)}, test {len(te)}", file=sys.stderr)
        r = run(fi, va, tr, te, args.seeds)
        res["within"][proj] = {"n_train": len(tr), "n_test": len(te),
                               "buggy_test": float(te["buggy"].mean()),
                               "summary": summarize(r), "runs": r}

    # b) cross-project: leave-one-project-out
    res["cross"] = {}
    for proj in sorted(df["project"].unique()):
        src, tgt = df[df["project"] != proj], df[df["project"] == proj]
        tgt = tgt[tgt["time"] <= tgt["time"].max() - args.immature_days * 86400]
        src_tr, _ = temporal_split(src, 1.0, args.immature_days)
        fi, va = temporal_split(src_tr, 0.8, 0)
        print(f"[cross] -> {proj}: train {len(src_tr)}, test {len(tgt)}", file=sys.stderr)
        r = run(fi, va, src_tr, tgt, args.seeds)
        res["cross"][proj] = {"n_train": len(src_tr), "n_test": len(tgt),
                              "buggy_test": float(tgt["buggy"].mean()),
                              "summary": summarize(r), "runs": r}

    # c2) loyiha x seed juftliklari bo'yicha test (within va cross)
    for key in ("within", "cross"):
        if not res[key]:
            continue
        merged = {best: [], LR: []}
        for v in res[key].values():
            merged[best] += v["runs"][best]
            merged[LR] += v["runs"][LR]
        res[f"stats_{key}"] = compare(merged, best)

    # d) rasmlar
    bundle = joblib.load(os.path.join(args.model_dir, "model.joblib"))
    try:
        res["figures"] = figures(bundle, test, args.fig)
    except Exception as e:  # rasm chiqmasa ham qolgan natijalar saqlansin
        print(f"! rasm chizilmadi: {type(e).__name__}: {e}", file=sys.stderr)
        res["figures"] = {"error": f"{type(e).__name__}: {e}"}

    with open(os.path.join(args.model_dir, "experiments.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False, default=float)

    md = ["## Pooled (train.py bilan bir xil bo'lish)", table(summarize(pooled))]
    for key, title in (("within", "Within-project"), ("cross", "Cross-project (LOPO)")):
        for proj, v in res[key].items():
            md += [f"\n## {title}: {proj} (train {v['n_train']}, test {v['n_test']}, "
                   f"test xatoli {v['buggy_test'] * 100:.1f}%)", table(v["summary"])]
    for key in ("stats_pooled", "stats_within", "stats_cross"):
        st = res.get(key)
        if not st:
            continue
        md += [f"\n## {key}: {best} vs {LR}",
               "| metrika | best | LR | Wilcoxon p | Cliff's δ | kattalik | n |",
               "| --- | --- | --- | --- | --- | --- | --- |"]
        for k, s in st.items():
            md.append(f"| {k} | {s['best_mean']:.3f} | {s['lr_mean']:.3f} | {s['wilcoxon_p']:.4g} | "
                      f"{s['cliffs_delta']:+.3f} | {s['magnitude']} | {s['n']} |")
    with open(os.path.join(args.model_dir, "experiments.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
