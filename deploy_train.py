#!/usr/bin/env python3
"""Ilova (app.py / predict.py) uchun model: kalibrlangan va kuch bo'yicha tartiblangan.

train.py maqoladagi asosiy tajriba uchun o'zgarishsiz qoladi. Bu skript amaliy foydalanish uchun
uchta narsani qo'shadi; har bir tanlov FAQAT validatsiyada qilinadi, test faqat hisobot uchun:

  1) xususiyatlar to'plami (A: 14 Kamei, B: + statik kod metrikalari) va model: validatsiya AUC;
  2) kalibrlash: Platt (sigmoid) validatsiyada; "xavf" haqiqiy ehtimollikka yaqinlashadi.
     Monoton bo'lgani uchun tartib (AUC, Popt) o'zgarmaydi;
  3) tartib: "xavf" yoki "zichlik" (xavf / o'zgargan qatorlar) - validatsiya Popt bo'yicha.

Protsedura: model `fit` qismida o'qitiladi, `val` da kalibrlanadi va chegara tanlanadi, `test`
da baholanadi (10 seed). Belgilar varianti oldindan tanlanadi (--data): tozalangan belgilar
qo'lda tekshiruvda aniqroq chiqqan (48.8% va 25.0%), bu test natijasiga bog'liq emas.

    python deploy_train.py --data data_clean --metrics data_code -o model_deploy --seeds 10
"""
import argparse
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import brier_score_loss, roc_auc_score

import jitdp
from compare_features import SETS, load
from train import add_labels_arg, best_threshold, evaluate, models, temporal_split

EPS = 1e-6


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def fit_platt(p, y):
    """Platt: P(y=1) = sigmoid(a * logit(p) + b). Ikki parametr, monoton (a > 0 bo'lsa)."""
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p)[:, None], y)
    return {"a": float(lr.coef_[0, 0]), "b": float(lr.intercept_[0])}


apply_platt = jitdp.platt  # ilova (predict.py) bilan bir xil funksiya


def ece(y, p, bins=10):
    """Expected calibration error, teng kenglikdagi 10 oraliq."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def rank_score(p, df, ranking):
    """Tartib uchun ball: 'xavf' - ehtimollik, 'zichlik' - ehtimollik / o'zgargan qatorlar."""
    return jitdp.rank_key(p, df["la"].to_numpy(), df["ld"].to_numpy(), ranking)


def calib_table(y, p, bins=10):
    y, p = np.asarray(y, float), np.asarray(p, float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return [{"oraliq": f"{b / bins:.1f}-{(b + 1) / bins:.1f}", "n": int((idx == b).sum()),
             "bashorat": float(p[idx == b].mean()), "haqiqiy": float(y[idx == b].mean())}
            for b in range(bins) if (idx == b).any()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_clean")
    ap.add_argument("--metrics", default="data_code")
    ap.add_argument("-o", "--out", default="model_deploy")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--train-frac", type=float, default=0.8)
    ap.add_argument("--immature-days", type=int, default=90)
    add_labels_arg(ap)
    args = ap.parse_args()

    df = load(args.data, args.metrics)
    train, test = temporal_split(df, args.train_frac, args.immature_days, args.labels)
    fit, val = temporal_split(train, 0.8, 0)
    yv, yt = val["buggy"].to_numpy(), test["buggy"].to_numpy()
    eff_v, eff_t = (val["la"] + val["ld"]).to_numpy(), (test["la"] + test["ld"]).to_numpy()
    print(f"fit {len(fit)}, val {len(val)}, test {len(test)}; xatoli ulush: "
          f"fit {fit['buggy'].mean():.3f}, val {yv.mean():.3f}, test {yt.mean():.3f}", file=sys.stderr)

    # --- 1-2-3: hamma narsa validatsiyada ---
    val_scores, test_runs, kept = {}, {}, {}
    for s, feats in SETS.items():
        for seed in range(args.seeds):
            for name, model in models(seed, signed=True).items():
                model.fit(fit[feats], fit["buggy"])
                pv = model.predict_proba(val[feats])[:, 1]
                cal = fit_platt(pv, yv)
                pvc = apply_platt(cal, pv)
                thr = best_threshold(yv, pvc)
                v = val_scores.setdefault((s, name), {"auc": [], "popt_xavf": [], "popt_zichlik": []})
                v["auc"].append(roc_auc_score(yv, pv))
                for rk in ("xavf", "zichlik"):
                    v[f"popt_{rk}"].append(jitdp.effort_metrics(yv, rank_score(pv, val, rk), eff_v)[1])
                pt = apply_platt(cal, model.predict_proba(test[feats])[:, 1])
                test_runs.setdefault((s, name), []).append((pt, thr))
                if seed == 0:
                    kept[(s, name)] = (model, cal, thr)
        print(f"  {s} tayyor", file=sys.stderr)

    mean = lambda v: float(np.mean(v))
    best = max(val_scores, key=lambda k: mean(val_scores[k]["auc"]))
    s_best, m_best = best
    ranking = max(("xavf", "zichlik"), key=lambda rk: mean(val_scores[best][f"popt_{rk}"]))
    feats = SETS[s_best]
    print(f"Tanlandi (validatsiya): {s_best} / {m_best}, tartib: {ranking}", file=sys.stderr)

    # --- test: faqat hisobot ---
    def test_summary(key, rk):
        out = []
        for pt, thr in test_runs[key]:
            m = evaluate(yt, pt, thr, eff_t)
            m["recall@20%effort"], m["popt"] = jitdp.effort_metrics(yt, rank_score(pt, test, rk), eff_t)
            m["brier"] = float(brier_score_loss(yt, pt))
            m["ece"] = ece(yt, pt)
            out.append(m)
        return {k: {"mean": float(np.nanmean([r[k] for r in out])),
                    "std": float(np.nanstd([r[k] for r in out]))} for k in out[0]}

    metrics = {}
    for (s, name) in test_runs:
        if s == s_best:
            metrics[name] = test_summary((s, name), ranking)
            metrics[name]["val_auc"] = {"mean": mean(val_scores[(s, name)]["auc"]),
                                        "std": float(np.std(val_scores[(s, name)]["auc"]))}
    other = test_summary(best, "zichlik" if ranking == "xavf" else "xavf")

    model, cal, thr = kept[best]
    raw_t = model.predict_proba(test[feats])[:, 1]
    cal_t = apply_platt(cal, raw_t)
    calibration = {
        "platt": cal,
        "test_brier_raw": float(brier_score_loss(yt, raw_t)), "test_brier_cal": float(brier_score_loss(yt, cal_t)),
        "test_ece_raw": ece(yt, raw_t), "test_ece_cal": ece(yt, cal_t),
        "test_mean_raw": float(raw_t.mean()), "test_mean_cal": float(cal_t.mean()),
        "test_buggy_share": float(yt.mean()), "val_buggy_share": float(yv.mean()),
        "table_raw": calib_table(yt, raw_t), "table_cal": calib_table(yt, cal_t),
    }

    # avvalgi ilova modeli (model/model.joblib, asl belgilar, Kamei LR) shu test belgilarida
    old = joblib.load("model/model.joblib")
    p_old = old["model"].predict_proba(test[old["features"]])[:, 1]
    old_m = evaluate(yt, p_old, old["threshold"], eff_t)
    old_m["brier"], old_m["ece"] = float(brier_score_loss(yt, p_old)), ece(yt, p_old)

    # o'qitilmaydigan bazaviy usul (Yang va boshq., FSE 2016): eng kichik commit birinchi
    size_score = 1.0 / np.maximum(eff_t, 1)
    r20_b, popt_b = jitdp.effort_metrics(yt, size_score, eff_t)
    baseline = {"auc": float(roc_auc_score(yt, size_score)), "recall@20%effort": r20_b, "popt": popt_b}

    imp = permutation_importance(model, test[feats], yt, scoring="roc_auc", n_repeats=10, random_state=0)
    importance = sorted(zip(feats, imp.importances_mean.tolist()), key=lambda x: -x[1])

    os.makedirs(args.out, exist_ok=True)
    background = fit[feats].sample(min(500, len(fit)), random_state=0).reset_index(drop=True)
    joblib.dump({"model": model, "features": feats, "threshold": thr, "name": m_best,
                 "background": background, "calibrator": cal, "ranking": ranking,
                 "feature_set": s_best, "labels": os.path.basename(os.path.normpath(args.data))},
                os.path.join(args.out, "model.joblib"))
    meta = {"best": m_best, "feature_set": s_best, "ranking": ranking, "threshold": thr,
            "labels": os.path.basename(os.path.normpath(args.data)),
            "label_timing": args.labels,
            "n_fit": len(fit), "n_val": len(val), "n_train": len(fit), "n_test": len(test),
            "buggy_share_train": float(fit["buggy"].mean()), "buggy_share_test": float(yt.mean()),
            "projects": sorted(df["project"].unique().tolist()), "seeds": args.seeds,
            "validation": {f"{s} / {n}": {k: mean(v) for k, v in d.items()} for (s, n), d in val_scores.items()},
            "metrics": metrics, "other_ranking": other, "calibration": calibration,
            "old_app_model_on_same_test": old_m,
            "baseline_smallest_first": baseline, "permutation_importance": importance}
    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    # markdown hisobot
    L = [f"Belgilar: `{meta['labels']}`; fit {len(fit)}, val {len(val)}, test {len(test)} commit; "
         f"xatoli ulush val {yv.mean():.3f}, test {yt.mean():.3f}.", "",
         "**Validatsiya (tanlov shu yerda):**", "",
         "| To'plam / model | val AUC | val Popt (xavf) | val Popt (zichlik) |", "| --- | --- | --- | --- |"]
    for (s, n), d in val_scores.items():
        mark = " **(tanlandi)**" if (s, n) == best else ""
        L.append(f"| {s} / {n}{mark} | {mean(d['auc']):.3f} | {mean(d['popt_xavf']):.3f} | {mean(d['popt_zichlik']):.3f} |")
    cols = ["precision", "recall", "f1", "auc", "mcc", "recall@20%effort", "popt", "brier", "ece"]
    L += ["", f"**Test ({s_best}, kalibrlangan, tartib: {ranking}; {args.seeds} seed):**", "",
          "| Model | " + " | ".join(cols) + " |", "|" + " --- |" * (len(cols) + 1)]
    for n, sm in metrics.items():
        L.append(f"| {n}{' (tanlandi)' if n == m_best else ''} | " + " | ".join(
            f"{sm[c]['mean']:.3f} ± {sm[c]['std']:.3f}" for c in cols) + " |")
    o = other
    L += ["", f"Tanlangan modelda boshqa tartib ({'zichlik' if ranking == 'xavf' else 'xavf'}): "
          f"Recall@20%Effort {o['recall@20%effort']['mean']:.3f}, Popt {o['popt']['mean']:.3f}.",
          "", f"Avvalgi ilova modeli (asl belgilar, Kamei LR) shu testda: AUC {old_m['auc']:.3f}, "
          f"F1 {old_m['f1']:.3f}, Recall@20%Effort {old_m['recall@20%effort']:.3f}, Popt {old_m['popt']:.3f}, "
          f"Brier {old_m['brier']:.3f}, ECE {old_m['ece']:.3f}.", "",
          f"Bazaviy usul \"eng kichik commit birinchi\" (o'qitishsiz): AUC {baseline['auc']:.3f}, "
          f"Recall@20%Effort {baseline['recall@20%effort']:.3f}, Popt {baseline['popt']:.3f}.", "",
          "**Kalibrlash (seed 0, test):**", "",
          f"- Platt: a = {cal['a']:.3f}, b = {cal['b']:.3f}",
          f"- O'rtacha bashorat: kalibrlashsiz {calibration['test_mean_raw']:.3f}, kalibrlangan "
          f"{calibration['test_mean_cal']:.3f}; haqiqiy xatoli ulush {yt.mean():.3f}",
          f"- Brier: {calibration['test_brier_raw']:.3f} → {calibration['test_brier_cal']:.3f}; "
          f"ECE: {calibration['test_ece_raw']:.3f} → {calibration['test_ece_cal']:.3f}", "",
          "| Oraliq | n | bashorat (kalibrlangan) | haqiqiy ulush |", "| --- | --- | --- | --- |"]
    for r in calibration["table_cal"]:
        L.append(f"| {r['oraliq']} | {r['n']} | {r['bashorat']:.3f} | {r['haqiqiy']:.3f} |")
    L += ["", f"Chegara (validatsiya F1, kalibrlangan shkalada): {thr:.3f}"]
    text = "\n".join(L)
    open(os.path.join(args.out, "results.md"), "w", encoding="utf-8").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
