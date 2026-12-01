#!/usr/bin/env python3
"""O'qitilgan model bilan repozitoriyning oxirgi commit'lari va modullarini baholaydi.

    python predict.py /path/to/repo --model model_deploy_issue/model.joblib --last 100
"""
import argparse
import sys

import joblib
import numpy as np
import pandas as pd

import jitdp


def explain(bundle, X):
    """Har bir commit uchun xususiyatlarning hissasi (SHAP). shap bo'lmasa None."""
    try:
        import shap
    except ImportError:
        return None
    pipe = bundle["model"]
    try:
        Xt = pipe[:-1].transform(X)
        est = pipe[-1]
        if hasattr(est, "coef_"):  # logistik regressiya
            bg = bundle.get("background")
            bg = pipe[:-1].transform(bg) if bg is not None else Xt
            masker = shap.maskers.Independent(bg, max_samples=len(bg))
            vals = shap.LinearExplainer(est, masker).shap_values(Xt)
        else:
            vals = shap.TreeExplainer(est).shap_values(Xt)
        if isinstance(vals, list):
            vals = vals[1]
        vals = np.asarray(vals)
        if vals.ndim == 3:
            vals = vals[:, :, 1]
        return vals
    except Exception as e:
        print(f"! SHAP izohi hisoblanmadi: {type(e).__name__}: {e}", file=sys.stderr)
        return None


def _fmt(v):
    v = float(v)
    return f"{v:.0f}" if v == int(v) or abs(v) >= 100 else f"{v:.2f}"


_REASON_WORDS = {"uz": ("tuzatish commit'i", "tuzatish commit'i emas", "odatda"),
                 "en": ("fix commit", "not a fix commit", "typically")}


def reasons(bundle, X, vals, i, k=3, lang="uz"):
    """i-commit uchun xavfni OSHIRGAN eng katta k ta hissa, yo'nalishi bilan:
    '↑' - qiymat odatdagidan (o'qitish ma'lumoti medianasidan) yuqori, '↓' - past.
    Masalan: "qo'shilgan qatorlar ↑ 2437 (odatda 25)". lang: "uz" yoki "en" (ilova interfeysi)."""
    if vals is None or len(X) == 0:
        return ""
    names = jitdp.FEATURE_NAMES[lang]
    is_fix, not_fix, typ = _REASON_WORDS[lang]
    feats = bundle["features"]
    bg = bundle.get("background")
    med = (bg if bg is not None else X)[feats].median()
    out = []
    for j in np.argsort(-vals[i])[:k]:
        if vals[i][j] <= 0:  # xavfni kamaytirgan hissalar sabab emas
            break
        f, v = feats[j], X.iloc[i][feats[j]]
        if f == "fix":
            out.append(is_fix if v else not_fix)
            continue
        arrow = "↑" if v > med[f] else "↓" if v < med[f] else "≈"
        out.append(f"{names[f]} {arrow} {_fmt(v)} ({typ} {_fmt(med[f])})")
    return ", ".join(out) if out else "—"


def proba(bundle, X):
    """Xato kiritish ehtimoli; bundle'da kalibrator bo'lsa (deploy_train.py), kalibrlangan."""
    p = bundle["model"].predict_proba(X)[:, 1]
    cal = bundle.get("calibrator")
    return jitdp.platt(cal, p) if cal else p


def order(bundle, rows, probs):
    """Ko'rib chiqish tartibi (indekslar): bundle["ranking"] bo'yicha, standart - xavf."""
    key = jitdp.rank_key(probs, [r["la"] for r in rows], [r["ld"] for r in rows],
                         bundle.get("ranking", "xavf"))
    return [int(i) for i in np.argsort(-key, kind="stable")]


def score(repo, bundle, last=100):
    rows, files_of = jitdp.mine(repo)
    rows = rows[-last:]
    if not rows:  # kod o'zgartirgan commit yo'q
        return rows, files_of, pd.DataFrame(columns=bundle["features"]), np.array([])
    need = [f for f in bundle["features"] if f not in rows[0]]
    if need:  # statik kod metrikalari (lizard), faqat shu commit'lar uchun
        from code_metrics import commit_metrics
        cm = commit_metrics(repo, [r["hash"] for r in rows])
        rows = [{**r, **cm[r["hash"]]} for r in rows]
    X = pd.DataFrame(rows)[bundle["features"]]
    return rows, files_of, X, proba(bundle, X)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("--model", default="model_deploy_issue/model.joblib")
    ap.add_argument("--last", type=int, default=100, help="oxirgi nechta commit baholansin")
    ap.add_argument("--top", type=int, default=15)
    args = ap.parse_args()

    bundle = joblib.load(args.model)
    rows, files_of, X, probs = score(args.repo, bundle, args.last)
    shap_vals = explain(bundle, X)
    thr = bundle["threshold"]

    rk = bundle.get("ranking", "xavf")
    print(f"Model: {bundle['name']}, chegara {thr:.2f}, tartib: {rk}\n\n"
          f"Avval ko'rib chiqish kerak bo'lgan commit'lar ({'xavf / qator' if rk == 'zichlik' else 'xavf'} bo'yicha):")
    for i in order(bundle, rows, probs)[:args.top]:
        flag = "XAVFLI" if probs[i] >= thr else "      "
        why = reasons(bundle, X, shap_vals, i)
        why = f" | sabab: {why}" if why else ""
        print(f"  {probs[i]:.2f} {flag} {rows[i]['hash'][:10]} "
              f"(+{rows[i]['la']}/-{rows[i]['ld']}, {rows[i]['nf']} fayl){why}")

    print("\nEng xavfli fayllar (oxirgi commit'lar bo'yicha):")
    for path, risk, n in jitdp.module_risk(rows, files_of, probs, args.top):
        print(f"  {risk:5.2f}  {path}  ({n} ta o'zgarish, o'rtacha xavf {risk / n:.2f})")
    print("\nEng xavfli kataloglar:")
    for path, risk, n in jitdp.module_risk(rows, files_of, probs, 10, by_dir=True):
        print(f"  {risk:5.2f}  {path}  ({n} ta o'zgarish, o'rtacha xavf {risk / n:.2f})")


if __name__ == "__main__":
    main()
