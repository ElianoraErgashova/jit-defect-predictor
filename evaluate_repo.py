#!/usr/bin/env python3
"""O'qitishda ishlatilmagan (tashqi) repozitoriyda ilova modelini baholash.

Belgilar SZZ bilan olinadi (standart: tozalangan kalit so'z rejimi; Conventional loyihalar uchun
--fix-mode conv). Belgisi hali yetilmagan oxirgi --immature-days kun baholanmaydi. Model bu
belgilarni ko'rmagan: bu cross-project sinov.

    python evaluate_repo.py repos_eval/jprq --name jprq > logs/eval_jprq.md
"""
import argparse
import datetime as dt
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

import jitdp
from mine import mine_mode
from predict import proba


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("--name")
    ap.add_argument("--model", default="model_deploy_issue/model.joblib")
    ap.add_argument("--fix-mode", choices=["keyword", "conv"], default="keyword")
    ap.add_argument("--immature-days", type=int, default=90)
    args = ap.parse_args()
    name = args.name or os.path.basename(os.path.abspath(args.repo))
    bundle = joblib.load(args.model)

    rows, files_of, clean = mine_mode(args.repo, args.fix_mode, None, clean=True)
    buggy = jitdp.szz(args.repo, rows, files_of, clean=clean, v2=args.fix_mode == "conv")
    need = [f for f in bundle["features"] if f not in rows[0]]
    if need:
        from code_metrics import commit_metrics
        cm = commit_metrics(args.repo, [r["hash"] for r in rows])
        rows = [{**r, **cm[r["hash"]]} for r in rows]
    df = pd.DataFrame(rows)
    df["buggy"] = df["hash"].isin(buggy).astype(int)
    df = df[df["time"] <= df["time"].max() - args.immature_days * 86400].reset_index(drop=True)
    y = df["buggy"].to_numpy()
    p = proba(bundle, df[bundle["features"]])
    eff = (df["la"] + df["ld"]).to_numpy()
    thr = bundle["threshold"]
    rk = bundle.get("ranking", "xavf")
    key = jitdp.rank_key(p, df["la"], df["ld"], rk)
    r20, popt = jitdp.effort_metrics(y, key, eff)
    small = 1.0 / np.maximum(eff, 1)
    b20, bpopt = jitdp.effort_metrics(y, small, eff)
    auc = roc_auc_score(y, p) if 0 < y.sum() < len(y) else float("nan")
    pred = p >= thr

    # eng xavfli 10 ta (tartib bo'yicha) va ular haqiqatda xatolimi
    top = np.argsort(-key, kind="stable")[:10]
    d0 = dt.datetime.fromtimestamp(int(df["time"].min())).date()
    d1 = dt.datetime.fromtimestamp(int(df["time"].max())).date()
    print(f"## {name}: tashqi repozitoriyda baholash\n")
    print(f"- Model: `{args.model}` ({bundle['name']}, tartib: {rk}, chegara {thr:.3f})")
    print(f"- Belgilar: SZZ, `{args.fix_mode}` rejim (tozalangan); oxirgi {args.immature_days} kun chiqarilgan")
    print(f"- Baholangan davr: {d0} – {d1}; {len(df)} kod commit'i, tuzatish {int(df['fix'].sum())}, "
          f"xato kirituvchi {int(y.sum())} ({y.mean():.1%})\n")
    print("| Ko'rsatkich | Model | \"Eng kichik commit birinchi\" | Tasodifiy |")
    print("| --- | --- | --- | --- |")
    print(f"| AUC | {auc:.3f} | {roc_auc_score(y, small) if 0 < y.sum() < len(y) else float('nan'):.3f} | 0.500 |")
    print(f"| Recall@20%Effort | {r20:.3f} | {b20:.3f} | ~0.200 |")
    print(f"| Popt | {popt:.3f} | {bpopt:.3f} | – |")
    print(f"| Precision (xavf ≥ chegara) | {precision_score(y, pred, zero_division=0):.3f} | – | {y.mean():.3f} |")
    print(f"| Recall (xavf ≥ chegara) | {recall_score(y, pred, zero_division=0):.3f} | – | – |")
    print(f"| F1 | {f1_score(y, pred, zero_division=0):.3f} | – | – |")
    print(f"\nKalibrlash: o'rtacha bashorat {p.mean():.3f}, haqiqiy xatoli ulush {y.mean():.3f}.\n")
    print("Ko'rib chiqish navbatidagi birinchi 10 ta commit:\n")
    print("| # | commit | xavf | +/- qator | haqiqatda xato kiritganmi (SZZ) |")
    print("| --- | --- | --- | --- | --- |")
    for k, i in enumerate(top, 1):
        print(f"| {k} | {df['hash'][i][:10]} | {p[i]:.3f} | +{df['la'][i]}/-{df['ld'][i]} | "
              f"{'ha' if y[i] else "yo'q"} |")


if __name__ == "__main__":
    main()
