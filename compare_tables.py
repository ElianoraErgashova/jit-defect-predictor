#!/usr/bin/env python3
"""REPORT.md uchun xususiyatlar solishtiruvi jadvallari (compare.json dan).

    python compare_tables.py --model-dir model_code
"""
import argparse
import json
import os

import numpy as np

SHORT = {"Logistik regressiya": "LR", "Random Forest": "RF", "HistGradientBoosting": "HGB", "LightGBM": "LightGBM"}
KEYS = ["auc", "f1", "mcc", "recall@20%effort", "popt"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="model_code")
    args = ap.parse_args()
    r = json.load(open(os.path.join(args.model_dir, "compare.json"), encoding="utf-8"))
    print(f"Pooled test (train {r['n']['train']}, test {r['n']['test']}), 10 seed o'rtachasi. "
          f"Validatsiya AUC bo'yicha tanlangan: A = {r['selected']['A_kamei']}, B = {r['selected']['B_kamei_code']}.\n")
    print("| Model | " + " | ".join(f"{k} A → B" for k in KEYS) + " |")
    print("|" + " --- |" * (len(KEYS) + 1))
    for m in r["pooled"]["A_kamei"]:
        cells = []
        for k in KEYS:
            a = [x[k] for x in r["pooled"]["A_kamei"][m]]; b = [x[k] for x in r["pooled"]["B_kamei_code"][m]]
            cells.append(f"{np.mean(a):.3f} → {np.mean(b):.3f}")
        print(f"| {SHORT[m]} | " + " | ".join(cells) + " |")
    s = r["stats"]
    for lvl, name in (("within_project_level", "Within-project"), ("cross_project_level", "Cross-project LOPO")):
        any_m = next(iter(s[lvl].values()))
        title = f"{name}, loyiha darajasi (n={next(iter(any_m.values()))['n']})"
        print(f"\n{title}: A → B, Wilcoxon p, Cliff's δ (ijobiy = kod metrikalari yaxshi)\n")
        print("| Model | " + " | ".join(KEYS) + " |")
        print("|" + " --- |" * (len(KEYS) + 1))
        for m in s[lvl]:
            print(f"| {SHORT[m]} | " + " | ".join(
                f"{s[lvl][m][k]['A']:.3f} → {s[lvl][m][k]['B']:.3f} (p={s[lvl][m][k]['p']:.3g}, δ={s[lvl][m][k]['delta']:+.2f})"
                for k in KEYS) + " |")
    print(f"\nPermutation importance (B to'plami, {r['selected']['B_kamei_code']}, pooled test, ΔAUC), eng muhim 10 ta:\n")
    print("| # | Xususiyat | ΔAUC |\n| --- | --- | --- |")
    for i, (n, v) in enumerate(r["perm_importance_B"][:10]):
        print(f"| {i + 1} | {n} | {v:+.4f} |")


if __name__ == "__main__":
    main()
