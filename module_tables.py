#!/usr/bin/env python3
"""REPORT.md uchun modul darajasidagi ixcham jadval (module_eval.json dan).

    python module_tables.py --model-dir model --level file
"""
import argparse
import json
import os

import numpy as np

SHORT = {"Logistik regressiya": "LR", "Random Forest": "RF", "HistGradientBoosting": "HGB",
         "LightGBM": "LightGBM", "–": "–"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="model")
    ap.add_argument("--level", default="file", choices=["file", "dir"])
    args = ap.parse_args()
    s = json.load(open(os.path.join(args.model_dir, "module_eval.json"), encoding="utf-8"))["summary"][args.level]
    print("| Baho | Model | G1 AUC | G1 Spearman | G1 R@20%LOC | G1 Popt | G2 AUC | G2 Spearman | G2 R@20%LOC | G2 Popt |")
    print("|" + " --- |" * 10)
    for sc in s["g1"]:
        for name in s["g1"][sc]:
            cells = []
            for g in ("g1", "g2"):
                v = s[g][sc][name]
                cells += [f"{np.nanmean(v[k]):.3f}" for k in ("auc", "spearman", "recall@20%loc", "popt")]
            print(f"| {sc} | {SHORT[name]} | " + " | ".join(cells) + " |")
    pp = json.load(open(os.path.join(args.model_dir, "module_eval.json"), encoding="utf-8"))["per_project"][args.level]
    print("\n| Loyiha | Modullar | G1+ | G2+ |\n| --- | --- | --- | --- |")
    for p, r in pp.items():
        print(f"| {p} | {r['n_modules']} | {r['g1_pos']} | {r['g2_pos']} |")


if __name__ == "__main__":
    main()
