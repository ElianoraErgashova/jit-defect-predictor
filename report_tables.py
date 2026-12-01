#!/usr/bin/env python3
"""REPORT.md uchun jadvallar: experiments.json dan loyiha bo'yicha within/cross natijalari.

    python report_tables.py --model-dir model [--compact]
"""
import argparse
import json
import os

METRICS = ["precision", "recall", "f1", "auc", "mcc", "recall@20%effort", "popt"]
SHORT = {"Logistik regressiya": "LR", "Random Forest": "RF", "HistGradientBoosting": "HGB",
         "LightGBM": "LightGBM"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="model")
    ap.add_argument("--compact", action="store_true", help="faqat AUC, F1, MCC, R@20%, Popt")
    args = ap.parse_args()
    ex = json.load(open(os.path.join(args.model_dir, "experiments.json"), encoding="utf-8"))
    cols = ["auc", "f1", "mcc", "recall@20%effort", "popt"] if args.compact else METRICS
    for key, title in (("within", "Within-project"), ("cross", "Cross-project (leave-one-project-out)")):
        print(f"#### {title}\n")
        print("| Loyiha (train/test, test xatoli) | Model | " + " | ".join(cols) + " |")
        print("|" + " --- |" * (len(cols) + 2))
        for proj, v in ex[key].items():
            head = f"{proj} ({v['n_train']}/{v['n_test']}, {v['buggy_test'] * 100:.1f}%)"
            for i, (model, s) in enumerate(v["summary"].items()):
                cells = " | ".join(f"{s[c]['mean']:.3f} ± {s[c]['std']:.3f}" for c in cols)
                print(f"| {head if i == 0 else ''} | {SHORT.get(model, model)} | {cells} |")
        print()


if __name__ == "__main__":
    main()
