#!/usr/bin/env python3
"""oracle va realistic o'qitish belgilari natijalarini yonma-yon chiqaradi (experiments.json juftliklari).

    python compare_label_timing.py model_issue model_issue_rt model model_rt model_clean model_clean_rt
"""
import json
import os
import sys

import numpy as np

KEYS = ["auc", "f1", "mcc", "recall@20%effort", "popt"]


def means(ex, key, name):
    if key == "pooled":
        rs = ex["pooled_runs"][name]
    else:
        rs = [r for v in ex[key].values() for r in v["runs"][name]]
    return [float(np.nanmean([r[k] for r in rs])) for k in KEYS]


def main():
    dirs = sys.argv[1:]
    print("| Dataset | Sozlama | Model | belgilar | " + " | ".join(KEYS) + " |")
    print("|" + " --- |" * (4 + len(KEYS)))
    for o, r in zip(dirs[::2], dirs[1::2]):
        exs = {lab: json.load(open(os.path.join(d, "experiments.json"), encoding="utf-8"))
               for lab, d in (("oracle", o), ("realistic", r))}
        for key in ("pooled", "within", "cross"):
            for lab, ex in exs.items():
                for name in dict.fromkeys([ex["best"], "Logistik regressiya"]):
                    v = means(ex, key, name)
                    print(f"| {o} | {key} | {name} | {lab} | " + " | ".join(f"{x:.3f}" for x in v) + " |")
    print("\nIzoh: cross-project (LOPO) sozlamasida manba loyihalar butun tarixi bilan olinadi "
          "(realistik rejim bu yerga ta'sir qilmaydi); vaqtga mos cross-project baholash windows.py da.")


if __name__ == "__main__":
    main()
