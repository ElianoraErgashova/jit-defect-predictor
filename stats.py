#!/usr/bin/env python3
"""experiments.json dagi seed natijalaridan statistik testlar (Wilcoxon signed-rank, Cliff's delta).

LR bilan solishtiriladigan model experiments.comparator() qoidasi bilan tanlanadi
(train.py tanlagan model; u LR bo'lsa, qolganlar ichida validatsiya AUC bo'yicha eng yaxshisi).

    python stats.py --model-dir model
"""
import argparse
import json
import os

import numpy as np

from experiments import LR, METRICS, compare, comparator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="model")
    args = ap.parse_args()
    meta = json.load(open(os.path.join(args.model_dir, "metrics.json"), encoding="utf-8"))
    ex = json.load(open(os.path.join(args.model_dir, "experiments.json"), encoding="utf-8"))
    other = comparator(meta)
    out = {"best_by_val_auc": meta["best"], "compared_with_lr": other,
           "val_auc": {n: m["val_auc"]["mean"] for n, m in meta["metrics"].items()}}

    out["pooled"] = compare(ex["pooled_runs"], other)
    for key in ("within", "cross"):
        merged = {other: [], LR: []}
        for v in ex[key].values():
            merged[other] += v["runs"][other]
            merged[LR] += v["runs"][LR]
        out[key] = compare(merged, other)
        # har bir loyiha alohida (10 seed)
        out[f"{key}_per_project"] = {p: compare(v["runs"], other) for p, v in ex[key].items()}
        # loyiha darajasi: har loyiha uchun 10 seed o'rtachasi -> n = loyihalar soni
        # (seed juftlari mustaqil emas, shuning uchun bu test konservativroq)
        proj = {other: [], LR: []}
        for v in ex[key].values():
            for name in (other, LR):
                proj[name].append({k: float(np.nanmean([r[k] for r in v["runs"][name]])) for k in METRICS})
        out[f"{key}_project_level"] = compare(proj, other)

    with open(os.path.join(args.model_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    lines = [f"Validatsiya AUC: " + ", ".join(f"{n} {v:.3f}" for n, v in out["val_auc"].items()),
             f"train.py tanlagan: {meta['best']}; LR bilan solishtirilgan: {other}", ""]
    nw, nc = len(ex["within"]), len(ex["cross"])
    titles = {"pooled": "Pooled test qismi (10 seed)",
              "within": f"Within-project ({nw} loyiha x 10 seed juftlari)",
              "cross": f"Cross-project LOPO ({nc} loyiha x 10 seed juftlari)",
              "within_project_level": f"Within-project, loyiha darajasi (n={nw}, seed o'rtachasi)",
              "cross_project_level": f"Cross-project LOPO, loyiha darajasi (n={nc}, seed o'rtachasi)"}
    for key, title in titles.items():
        lines += [f"### {title}: {other} vs {LR}",
                  f"| Metrika | {other} | {LR} | Wilcoxon p | Cliff's δ | Kattalik | n |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for k in METRICS:
            s = out[key][k]
            lines.append(f"| {k} | {s['best_mean']:.3f} | {s['lr_mean']:.3f} | {s['wilcoxon_p']:.3g} | "
                         f"{s['cliffs_delta']:+.3f} | {s['magnitude']} | {s['n']} |")
        lines.append("")
    with open(os.path.join(args.model_dir, "stats.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
