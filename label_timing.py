#!/usr/bin/env python3
"""O'qitish belgilaridagi "kelajak ma'lumoti" hajmi: test davri boshlanishida (cutoff) o'qitish
qismidagi xatoli belgilarning qanchasi hali ma'lum bo'lmagan.

    python label_timing.py data_issue/*.csv > logs/label_timing_issue.md
"""
import argparse

import numpy as np
import pandas as pd

from train import temporal_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--train-frac", type=float, default=0.8)
    ap.add_argument("--immature-days", type=int, default=90)
    args = ap.parse_args()
    df = pd.concat([pd.read_csv(p) for p in args.csv], ignore_index=True)
    print("| Loyiha | o'qitish commit'lari | xatoli (butun tarix) | shundan cutoff'da ma'lum | "
          "ma'lum ulush | realistik: chiqarilgan yosh commit'lar | realistik xatoli ulush | "
          "tuzatishgacha median kun |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    tot = np.zeros(4)
    for proj, g in df.groupby("project"):
        tr_o, te = temporal_split(g, args.train_frac, args.immature_days)
        tr_r, _ = temporal_split(g, args.train_frac, args.immature_days, "realistic")
        cutoff = te["time"].iloc[0]
        b = tr_o[tr_o["buggy"] == 1]
        known = int((b["fix_time"] < cutoff).sum())
        lag = ((b["fix_time"] - b["time"]) / 86400).median()
        dropped = len(tr_o) - len(tr_r)
        tot += [len(tr_o), len(b), known, dropped]
        print(f"| {proj} | {len(tr_o)} | {len(b)} | {known} | {known / max(len(b), 1):.1%} | {dropped} | "
              f"{tr_r['buggy'].mean():.1%} | {lag:.0f} |")
    print(f"| **Jami** | {int(tot[0])} | {int(tot[1])} | {int(tot[2])} | {tot[2] / tot[1]:.1%} | {int(tot[3])} | – | – |")


if __name__ == "__main__":
    main()
