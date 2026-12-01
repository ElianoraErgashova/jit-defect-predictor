#!/usr/bin/env python3
"""Loyiha egasi uchun norasmiy tekshiruv (case study): model eng xavfli va eng xavfsiz deb bilgan
commit'lardan keyin haqiqatan tuzatish kerak bo'lganmi?

1) Varaq tayyorlash (faqat lokal; repozitoriyga hech narsa yozilmaydi):
    python case_study.py tayyorla C:/path/to/repo --model model/model.joblib --last 100 --top 10

   -> logs/case_study_<repo>_LOCAL_ONLY.csv  (Excel'da oching)
   Har bir commit uchun: xavf, hajm va keyingi N kunda shu fayllarga tekkan commit'lar.
   "keyin_tuzatildi" ustuniga o'zingiz "ha" / "yo'q" / "bilmayman" yozasiz.

2) Natija:
    python case_study.py baholash logs/case_study_<repo>_LOCAL_ONLY.csv
"""
import argparse
import datetime as dt
import os
import sys

import joblib
import numpy as np
import pandas as pd

import jitdp
from predict import score


def prepare(args):
    bundle = joblib.load(args.model)
    rows_all, files_of = jitdp.mine(args.repo)
    if not rows_all:
        sys.exit("Kod o'zgartirgan commit topilmadi")
    # predict.score bilan bir xil: oxirgi --last commit baholanadi
    rows, _, _, probs = score(args.repo, bundle, args.last)
    head_t = rows_all[-1]["time"]
    window = args.days * 86400

    order = np.argsort(-probs)
    top = min(args.top, len(rows) // 2)
    picked = [("yuqori", i) for i in order[:top]] + [("past", i) for i in order[-top:][::-1]]

    out = []
    for group, i in picked:
        r = rows[i]
        files = set(files_of[r["hash"]])
        later = [x for x in rows_all
                 if r["time"] < x["time"] <= r["time"] + window and files & set(files_of[x["hash"]])]
        subj = jitdp.git(args.repo, "log", "-1", "--format=%s", r["hash"]).strip()
        out.append({
            "guruh": group,
            "commit": r["hash"][:10],
            "sana": dt.datetime.fromtimestamp(r["time"]).strftime("%Y-%m-%d %H:%M"),
            "izoh_commit": subj[:80],
            "xavf": round(float(probs[i]), 3),
            "+qator": r["la"], "-qator": r["ld"], "fayllar": r["nf"],
            "kuzatish_kun": round((head_t - r["time"]) / 86400, 1),
            f"keyingi_{args.days}_kunda_tekkan_commitlar": len(later),
            "keyin_tekkanlar (birinchi 5)": " ".join(x["hash"][:10] for x in later[:5]),
            "tekshirish": f"git -C \"{args.repo}\" show {r['hash'][:10]}",
            "keyin_tuzatildi": "",
            "izoh": "",
        })
    df = pd.DataFrame(out)
    name = os.path.basename(os.path.normpath(args.repo))
    path = args.out or os.path.join("logs", f"case_study_{name}_LOCAL_ONLY.csv")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")  # Excel uchun BOM

    print(f"Model: {bundle['name']} | baholangan: {len(rows)} commit | har guruhda: {top}")
    print(f"Varaq: {path}\n")
    for g in ("yuqori", "past"):
        d = df[df.guruh == g]
        k = f"keyingi_{args.days}_kunda_tekkan_commitlar"
        print(f"{g:6s}: xavf {d.xavf.min():.3f}–{d.xavf.max():.3f} | +qator mediana {d['+qator'].median():.0f} | "
              f"fayllar mediana {d.fayllar.median():.0f} | {k} mediana {d[k].median():.0f}")
    print("\nDiqqat: 'kuzatish_kun' kichik bo'lsa (yangi commit), keyingi tuzatishlar hali bo'lmagan bo'lishi mumkin.")


def evaluate(args):
    from scipy.stats import fisher_exact
    df = pd.read_csv(args.csv, encoding="utf-8-sig")
    v = df["keyin_tuzatildi"].fillna("").astype(str).str.strip().str.lower()
    v = v.replace({"xa": "ha", "yes": "ha", "1": "ha", "yoq": "yo'q", "no": "yo'q", "0": "yo'q"})
    df["v"] = v
    known = df[df.v.isin(["ha", "yo'q"])]
    print(f"Jami {len(df)} ta, javob berilgan {len(known)} ta (qolgani bo'sh yoki 'bilmayman')\n")
    tab = {}
    for g in ("yuqori", "past"):
        d = known[known.guruh == g]
        ha = int((d.v == "ha").sum())
        tab[g] = (ha, len(d) - ha)
        share = f"{100 * ha / len(d):.0f}%" if len(d) else "–"
        print(f"{g:6s}: keyin tuzatilgan {ha} / {len(d)} ({share})")
    if all(sum(t) for t in tab.values()):
        odds, p = fisher_exact([tab["yuqori"], tab["past"]], alternative="greater")
        print(f"\nFisher exact (bir tomonlama, 'yuqori' guruhda ko'proq): p = {p:.3f}")
        print("n kichik: p < 0.05 bo'lmasa ham, ikki ulushning farqiga qarang. Bu norasmiy tekshiruv.")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("tayyorla")
    a.add_argument("repo")
    a.add_argument("--model", default="model/model.joblib")
    a.add_argument("--last", type=int, default=100)
    a.add_argument("--top", type=int, default=10)
    a.add_argument("--days", type=int, default=30, help="keyingi necha kun ichidagi commit'lar ko'rilsin")
    a.add_argument("-o", "--out")
    b = sub.add_parser("baholash")
    b.add_argument("csv")
    args = ap.parse_args()
    prepare(args) if args.cmd == "tayyorla" else evaluate(args)


if __name__ == "__main__":
    main()
