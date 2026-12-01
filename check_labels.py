#!/usr/bin/env python3
"""SZZ belgilarini qo'lda tekshirish uchun namuna: har loyihadan tasodifiy N ta buggy=1 commit,
har biri uchun uni belgilagan tuzatish commit'lari va blame qilingan qatorlar.

    python check_labels.py repos/flask data/flask.csv -n 20 --seed 0 > logs/check_flask.txt
"""
import argparse
import subprocess

import pandas as pd

import jitdp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("csv")
    ap.add_argument("-n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-lines", type=int, default=6)
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--fix-mode", choices=["keyword", "conv", "refs"], default="keyword")
    ap.add_argument("--bug-refs")
    ap.add_argument("--szz", choices=["v1", "v2"], default="v2")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    sample = df[df["buggy"] == 1].sample(min(args.n, int(df["buggy"].sum())), random_state=args.seed)
    from mine import mine_mode
    rows, files_of, args.clean = mine_mode(args.repo, args.fix_mode, args.bug_refs, args.clean)
    v2 = args.clean and args.fix_mode != "keyword" and args.szz == "v2"
    by_hash = {r["hash"]: r for r in rows}

    def subject(h):
        return jitdp.git(args.repo, "log", "-1", "--format=%s", h).strip()

    for k, h in enumerate(sample["hash"], 1):
        b = by_hash[h]
        bfiles = set(files_of[h])
        cands = [r for r in rows if r["fix"] and r["time"] > b["time"] and bfiles & set(files_of[r["hash"]])]
        links = {}
        jitdp.szz(args.repo, rows, files_of, fixes=cands, links=links, clean=args.clean, v2=v2)
        if not any(bic == h for bic, _ in links):
            # fayl nomi o'zgargan bo'lsa (blame nomni kuzatadi): barcha keyingi tuzatishlar
            later = [r for r in rows if r["fix"] and r["time"] > b["time"]]
            jitdp.szz(args.repo, rows, files_of, fixes=later, links=links, clean=args.clean, v2=v2)
        print(f"=== [{k}] BIC {h[:10]}  +{b['la']}/-{b['ld']} {b['nf']} fayl | {subject(h)[:100]}")
        for (bic, fix), lines in links.items():
            if bic != h:
                continue
            stat = subprocess.run(["git", "-C", args.repo, "show", "--stat", "--format=", fix],
                                  capture_output=True, text=True, encoding="utf-8",
                                  errors="replace").stdout.strip().splitlines()
            print(f"  FIX {fix[:10]} | {subject(fix)[:110]} | {stat[-1].strip() if stat else ''}")
            for ln in lines[:args.max_lines]:
                print(f"      - {ln[:140]}")
            if len(lines) > args.max_lines:
                print(f"      ... (+{len(lines) - args.max_lines} qator)")


if __name__ == "__main__":
    main()
