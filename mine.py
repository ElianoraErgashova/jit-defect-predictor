#!/usr/bin/env python3
"""Repozitoriydan o'qitish datasetini yig'adi: xususiyatlar + SZZ belgilari.

    python mine.py /path/to/repo -o data/myrepo.csv
    python mine.py /path/to/repo -o data_clean/myrepo.csv --clean

2-bosqich (tuzatishni muallifning o'z belgisi bo'yicha aniqlash, SZZ tozalangan rejimda):
    python mine.py repos_ts/vuejs_core -o data_issue/vue-core.csv --fix-mode conv --conv-start 0.8
    python mine.py repos/commons-lang -o data_issue/commons-lang.csv --fix-mode refs --bug-refs logs/bugs/commons-lang.json

--conv-start R: Conventional Commits'ga o'tilgan sanadan oldingi commit'lar datasetga kirmaydi.
Boshlanish = shunday birinchi kalendar yil, undan boshlab HAR BIR yilda kod commit'larining
kamida R qismi Conventional formatda. (Xususiyatlar baribir butun tarix bo'yicha hisoblanadi.)
Birinchi versiyada "boshlanishdan keyingi umumiy ulush >= R" qoidasi ishlatilgan edi; u nuxt'ning
Conventional bo'lmagan 2016-2018 yillarini qoldirgani uchun (model o'qitilishidan oldin) yillik
qoidaga almashtirildi.
"""
import argparse
import csv
import json
import os
import sys

import jitdp


def conv_start(rows, ratio):
    """Birinchi indeks: shu commit yilidan boshlab har bir kalendar yilda conventional ulushi >= ratio."""
    import datetime as dt
    from collections import defaultdict
    year = [dt.datetime.fromtimestamp(r["time"], dt.timezone.utc).year for r in rows]
    cnt = defaultdict(lambda: [0, 0])
    for y, r in zip(year, rows):
        cnt[y][0] += r["conv"]
        cnt[y][1] += 1
    start_year = None
    for y in sorted(cnt, reverse=True):  # oxiridan: ulush past bo'lgan birinchi yilgacha
        if cnt[y][0] / cnt[y][1] < ratio:
            break
        start_year = y
    if start_year is None:
        return len(rows)
    return next(i for i, y in enumerate(year) if y >= start_year)


def mine_mode(repo, fix_mode="keyword", bug_refs=None, clean=False):
    """jitdp.mine + tuzatishni aniqlash rejimi. Qaytaradi: (qatorlar, fayllar, clean).
    2-bosqich rejimlarida (conv, refs) SZZ doim tozalangan rejimda ishlaydi."""
    fix_fn = None
    if fix_mode == "conv":
        fix_fn = jitdp.is_fix_conv
    elif fix_mode == "refs":
        refs = json.load(open(bug_refs, encoding="utf-8"))
        fix_fn = jitdp.ref_fix_fn(refs["pattern"], refs["ids"])
    clean = clean or fix_fn is not None
    rows, files_of = jitdp.mine(repo, clean=clean, fix_fn=fix_fn)
    if fix_mode == "refs":  # havolalar izohning tanasida ham bo'ladi: to'liq matn bo'yicha
        msgs = jitdp.full_messages(repo)
        for r in rows:
            r["fix"] = int(fix_fn(msgs.get(r["hash"], "")))
    return rows, files_of, clean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo", help="lokal git repozitoriy yo'li")
    ap.add_argument("-o", "--out", required=True, help="chiqish CSV fayli")
    ap.add_argument("--name", help="loyiha nomi (standart: katalog nomi)")
    ap.add_argument("--clean", action="store_true",
                    help="tozalangan belgilash qoidalari (jitdp.is_fix / szz clean=True)")
    ap.add_argument("--fix-mode", choices=["keyword", "conv", "refs"], default="keyword",
                    help="conv: Conventional 'fix:'; refs: --bug-refs dagi bug issue'larga havola")
    ap.add_argument("--bug-refs", help="JSON: {\"pattern\": regex, \"ids\": [...]} (fetch_bugs.py)")
    ap.add_argument("--conv-start", type=float, help="Conventional'ga o'tishdan oldingi davrni tashlash")
    ap.add_argument("--szz", choices=["v1", "v2"], default="v2",
                    help="conv/refs rejimlarida: v2 - qo'shimcha qoidalar (jitdp.szz v2); v1 - ularsiz")
    args = ap.parse_args()

    name = args.name or os.path.basename(os.path.abspath(args.repo))
    print(f"[1/2] {name}: commit'lar o'qilmoqda...", file=sys.stderr)
    rows, files_of, clean = mine_mode(args.repo, args.fix_mode, args.bug_refs, args.clean)
    print(f"      kod o'zgartirgan commit'lar: {len(rows)}", file=sys.stderr)

    print("[2/2] SZZ belgilash...", file=sys.stderr)
    first_fix = {}  # kirituvchi -> uni topgan eng erta tuzatish vaqti (realistik baholash uchun)
    buggy = jitdp.szz(
        args.repo, rows, files_of, clean=clean, v2=clean and args.fix_mode != "keyword" and args.szz == "v2",
        progress=lambda i, n: print(f"      tuzatish commit'i {i}/{n}", file=sys.stderr), first_fix=first_fix)

    start = conv_start(rows, args.conv_start) if args.conv_start else 0
    kept = rows[start:]
    conv_share = sum(r["conv"] for r in kept) / len(kept) if kept else 0.0

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    cols = ["project", "hash", "time"] + jitdp.FEATURES + ["buggy", "fix_time"]
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in kept:
            w.writerow({**r, "project": name, "buggy": int(r["hash"] in buggy),
                        "fix_time": first_fix.get(r["hash"], "")})

    n_fix = sum(r["fix"] for r in kept)
    n_bug = sum(r["hash"] in buggy for r in kept)
    meta = {"project": name, "fix_mode": args.fix_mode, "clean": clean,
            "szz": args.szz if args.fix_mode != "keyword" else "v1", "conv_start_ratio": args.conv_start,
            "start_time": kept[0]["time"] if kept else None, "dropped_before_start": start,
            "code_commits": len(kept), "conv_share": conv_share, "fixes": n_fix, "buggy": n_bug}
    with open(os.path.splitext(args.out)[0] + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    share = 100 * n_bug / len(kept) if kept else 0
    print(f"Tayyor: {args.out} | commit: {len(kept)} (boshidan tashlangan {start}), tuzatish: {n_fix}, "
          f"xato kirituvchi: {n_bug} ({share:.1f}%), conventional ulushi {conv_share:.2f}", file=sys.stderr)


if __name__ == "__main__":
    main()
