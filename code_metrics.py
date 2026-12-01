#!/usr/bin/env python3
"""Statik kod metrikalari (lizard): har bir commit'da o'zgargan kod fayllarining commit'dan
keyingi holati va commit'dan oldingi holatga nisbatan o'zgarishi.

    python code_metrics.py repos/flask data/flask.csv -o data_code/flask_metrics.csv

Faqat o'qiydi: `git log --raw` va `git cat-file --batch`. Bir xil blob bir marta tahlil qilinadi.
Chiqish: hash + CODE_FEATURES ustunlari (keyin data/*.csv bilan hash bo'yicha birlashtiriladi).
"""
import argparse
import os
import subprocess
import sys
from collections import defaultdict
from multiprocessing import Pool

import jitdp

CODE_FEATURES = ["ccn_sum", "ccn_max", "ccn_avg", "nloc", "nfunc", "params_avg", "dccn", "dnfunc"]
FEATURE_UZ = {k: jitdp.FEATURE_UZ[k] for k in CODE_FEATURES}
ZERO = "0" * 40
EMPTY = (0, 0, 0, 0, 0)  # ccn_sum, ccn_max, nfunc, nloc, params_sum


def raw_changes(repo):
    """{commit: [(old_blob, new_blob, path)]} faqat kod fayllari uchun."""
    out = subprocess.run(
        ["git", "-C", repo, "-c", "core.quotepath=off", "log", "--no-merges", "--no-renames",
         "--raw", "--no-abbrev", "--format=@@%H"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=True).stdout
    changes, cur = defaultdict(list), None
    for ln in out.splitlines():
        if ln.startswith("@@"):
            cur = ln[2:]
        elif ln.startswith(":") and cur:
            meta, _, path = ln.partition("\t")
            parts = meta.split()
            if len(parts) >= 4 and jitdp.is_code(path):
                changes[cur].append((parts[2], parts[3], path))
    return changes


def analyze(item):
    sha, path, data = item
    import lizard
    try:
        info = lizard.analyze_file.analyze_source_code(path, data)
    except Exception:
        return sha, EMPTY
    funcs = info.function_list
    if not funcs:
        return sha, (0, 0, 0, info.nloc, 0)
    ccn = [f.cyclomatic_complexity for f in funcs]
    return sha, (sum(ccn), max(ccn), len(funcs), info.nloc, sum(len(f.parameters) for f in funcs))


def read_blobs(repo, items):
    """items: [(sha, path)] -> [(sha, path, text)] git cat-file --batch orqali."""
    import threading
    p = subprocess.Popen(["git", "-C", repo, "cat-file", "--batch"], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE)

    def feed():  # alohida oqimda: aks holda ikkala pipe to'lib, deadlock bo'ladi
        p.stdin.write("".join(f"{s}\n" for s, _ in items).encode())
        p.stdin.close()
    t = threading.Thread(target=feed, daemon=True)
    t.start()
    out = []
    for sha, path in items:
        header = p.stdout.readline().decode().split()
        if len(header) < 3 or header[1] == "missing":
            out.append((sha, path, ""))
            continue
        size = int(header[2])
        data = p.stdout.read(size)
        p.stdout.read(1)  # yakuniy \n
        out.append((sha, path, data.decode("utf-8", errors="replace") if size < 2_000_000 else ""))
    t.join()
    p.wait()
    return out


def commit_metrics(repo, hashes, jobs=1, chunk=1500, log=False):
    """{hash: {CODE_FEATURES}} berilgan commit'lar uchun. jobs=1 da Pool ishlatilmaydi
    (ilova ichida, bir necha yuz commit uchun yetarli)."""
    changes = raw_changes(repo)
    blobs = {}
    for h in hashes:
        for old, new, path in changes.get(h, []):
            for s in (old, new):
                if s != ZERO:
                    blobs.setdefault(s, path)
    items = list(blobs.items())
    if log:
        print(f"{len(hashes)} commit, {len(items)} noyob blob", file=sys.stderr)
    metrics = {}
    pool = Pool(jobs) if jobs > 1 else None
    try:
        for i in range(0, len(items), chunk):
            part = read_blobs(repo, items[i:i + chunk])
            metrics.update(pool.map(analyze, part, chunksize=20) if pool else map(analyze, part))
            if log:
                print(f"  {min(i + chunk, len(items))}/{len(items)}", file=sys.stderr)
    finally:
        if pool:
            pool.close()
            pool.join()
    out = {}
    for h in hashes:
        after = [metrics.get(new, EMPTY) if new != ZERO else EMPTY for _, new, _ in changes.get(h, [])]
        before = [metrics.get(old, EMPTY) if old != ZERO else EMPTY for old, _, _ in changes.get(h, [])]
        ccn = sum(a[0] for a in after)
        nfunc = sum(a[2] for a in after)
        out[h] = {"ccn_sum": ccn, "ccn_max": max([a[1] for a in after], default=0),
                  "ccn_avg": round(ccn / nfunc, 4) if nfunc else 0.0,
                  "nloc": sum(a[3] for a in after), "nfunc": nfunc,
                  "params_avg": round(sum(a[4] for a in after) / nfunc, 4) if nfunc else 0.0,
                  "dccn": ccn - sum(b[0] for b in before), "dnfunc": nfunc - sum(b[2] for b in before)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("csv", help="mine.py chiqargan CSV (commit ro'yxati uchun)")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--chunk", type=int, default=1500)
    args = ap.parse_args()

    import csv
    hashes = [r["hash"] for r in csv.DictReader(open(args.csv, encoding="utf-8"))]
    rows = commit_metrics(args.repo, hashes, args.jobs, args.chunk, log=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["hash"] + CODE_FEATURES)
        for h in hashes:
            w.writerow([h] + [rows[h][k] for k in CODE_FEATURES])
    print(f"Tayyor: {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
