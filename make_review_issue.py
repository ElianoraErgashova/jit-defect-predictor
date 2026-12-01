#!/usr/bin/env python3
"""2-bosqich belgilarini qo'lda tekshirish: har loyihadan N ta tasodifiy buggy=1 (check_labels.py)
va ko'r-ko'rona varaq logs/human_review_issue.csv (project, idx, bic, verdict, izoh).

    python make_review_issue.py -n 5 --seed 2
"""
import argparse
import csv
import glob
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor


def job(csv_path, n, seed):
    p = os.path.splitext(os.path.basename(csv_path))[0]
    if os.path.isdir(os.path.join("repos", p)):
        repo, mode = os.path.join("repos", p), ["--fix-mode", "refs", "--bug-refs", f"logs/bugs/{p}.json"]
    else:
        repo, mode = os.path.join("repos_ts", p), ["--fix-mode", "conv"]
    out = f"logs/checkissue_{p}.txt"
    with open(out, "w", encoding="utf-8") as f:
        subprocess.run([sys.executable, "check_labels.py", repo, csv_path, "-n", str(n), "--seed", str(seed), *mode],
                       stdout=f, stderr=subprocess.DEVNULL, check=True, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    return p, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=5)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    files = sorted(glob.glob("data_issue/*.csv"))
    with ThreadPoolExecutor(args.jobs) as ex:
        done = list(ex.map(lambda c: job(c, args.n, args.seed), files))
    rows = []
    for p, out in done:
        for m in re.finditer(r"^=== \[(\d+)\] BIC (\w+)", open(out, encoding="utf-8").read(), re.M):
            rows.append({"project": p, "idx": m.group(1), "bic": m.group(2), "verdict": "", "izoh": ""})
    with open("logs/human_review_issue.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["project", "idx", "bic", "verdict", "izoh"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} qator -> logs/human_review_issue.csv ({len(done)} loyiha)")


if __name__ == "__main__":
    main()
