#!/usr/bin/env python3
"""Datasetlar jadvali: loyiha, asosiy til, davr, commit, tuzatish, xato kirituvchi %.

    python dataset_stats.py data/*.csv --repos repos
"""
import argparse
import csv
import datetime as dt
import json
import os
import subprocess
from collections import Counter

LANG = {".java": "Java", ".py": "Python", ".js": "JavaScript", ".mjs": "JavaScript", ".cjs": "JavaScript",
        ".jsx": "JavaScript", ".ts": "TypeScript", ".tsx": "TypeScript", ".mts": "TypeScript",
        ".vue": "Vue", ".go": "Go"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--repos", nargs="+", default=["repos"], help="bir nechta katalog bo'lishi mumkin")
    ap.add_argument("--json", default="model/datasets.json")
    args = ap.parse_args()
    out = []
    for p in args.csv:
        rows = list(csv.DictReader(open(p, encoding="utf-8")))
        name = rows[0]["project"]
        t = sorted(int(r["time"]) for r in rows)
        repo = next((os.path.join(d, name) for d in args.repos if os.path.isdir(os.path.join(d, name))),
                    os.path.join(args.repos[0], name))
        files = subprocess.run(["git", "-C", repo, "ls-tree", "-r", "--name-only", "HEAD"], capture_output=True, text=True,
                               encoding="utf-8").stdout.split()
        ext = Counter(LANG.get(os.path.splitext(f)[1].lower()) for f in files)
        ext.pop(None, None)
        total = subprocess.run(["git", "-C", repo, "rev-list", "--count", "--no-merges", "HEAD"],
                               capture_output=True, text=True).stdout.strip()
        head = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True,
                              text=True).stdout.strip()
        n, fix, bug = len(rows), sum(int(r["fix"]) for r in rows), sum(int(r["buggy"]) for r in rows)
        out.append({"project": name, "language": ext.most_common(1)[0][0] if ext else "?",
                    "start": dt.datetime.fromtimestamp(t[0], dt.timezone.utc).date().isoformat(),
                    "end": dt.datetime.fromtimestamp(t[-1], dt.timezone.utc).date().isoformat(),
                    "all_commits_no_merges": int(total), "code_commits": n, "fix": fix,
                    "fix_pct": 100 * fix / n, "buggy": bug, "buggy_pct": 100 * bug / n, "head": head})
    os.makedirs(os.path.dirname(args.json), exist_ok=True)
    json.dump(out, open(args.json, "w", encoding="utf-8"), indent=2)
    print("| Loyiha | Til | Davr | Commit (merge'siz) | Kod commit'lari | Tuzatish | Xato kirituvchi | HEAD |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for d in out:
        print(f"| {d['project']} | {d['language']} | {d['start']} – {d['end']} | {d['all_commits_no_merges']} | "
              f"{d['code_commits']} | {d['fix']} ({d['fix_pct']:.1f}%) | {d['buggy']} ({d['buggy_pct']:.1f}%) | {d['head'][:10]} |")


if __name__ == "__main__":
    main()
