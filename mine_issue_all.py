#!/usr/bin/env python3
"""2-bosqich datasetini (data_issue/) bitta buyruq bilan qayta yig'ish.

    python mine_issue_all.py --jobs 8

Loyihalar ro'yxati va rejimlar: commons-io, commons-lang (Jira), requests (GitHub "Bug"),
qolganlari repos_ts/ dagi saralashdan o'tgan TS/JS loyihalar (Conventional Commits).
flask GitHub belgilari bilan 30 dan kam xato kirituvchi bergani uchun kiritilmagan.
"""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

REFS = ["commons-io", "commons-lang", "requests"]
CONV = ["TanStack_query", "angular_angular-cli", "conventional-changelog_commitlint", "facebook_docusaurus",
        "ionic-team_stencil", "mikro-orm_mikro-orm", "nestjs_nest", "nuxt_nuxt", "trpc_trpc",
        "typeorm_typeorm", "unjs_h3", "vitejs_vite", "vitest-dev_vitest", "vuejs_core", "vuejs_pinia",
        "vuejs_router", "vueuse_vueuse"]


def run(p, out_dir, szz):
    if p in REFS:
        cmd = [f"repos/{p}", "--fix-mode", "refs", "--bug-refs", f"logs/bugs/{p}.json"]
    else:
        cmd = [f"repos_ts/{p}", "--fix-mode", "conv", "--conv-start", "0.8"]
    os.makedirs("logs/mine_issue", exist_ok=True)
    with open(f"logs/mine_issue/{p}.log", "w", encoding="utf-8") as log:
        r = subprocess.run([sys.executable, "mine.py", *cmd, "-o", f"{out_dir}/{p}.csv", "--szz", szz],
                           stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    last = open(f"logs/mine_issue/{p}.log", encoding="utf-8").read().strip().splitlines()[-1]
    return p, r.returncode, last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_issue")
    ap.add_argument("--szz", default="v2")
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    # katta loyihalar birinchi: umumiy vaqt qisqaroq
    order = sorted(REFS + CONV, key=lambda p: -os.path.getsize(f"data_issue_v1/{p}.csv")
                   if os.path.exists(f"data_issue_v1/{p}.csv") else 0)
    with ThreadPoolExecutor(args.jobs) as ex:
        for p, rc, last in ex.map(lambda p: run(p, args.out, args.szz), order):
            print(f"{p}: rc={rc} | {last}", flush=True)


if __name__ == "__main__":
    main()
