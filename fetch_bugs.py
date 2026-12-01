#!/usr/bin/env python3
"""Issue tracker'dan turi/yorlig'i "Bug" bo'lgan issue'lar ro'yxatini oladi (faqat ochiq loyihalar,
ommaviy API, token kerak emas). Natija mine.py --fix-mode refs --bug-refs uchun.

    python fetch_bugs.py jira LANG -o logs/bugs/commons-lang.json
    python fetch_bugs.py jira IO -o logs/bugs/commons-io.json
    python fetch_bugs.py github pallets/flask --label bug -o logs/bugs/flask.json
    python fetch_bugs.py github psf/requests --label Bug -o logs/bugs/requests.json

Chiqish: {"source", "query", "pattern", "ids", "n", "fetched_at"}.
"""
import argparse
import datetime as dt
import json
import os
import time
import urllib.parse
import urllib.request

UA = {"User-Agent": "jit-defect-research-script", "Accept": "application/json"}


def get(url):
    for attempt in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return json.load(r)
        except Exception:
            if attempt == 4:
                raise
            time.sleep(5 * (attempt + 1))


def jira(project):
    jql = f"project = {project} AND issuetype = Bug"
    ids, start = [], 0
    while True:
        q = urllib.parse.urlencode({"jql": jql, "fields": "key", "maxResults": 1000, "startAt": start})
        d = get(f"https://issues.apache.org/jira/rest/api/2/search?{q}")
        ids += [i["key"] for i in d["issues"]]
        start += len(d["issues"])
        if not d["issues"] or start >= d["total"]:
            break
    return jql, rf"\b({project}-\d+)\b", ids


def github(repo, label):
    ids, page = [], 1
    while True:
        q = urllib.parse.urlencode({"labels": label, "state": "all", "per_page": 100, "page": page})
        d = get(f"https://api.github.com/repos/{repo}/issues?{q}")
        if not d:
            break
        ids += [str(i["number"]) for i in d]  # issue'lar va PR'lar (PR ham issue raqamiga ega)
        page += 1
    return f"{repo} label:{label} (issue va PR)", r"(?:#|GH-)(\d+)\b", ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", choices=["jira", "github"])
    ap.add_argument("target", help="Jira loyiha kaliti yoki GitHub owner/repo")
    ap.add_argument("--label", default="bug")
    ap.add_argument("-o", "--out", required=True)
    args = ap.parse_args()
    query, pattern, ids = jira(args.target) if args.source == "jira" else github(args.target, args.label)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump({"source": args.source, "query": query, "pattern": pattern, "ids": sorted(set(ids)),
               "n": len(set(ids)), "fetched_at": dt.datetime.now(dt.timezone.utc).isoformat()},
              open(args.out, "w", encoding="utf-8"), indent=1)
    print(f"{args.target}: {len(set(ids))} ta bug -> {args.out}")


if __name__ == "__main__":
    main()
