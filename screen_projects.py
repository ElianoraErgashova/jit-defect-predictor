#!/usr/bin/env python3
"""2-bosqich: nomzod TS/JS loyihalarni oldindan belgilangan mezonlar bo'yicha saralash (SZZ'siz, tez).

Mezonlar (ma'lumotni ko'rishdan oldin yozilgan):
  1) o'zgargan kod fayllarining >= 70% i JS/TS (.js .jsx .ts .tsx .mjs .cjs .mts .cts .vue);
  2) Conventional Commits'ga o'tilgandan keyin (suffiks ulushi >= 0.8) >= 500 kod commit'i;
  3) (SZZ'dan keyin, mine.py) >= 30 xato kirituvchi commit - bu yerda tekshirilmaydi.

    python screen_projects.py repos_ts/* > logs/screen_ts.md
"""
import datetime as dt
import os
import sys
from collections import Counter

import jitdp
from mine import conv_start

JS = {".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".mts", ".cts", ".vue"}


def main():
    print("| Loyiha | kod commit'lari | JS/TS ulushi | conventional (hammasi) | boshlanish | "
          "boshlanishdan keyin | fix: (keyin) | 1-mezon | 2-mezon |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for repo in sys.argv[1:]:
        rows, files_of = jitdp.mine(repo, fix_fn=jitdp.is_fix_conv)
        if not rows:
            continue
        ext = Counter(os.path.splitext(f)[1].lower() for fs in files_of.values() for f in fs)
        js = sum(v for k, v in ext.items() if k in JS) / max(sum(ext.values()), 1)
        s = conv_start(rows, 0.8)
        kept = rows[s:]
        day = dt.datetime.fromtimestamp(kept[0]["time"]).date() if kept else "-"
        c1, c2 = js >= 0.70, len(kept) >= 500
        print(f"| {os.path.basename(repo)} | {len(rows)} | {js:.2f} | "
              f"{sum(r['conv'] for r in rows) / len(rows):.2f} | {day} | {len(kept)} | "
              f"{sum(r['fix'] for r in kept)} | {'ha' if c1 else "yo'q"} | {'ha' if c2 else "yo'q"} |",
              flush=True)


if __name__ == "__main__":
    main()
