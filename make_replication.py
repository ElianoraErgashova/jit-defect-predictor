#!/usr/bin/env python3
"""Takrorlash to'plamini (replication package) LOKAL yig'adi: faqat ochiq loyihalar ma'lumoti, kod va
jamlangan natijalar. Hech narsa tashqariga yuklanmaydi; yuklash (Zenodo va h.k.) foydalanuvchi qarori.

Ruxsat ro'yxati (allowlist) bo'yicha ko'chiriladi; so'ng har bir fayl yopiq repozitoriy nomlari va
shaxsiy ma'lumotlar bo'yicha tekshiriladi (--deny). Biror moslik topilsa, to'plam yaratilmaydi.

Kiritilmaydi: REPORT.md (yopiq repozitoriylar diagnostikasi bor), *_LOCAL_ONLY*, ilova jurnallari,
model.joblib (pickle; tashqariga chiqarish foydalanuvchidan so'raladi), repos*/ (git klonlar),
ApacheJIT CSV (asl manbadan yuklab olinadi), qo'lda tekshiruv fayllari (ko'r baholash tugamagan).

    python make_replication.py -o replication_package --deny "nom1,nom2"
"""
import argparse
import glob
import hashlib
import os
import re
import shutil
import sys
import zipfile

CODE = ["jitdp.py", "mine.py", "mine_issue_all.py", "fetch_bugs.py", "screen_projects.py", "code_metrics.py",
        "train.py", "experiments.py", "stats.py", "size_baseline.py", "compare_features.py", "deploy_train.py",
        "baselines.py", "windows.py", "label_timing.py", "compare_label_timing.py", "apachejit_eval.py",
        "tune.py", "dataset_stats.py", "label_precision.py", "check_labels.py", "agreement.py",
        "file_level.py", "module_eval.py", "module_tables.py", "report_tables.py", "compare_tables.py",
        "make_review_issue.py", "predict.py", "evaluate_repo.py", "requirements.txt"]
DATA = ["data/*.csv", "data_clean/*.csv", "data_issue/*.csv", "data_issue/*.meta.json", "data_code/*.csv",
        "data_excluded/django.csv", "logs/bugs/*.json"]
RESULTS = ["logs/label_timing_*.md", "logs/label_timing_results.md", "logs/baselines_issue*.md",
           "logs/baselines_issue*.json", "logs/windows_issue.*", "logs/apachejit.*", "logs/tuning_issue_rt.*",
           "logs/compare_tables_*.md", "logs/datasets*.md", "logs/datasets_django.json", "logs/size_baseline_*.md",
           "logs/label_precision*.md", "logs/report_tables_*.md", "logs/module_tables_*.md", "logs/pip_freeze.txt",
           "model*/metrics.json", "model*/results.md", "model*/experiments.md", "model*/experiments.json",
           "model*/stats.md", "model*/*.md", "figures*/*.png"]
TEXT = (".py", ".md", ".json", ".csv", ".txt")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", default="replication_package")
    ap.add_argument("--deny", required=True, help="vergul bilan: fayllarda uchramasligi kerak bo'lgan so'zlar")
    ap.add_argument("--readme", default="REPLICATION.md")
    args = ap.parse_args()
    deny = [w.strip().lower() for w in args.deny.split(",") if w.strip()]
    if os.path.exists(args.out):
        shutil.rmtree(args.out)

    files = []
    for group, pats in (("code", CODE), ("data", DATA), ("results", RESULTS)):
        for pat in pats:
            for p in sorted(glob.glob(pat)):
                p = p.replace("\\", "/")
                if "LOCAL_ONLY" in p or p.endswith(".joblib") or p.startswith("model_deploy/") and p.endswith(".csv"):
                    continue
                files.append((group, p))
    files = list(dict.fromkeys(files))

    bad = []
    pat = re.compile("|".join(map(re.escape, deny)), re.I) if deny else None
    email = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
    for _, p in files:
        if not p.endswith(TEXT):
            continue
        txt = open(p, encoding="utf-8", errors="replace").read()
        if pat and pat.search(txt):
            bad.append((p, pat.search(txt).group(0)))
        if not p.endswith(".py"):
            m = email.search(txt)
            if m and not m.group(0).endswith(("noreply@github.com", "users.noreply.github.com")):
                bad.append((p, "email"))
    if bad:
        for p, w in bad:
            print(f"! {p}: taqiqlangan moslik ({w})", file=sys.stderr)
        sys.exit("To'plam yaratilmadi: yuqoridagi fayllarni ruxsat ro'yxatidan chiqaring.")

    manifest = []
    for group, p in files:
        dst = os.path.join(args.out, group, p)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(p, dst)
        manifest.append(f"{sha256(p)}  {group}/{p}")
    shutil.copy2(args.readme, os.path.join(args.out, "README.md"))
    with open(os.path.join(args.out, "SHA256SUMS.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(manifest) + "\n")
    zpath = args.out + ".zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, names in os.walk(args.out):
            for n in names:
                full = os.path.join(root, n)
                z.write(full, os.path.relpath(full, os.path.dirname(os.path.abspath(args.out)) or "."))
    size = sum(os.path.getsize(os.path.join(r, n)) for r, _, ns in os.walk(args.out) for n in ns)
    counts = {g: sum(1 for x, _ in files if x == g) for g in ("code", "data", "results")}
    print(f"{args.out}/: {len(files)} fayl ({counts}), {size / 1e6:.1f} MB; zip {os.path.getsize(zpath) / 1e6:.1f} MB "
          f"-> {zpath}. Tekshiruv: {len(deny)} ta taqiqlangan so'z va email bo'yicha moslik yo'q.")


if __name__ == "__main__":
    main()
