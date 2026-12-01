#!/usr/bin/env python3
"""REPORT.md ni yig'adi: logs/REPORT.template.md dagi {{...}} o'rniga skriptlar chiqargan jadvallar.

Avval jadvallarni yangilash (hammasi lokal fayllardan):
    python dataset_stats.py data/*.csv --json model/datasets.json > logs/datasets.md
    python label_precision.py logs/label_review.csv > logs/label_precision.md
    python report_tables.py --model-dir model > logs/report_tables_model.md
    python module_tables.py --model-dir model --level file > logs/module_tables_model_file.md
    python compare_tables.py --model-dir model_code > logs/compare_tables_main.md
    ... (qolganlari pastdagi SOURCES ro'yxatida)
Keyin:
    python build_report.py
"""
import json


def r(p):
    return open(p, encoding="utf-8").read().strip()


def importance():
    m, e = json.load(open("model/metrics.json", encoding="utf-8")), json.load(open("model/experiments.json", encoding="utf-8"))
    mc, ec = json.load(open("model_clean/metrics.json", encoding="utf-8")), json.load(open("model_clean/experiments.json", encoding="utf-8"))
    cols = [m["permutation_importance"], e["figures"]["mean_abs_shap"], mc["permutation_importance"], ec["figures"]["mean_abs_shap"]]
    rows = []
    for i in range(14):
        cells = []
        for j, c in enumerate(cols):
            cells += [c[i][0], f"{c[i][1]:+.4f}" if j % 2 == 0 else f"{c[i][1]:.4f}"]
        rows.append(f"| {i + 1} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def stats(d):
    s = [ln for ln in r(f"{d}/stats.md").split("\n") if not ln.startswith(("Validatsiya AUC", "train.py tanlagan"))]
    return "\n".join(("#" + ln) if ln.startswith("### ") else ln for ln in s).strip()


SOURCES = {
    "{{DATASETS}}": lambda: r("logs/datasets.md"),
    "{{DATASETS_CLEAN}}": lambda: r("logs/datasets_clean.md"),
    "{{DATASETS_DJANGO}}": lambda: r("logs/datasets_django.md"),
    "{{LABELS}}": lambda: r("logs/label_precision.md"),
    "{{LABELS_CLEAN}}": lambda: r("logs/label_precision_clean.md"),
    "{{RESULTS}}": lambda: r("model/results.md"),
    "{{RESULTS_CLEAN}}": lambda: r("model_clean/results.md"),
    "{{TABLES}}": lambda: r("logs/report_tables_model.md").replace("#### ", "##### "),
    "{{TABLES_CLEAN}}": lambda: r("logs/report_tables_clean.md").replace("#### ", "##### "),
    "{{STATS}}": lambda: stats("model"),
    "{{STATS_CLEAN}}": lambda: stats("model_clean"),
    "{{IMPORTANCE}}": importance,
    "{{MOD_MAIN_FILE}}": lambda: r("logs/module_tables_model_file.md"),
    "{{MOD_CLEAN_FILE}}": lambda: r("logs/module_tables_model_clean_file.md"),
    "{{MOD_MAIN_DIR}}": lambda: r("logs/module_tables_model_dir.md"),
    "{{MOD_CLEAN_DIR}}": lambda: r("logs/module_tables_model_clean_dir.md"),
    "{{CODE_MAIN}}": lambda: r("logs/compare_tables_main.md"),
    "{{CODE_CLEAN}}": lambda: r("logs/compare_tables_clean.md"),
    "{{FILE_MAIN}}": lambda: r("model/file_level.md"),
    "{{DATASETS_ISSUE}}": lambda: r("logs/datasets_issue.md"),
    "{{LABELS_ISSUE}}": lambda: r("logs/label_precision_issue.md"),
    "{{RESULTS_ISSUE}}": lambda: r("model_issue/results.md"),
    "{{TABLES_ISSUE}}": lambda: r("logs/report_tables_issue.md").replace("#### ", "##### "),
    "{{STATS_ISSUE}}": lambda: stats("model_issue"),
    "{{CODE_ISSUE}}": lambda: r("logs/compare_tables_issue.md"),
    "{{SIZE_ISSUE}}": lambda: r("logs/size_baseline_issue.md").replace("### ", "##### "),
    "{{SIZE_MAIN}}": lambda: r("logs/size_baseline_model.md").replace("### ", "##### "),
    "{{DEPLOY_ISSUE}}": lambda: r("model_deploy_issue/results.md"),
    "{{LABEL_TIMING}}": lambda: r("logs/label_timing_issue.md"),
    "{{LABEL_TIMING_RESULTS}}": lambda: r("logs/label_timing_results.md"),
    "{{CODE_ISSUE_RT}}": lambda: r("logs/compare_tables_issue_rt.md"),
    "{{BASELINES_ISSUE_RT}}": lambda: r("logs/baselines_issue_rt.md").replace("### ", "##### "),
    "{{WINDOWS_ISSUE}}": lambda: r("logs/windows_issue.md").replace("### ", "##### "),
    "{{APACHEJIT}}": lambda: r("logs/apachejit.md").replace("### ", "##### "),
    "{{TUNING}}": lambda: r("logs/tuning_issue_rt.md").replace("### ", "##### "),
    "{{EVAL_JPRQ}}": lambda: r("logs/eval_jprq.md").replace("## jprq", "##### jprq"),
    "{{DEPLOY}}": lambda: r("model_deploy/results.md").replace("**Validatsiya", "**Validatsiya").replace("**Test (", "**Test ("),
    # tozalangan variant: faqat asosiy jadval va loyihalar (testlar jadvalisiz)
    "{{FILE_CLEAN}}": lambda: r("model_clean/file_level.md").split("\n| Taqqoslash")[0].strip()
    + "\n\n" + r("model_clean/file_level.md").split("\n\n")[-1].strip(),
}


def main():
    t = r("logs/REPORT.template.md")
    for k, fn in SOURCES.items():
        assert k in t, k
        t = t.replace(k, fn())
    assert "{{" not in t, "to'ldirilmagan placeholder qoldi"
    open("REPORT.md", "w", encoding="utf-8").write(t + "\n")
    print(f"REPORT.md: {len(t.splitlines())} qator")


if __name__ == "__main__":
    main()
