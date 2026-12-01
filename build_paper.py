#!/usr/bin/env python3
"""Maqola qoralamasini (PAPER.md) shablondan yig'adi: matndagi va jadvallardagi har bir son skript
natijalaridan (JSON/CSV) olinadi, qo'lda yozilmaydi.

Shablonda: {{nom}} yoki {{nom|.1%}} - N lug'atidagi qiymat (format ixtiyoriy, standart .3f);
{{T:nom}} - jadval. Noma'lum nom xato beradi. Sonlar ro'yxati logs/paper_numbers.json ga ham yoziladi.

Yopiq repozitoriylar haqidagi hech qanday ma'lumot ishlatilmaydi (faqat ochiq loyihalar natijalari).

    python build_paper.py            # PAPER.template.md -> PAPER.md
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd

from compare_label_timing import means
from train import temporal_split

M = {"Model (HistGradientBoosting), xavf": "HGB (risk)",
     "Model (HistGradientBoosting), zichlik": "HGB (density)",
     "LR (Kamei), xavf": "LR-Kamei (risk)", "LR (Kamei), zichlik": "LR-Kamei (density)",
     "CBS+ (LR)": "CBS+", "LApredict (la)": "LApredict", "LApredict (la), zichlik": "LApredict (density)",
     "Hajm (la+ld)": "Size (la+ld)", "Eng kichik birinchi": "Smallest-first"}
FAM = {"Logistik regressiya": "LR", "Random Forest": "RF", "HistGradientBoosting": "HGB", "LightGBM": "LightGBM"}
MET = {"auc": "AUC", "f1": "F1", "mcc": "MCC", "recall@20%effort": "R@20%E", "popt": "Popt",
       "pci@20%": "PCI@20%", "ifa": "IFA"}
HGBd, HGBr = "Model (HistGradientBoosting), zichlik", "Model (HistGradientBoosting), xavf"
LRd, LRr = "LR (Kamei), zichlik", "LR (Kamei), xavf"
SMALL, SIZE, LAP = "Eng kichik birinchi", "Hajm (la+ld)", "LApredict (la)"


def J(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def nm(x):
    x = np.asarray(x, float)
    return float("nan") if np.isnan(x).all() else float(np.nanmean(x))


def pm(per, mth, k):
    return nm([v[mth][k] for v in per.values()])


def tl(tests, mth, k):
    for t in tests:
        if t["method"] == mth and t["metric"] == k:
            return t
    raise KeyError((mth, k))


def pfmt(v):
    if v >= 1e-3:
        return f"{v:.2g}"
    mant, ex = f"{v:.1e}".split("e")
    sup = str(int(ex)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{mant}×10{sup}"


def fmt(v, f=".3f"):
    if isinstance(v, str):
        return v
    if isinstance(v, (int, np.integer)) and f == ".3f":
        return f"{v:,}".replace(",", " ")
    if f == "p":
        return pfmt(v)
    if f == "d":
        return f"{v:+.3f}"
    return format(v, f)


def ptxt(v):
    return "–" if v != v else pfmt(v)


def mag(d):
    d = abs(d)
    return "negligible" if d < 0.147 else "small" if d < 0.33 else "medium" if d < 0.474 else "large"


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)] +
                     ["| " + " | ".join(r) + " |" for r in rows])


def cell(v, f=".3f"):
    return "–" if v != v else (f"{v:.0f}" if f == "int" else format(v, f))


def main():
    N, T = {}, {}
    mt = J("model_issue_rt/metrics.json")
    exo, exr = J("model_issue/experiments.json"), J("model_issue_rt/experiments.json")
    b = J("logs/baselines_issue_rt.json")
    w = J("logs/windows_issue.json")
    a = J("logs/apachejit.json")
    c = J("model_code_issue_rt/compare.json")
    d = J("model_deploy_issue_rt/metrics.json")
    tu = J("logs/tuning_issue_rt.json") if os.path.exists("logs/tuning_issue_rt.json") else None

    # --- Dataset va belgilar vaqti (label_timing.py dagi hisob, xuddi shu kod)
    rows, tot = [], np.zeros(4)
    files = sorted(f for f in os.listdir("data_issue") if f.endswith(".csv"))
    for f in files:
        g = pd.read_csv(os.path.join("data_issue", f))
        meta = J(os.path.join("data_issue", f[:-4] + ".meta.json"))
        tr_o, te = temporal_split(g, 0.8, 90)
        tr_r, _ = temporal_split(g, 0.8, 90, "realistic")
        cutoff = te["time"].iloc[0]
        bb = tr_o[tr_o["buggy"] == 1]
        known = int((bb["fix_time"] < cutoff).sum())
        lag = float(((bb["fix_time"] - bb["time"]) / 86400).median())
        tot += [len(tr_o), len(bb), known, len(tr_o) - len(tr_r)]
        t0, t1 = pd.to_datetime([g["time"].min(), g["time"].max()], unit="s")
        rows.append([meta["project"], {"refs": "issue tracker", "conv": "Conv. Commits"}[meta["fix_mode"]],
                     f"{t0:%Y-%m} – {t1:%Y-%m}", f"{len(g)}", f"{g['buggy'].mean():.1%}",
                     f"{len(tr_o)} / {len(te)}", f"{known / max(len(bb), 1):.1%}", f"{lag:.0f}"])
    T["datasets"] = table(["Project", "Fix labels", "Period", "Commits", "Buggy", "Train / test",
                           "Train labels known at cutoff", "Median days to fix"], rows)
    N.update(n_projects=len(files), n_commits=int(sum(int(r[3]) for r in rows)),
             leak_buggy=int(tot[1]), leak_known=int(tot[2]), leak_future=int(tot[1] - tot[2]),
             leak_share=float(1 - tot[2] / tot[1]), leak_known_share=float(tot[2] / tot[1]),
             leak_dropped=int(tot[3]),
             leak_min=min(float(r[6].rstrip("%")) for r in rows) / 100,
             leak_max=max(float(r[6].rstrip("%")) for r in rows) / 100,
             lag_min=min(float(r[7]) for r in rows), lag_max=max(float(r[7]) for r in rows))
    N.update(n_train=mt["n_train"], n_test=mt["n_test"], buggy_train=mt["buggy_share_train"],
             buggy_test=mt["buggy_share_test"], best=FAM[mt["best"]])
    lp = open("logs/label_precision_issue.md", encoding="utf-8").read()
    m = re.search(r"\| JAMI \| (\d+) \| (\d+) \| (\d+) \| (\d+) \|", lp)
    N.update(lp_tp=int(m.group(1)), lp_fp=int(m.group(2)), lp_unc=int(m.group(3)), lp_n=int(m.group(4)),
             lp_prec=int(m.group(1)) / int(m.group(4)), lp_prec_dec=int(m.group(1)) / (int(m.group(1)) + int(m.group(2))))

    # --- RQ1: oracle va realistik
    rq1 = []
    keys = ["auc", "f1", "mcc", "recall@20%effort", "popt"]
    for key, lab in (("pooled", "Pooled"), ("within", "Within-project"), ("cross", "Cross-project (LOPO)")):
        for name in ("HistGradientBoosting", "Logistik regressiya"):
            vo, vr = means(exo, key, name), means(exr, key, name)
            for i, k in enumerate(keys):
                N[f"rq1_{key}_{FAM[name]}_{k}_o"], N[f"rq1_{key}_{FAM[name]}_{k}_r"] = vo[i], vr[i]
            rq1.append([lab, FAM[name]] + [f"{o:.3f} → {r:.3f}" for o, r in zip(vo, vr)])
    T["rq1"] = table(["Setting", "Model", "AUC", "F1", "MCC", "R@20%E", "Popt"], rq1)
    for key in ("within", "cross"):
        s = exr[f"stats_{key}"]["auc"]
        N[f"rq1_{key}_hgb_vs_lr_p"], N[f"rq1_{key}_hgb_vs_lr_d"] = s["wilcoxon_p"], s["cliffs_delta"]

    # --- RQ2: bazaviy usullar
    order = list(M)
    for key, lab in (("pooled", "pooled"), ("within", "within"), ("cross", "cross")):
        rows = []
        for mth in order:
            v = {k: (b["pooled"][mth][k] if key == "pooled" else pm(b[key], mth, k)) for k in MET}
            for k in MET:
                N[f"rq2_{key}_{M[mth]}_{k}"] = v[k]
            rows.append([M[mth]] + [cell(v[k], "int" if k == "ifa" else ".3f") for k in MET])
        T[f"rq2_{key}"] = table(["Method"] + list(MET.values()), rows)
    for key in ("within", "cross"):
        rows = []
        for t in b["tests"][key]:
            N[f"rq2_{key}_{M[t['method']]}_{t['metric']}_holm"] = t["holm"]
            N[f"rq2_{key}_{M[t['method']]}_{t['metric']}_d"] = t["delta"]
            rows.append([M[t["method"]], MET[t["metric"]], f"{t['ref']:.3f}", f"{t['other']:.3f}",
                         ptxt(t["holm"]), f"{t['delta']:+.3f} ({mag(t['delta'])})"])
        T[f"rq2_tests_{key}"] = table(["Compared with HGB (density)", "Metric", "HGB (density)", "Other",
                                       "Holm p", "Cliff's δ"], rows)
    N["rq2_n_within"], N["rq2_n_cross"] = len(b["within"]), len(b["cross"])

    # --- RQ3: kod metrikalari
    rows = []
    for key, lab in (("pooled", "Pooled (10 seeds)"), ("within_project_level", "Within (project level)"),
                     ("cross_project_level", "Cross (project level)")):
        for name, s in c["stats"][key].items():
            for k in ("auc", "popt"):
                N[f"rq3_{key}_{FAM[name]}_{k}_A"], N[f"rq3_{key}_{FAM[name]}_{k}_B"] = s[k]["A"], s[k]["B"]
                N[f"rq3_{key}_{FAM[name]}_{k}_p"], N[f"rq3_{key}_{FAM[name]}_{k}_d"] = s[k]["p"], s[k]["delta"]
            pooled = key == "pooled"  # seed juftlari mustaqil emas: test ko'rsatilmaydi
            pv = lambda k: "–" if pooled else ptxt(s[k]["p"])
            dv = lambda k: "–" if pooled else f"{s[k]['delta']:+.3f}"
            rows.append([lab, FAM[name], f"{s['auc']['A']:.3f} → {s['auc']['B']:.3f}", pv("auc"), dv("auc"),
                         f"{s['popt']['A']:.3f} → {s['popt']['B']:.3f}", pv("popt"), dv("popt")])
    T["rq3"] = table(["Setting", "Model", "AUC (A → B)", "p", "δ", "Popt (A → B)", "p", "δ"], rows)
    T["rq3_imp"] = table(["Rank", "Feature", "ΔAUC"], [[str(i + 1), n, f"{v:+.4f}"]
                                                      for i, (n, v) in enumerate(c["perm_importance_B"][:10])])
    N["rq3_n_code_feats"] = len(c["perm_importance_B"]) - 14
    gains = [c["stats"][k][m]["auc"]["B"] - c["stats"][k][m]["auc"]["A"]
             for k in ("within_project_level", "cross_project_level") for m in c["stats"][k]]
    N["rq3_auc_gain_min"], N["rq3_auc_gain_max"] = min(gains), max(gains)

    # --- RQ4a: vaqt oynalari
    for key in ("within", "cross"):
        N[f"rq4_{key}_blocks"] = len(w[key])
        rows = []
        for mth in order:
            v = {k: pm(w[key], mth, k) for k in ("auc", "recall@20%effort", "popt", "pci@20%")}
            for k, x in v.items():
                N[f"rq4_{key}_{M[mth]}_{k}"] = x
            fr = w["friedman"][key]
            ra = fr["auc"]["ranks"].get(mth, float("nan"))
            rp = fr["popt"]["ranks"].get(mth, float("nan"))
            N[f"rq4_{key}_{M[mth]}_rank_auc"], N[f"rq4_{key}_{M[mth]}_rank_popt"] = ra, rp
            rows.append([M[mth], cell(v["auc"]), cell(ra, ".2f"), cell(v["popt"]), cell(rp, ".2f"),
                         cell(v["recall@20%effort"]), cell(v["pci@20%"])])
        T[f"rq4_{key}"] = table(["Method", "AUC", "AUC rank", "Popt", "Popt rank", "R@20%E", "PCI@20%"], rows)
        for m_ in ("auc", "popt"):
            N[f"rq4_{key}_cd_{m_}"] = w["friedman"][key][m_]["cd"]
            N[f"rq4_{key}_friedman_p_{m_}"] = w["friedman"][key][m_]["p"]
        for t in w[f"tests_{key}"]:
            N[f"rq4_{key}_{M[t['method']]}_{t['metric']}_holm"] = t["holm"]
            N[f"rq4_{key}_{M[t['method']]}_{t['metric']}_d"] = t["delta"]
    N["rq4_skipped"] = 5 * N["n_projects"] - N["rq4_within_blocks"]

    # --- RQ4b: sozlash
    if tu:
        rows = []
        r = tu["pooled"]
        for fam in FAM:
            for kind in ("default", "tuned"):
                v = r[fam][kind]
                N[f"tu_pooled_{FAM[fam]}_{kind}_auc"] = v["auc"]
                N[f"tu_pooled_{FAM[fam]}_{kind}_popt_z"] = v["popt_zichlik"]
                N[f"tu_pooled_{FAM[fam]}_{kind}_val"] = r[fam][f"{kind}_val_auc"]
        for kind in ("default", "tuned"):
            N[f"tu_pooled_best_{kind}"] = FAM[r[f"_best_{kind}"]["family"]]
            N[f"tu_pooled_best_{kind}_auc"] = r[f"_best_{kind}"]["auc"]
            N[f"tu_pooled_best_{kind}_popt_z"] = r[f"_best_{kind}"]["popt_zichlik"]
        for fam in FAM:
            rows.append(["Pooled", FAM[fam], f"{r[fam]['default_val_auc']:.3f} → {r[fam]['tuned_val_auc']:.3f}",
                         f"{r[fam]['default']['auc']:.3f} → {r[fam]['tuned']['auc']:.3f}",
                         f"{r[fam]['default']['popt_zichlik']:.3f} → {r[fam]['tuned']['popt_zichlik']:.3f}", "", ""])
        for key, lab in (("within", "Within"), ("cross", "Cross (LOPO)")):
            per = tu[key]
            for fam in list(FAM) + ["_best"]:
                if fam == "_best":
                    g = lambda p, kind: per[p][f"_best_{kind}"]
                    gv = lambda p, kind: per[p][per[p][f"_best_{kind}"]["family"]][f"{kind}_val_auc"]
                    name, tname = "Selected on val.", "Tanlangan oila"
                else:
                    g = lambda p, kind, fam=fam: per[p][fam][kind]
                    gv = lambda p, kind, fam=fam: per[p][fam][f"{kind}_val_auc"]
                    name, tname = FAM[fam], fam
                vals = {kind: {k: nm([g(p, kind)[k] for p in per]) for k in ("auc", "popt_zichlik")} for kind in ("default", "tuned")}
                va = {kind: nm([gv(p, kind) for p in per]) for kind in ("default", "tuned")}
                ts = {t["metric"]: t for t in tu["tests"][key] if t["family"] == tname}
                for kind in ("default", "tuned"):
                    N[f"tu_{key}_{name}_{kind}_auc"] = vals[kind]["auc"]
                    N[f"tu_{key}_{name}_{kind}_popt_z"] = vals[kind]["popt_zichlik"]
                N[f"tu_{key}_{name}_auc_holm"], N[f"tu_{key}_{name}_auc_d"] = ts["auc"]["holm"], ts["auc"]["delta"]
                N[f"tu_{key}_{name}_popt_holm"] = ts["popt_zichlik"]["holm"]
                N[f"tu_{key}_{name}_popt_d"] = ts["popt_zichlik"]["delta"]
                N[f"tu_{key}_{name}_better"] = ts["auc"]["better"]
                rows.append([lab, name, f"{va['default']:.3f} → {va['tuned']:.3f}",
                             f"{vals['default']['auc']:.3f} → {vals['tuned']['auc']:.3f}",
                             f"{vals['default']['popt_zichlik']:.3f} → {vals['tuned']['popt_zichlik']:.3f}",
                             f"{ts['auc']['better']}/{ts['auc']['worse']}",
                             f"{ptxt(ts['auc']['holm'])} / {ptxt(ts['popt_zichlik']['holm'])}"])
            sel = {}
            for p in per:
                f_ = FAM[per[p]["_best_tuned"]["family"]]
                sel[f_] = sel.get(f_, 0) + 1
            N[f"tu_{key}_selected"] = ", ".join(f"{k} {v}" for k, v in sorted(sel.items(), key=lambda x: -x[1]))
            N[f"tu_{key}_n"] = len(per)
        T["tuning"] = table(["Setting", "Model", "Val. AUC (default → tuned)", "Test AUC", "Test Popt (density)",
                             "Projects AUC up/down", "Holm p (AUC / Popt)"], rows)
        N["tu_n_iter"] = tu["n_iter"]
        gain = {FAM[f]: r[f]["tuned"]["auc"] - r[f]["default"]["auc"] for f in FAM}
        N["tu_pooled_max_gain_fam"] = max(gain, key=gain.get)
        N["tu_pooled_max_gain"] = max(gain.values())
        N["tu_cross_max_absd"] = max(abs(t["delta"]) for t in tu["tests"]["cross"])
    else:
        T["tuning"] = "_(tune.py natijasi hali yo'q)_"

    # --- RQ4c: ApacheJIT
    N.update(aj_n=sum(v["n"] for v in a["projects"].values()), aj_projects=len(a["projects"]),
             aj_train=a["n_train"], aj_test=a["n_test"], aj_buggy_train=a["buggy_train"],
             aj_buggy_test=a["buggy_test"], aj_best=FAM[a["best"]], aj_best_val=max(a["val_auc"].values()),
             aj_n_within=len(a["within"]))
    rows = []
    for mth in order:
        v = a["pooled"][mth]
        wv = {k: pm(a["within"], mth, k) for k in ("auc", "popt")}
        for k in ("auc", "popt", "recall@20%effort", "pci@20%"):
            N[f"aj_pooled_{M[mth]}_{k}"] = v[k]
        for k in ("auc", "popt"):
            N[f"aj_within_{M[mth]}_{k}"] = wv[k]
        rows.append([M[mth], cell(v["auc"]), cell(v["popt"]), cell(v["recall@20%effort"]), cell(v["pci@20%"]),
                     cell(wv["auc"]), cell(wv["popt"])])
    T["apachejit"] = table(["Method", "AUC (pooled)", "Popt", "R@20%E", "PCI@20%", "AUC (within)",
                            "Popt (within)"], rows)
    for t in a["tests_within"]:
        N[f"aj_within_{M[t['method']]}_{t['metric']}_holm"] = t["holm"]
        N[f"aj_within_{M[t['method']]}_{t['metric']}_d"] = t["delta"]

    # --- Amaliy model (kalibrlash)
    dm = d["metrics"][d["best"]]
    N.update(dep_model=FAM[d["best"]], dep_auc=dm["auc"]["mean"], dep_popt=dm["popt"]["mean"],
             dep_r20=dm["recall@20%effort"]["mean"], dep_ece_raw=d["calibration"]["test_ece_raw"],
             dep_ece_cal=d["calibration"]["test_ece_cal"], dep_brier_raw=d["calibration"]["test_brier_raw"],
             dep_brier_cal=d["calibration"]["test_brier_cal"],
             dep_small_popt=d["baseline_smallest_first"]["popt"], dep_small_r20=d["baseline_smallest_first"]["recall@20%effort"])

    # --- Shablonni to'ldirish
    src = open("PAPER.template.md", encoding="utf-8").read()
    missing = []

    def sub(mo):
        s = mo.group(1).strip()
        if s.startswith("T:"):
            if s[2:] not in T:
                missing.append(s)
                return mo.group(0)
            return T[s[2:]]
        name, _, f = s.partition("|")
        if name not in N:
            missing.append(name)
            return mo.group(0)
        return fmt(N[name], f or ".3f")

    out = re.sub(r"\{\{([^}]+)\}\}", sub, src)
    if missing:
        sys.exit("Noma'lum nomlar: " + ", ".join(dict.fromkeys(missing)))
    open("PAPER.md", "w", encoding="utf-8").write(out)
    with open("logs/paper_numbers.json", "w", encoding="utf-8") as f:
        json.dump(N, f, indent=1, ensure_ascii=False, default=float)
    print(f"PAPER.md: {len(out.splitlines())} qator; {len(N)} ta son, {len(T)} ta jadval -> logs/paper_numbers.json")


if __name__ == "__main__":
    main()
