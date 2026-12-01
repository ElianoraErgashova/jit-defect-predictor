#!/usr/bin/env python3
"""Modul (fayl / katalog) darajasida baholash: JIT model commit xavflarini modul bo'yicha
jamlash xatoli modullarni qanchalik to'g'ri topadi va oddiy bazaviy usullardan yaxshimi?

Bo'lish train.py bilan bir xil (har loyiha: oxirgi 90 kun tashlanadi, 80% o'qitish, 20% test).
Modellar o'qitish qismida o'qitiladi va test commit'larini baholaydi. Modul to'plami: test davrida
kamida bitta test commit'i tekkan fayllar (yoki ularning kataloglari).

Modul baholari:
  jit_sum  = sum(p)   (app/predict.py dagi "kutilayotgan xatoli o'zgarishlar")
  jit_mean = mean(p),  jit_max = max(p)
  base_changes = test davridagi o'zgarishlar soni, base_churn = qo'shilgan+o'chirilgan qatorlar,
  base_loc = test davri oxiridagi hajm (qator)
Haqiqat:
  G1: test davrida modulga kamida bitta buggy=1 commit tekkan (JIT belgilarining jamlanmasi)
  G2: test davridan keyingi 90 kunda modulga tuzatish (fix=1) commit'i tekkan ("kelajakdagi nuqson")
Metrikalar: AUC (G binar), Spearman (baho va soni), Recall@20%LOC va Popt (effort = modul hajmi).

    python module_eval.py data/*.csv --repos repos --seeds 10 -o model
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import roc_auc_score

import jitdp
from experiments import cliffs_delta, magnitude
from train import F, models, temporal_split

SCORES = ["jit_sum", "jit_mean", "jit_max", "base_changes", "base_churn", "base_loc"]
MMETRICS = ["auc", "spearman", "recall@20%loc", "popt"]


def file_history(repo):
    """{hash: [(qo'shilgan, o'chirilgan, yo'l)]} faqat kod fayllari, va vaqtlar."""
    ch, t = {}, {}
    for h, _, tm, _, changes in jitdp.iter_commits(repo):
        ch[h] = [(a, d, p) for a, d, p in changes if jitdp.is_code(p)]
        t[h] = tm
    return ch, t


def module_table(proj_df, test_p, probs, ch, times, level, horizon_days):
    """Bitta loyiha va bitta ehtimollar vektori uchun modul jadvali."""
    key = (lambda p: os.path.dirname(p) or ".") if level == "dir" else (lambda p: p)
    t_end = test_p["time"].max()
    # hajm: test davri oxirigacha barcha commit'lar bo'yicha
    size = defaultdict(int)
    for h in sorted(ch, key=lambda x: times[x]):
        if times[h] > t_end:
            break
        for a, d, p in ch[h]:
            size[p] = max(0, size[p] + a - d)
    agg = defaultdict(lambda: {"p": [], "churn": 0, "buggy": 0})
    for (h, b), pr in zip(test_p[["hash", "buggy"]].itertuples(index=False), probs):
        for k in {key(p) for _, _, p in ch.get(h, [])}:
            agg[k]["p"].append(pr)
            agg[k]["buggy"] += int(b)
        for a, d, p in ch.get(h, []):
            agg[key(p)]["churn"] += a + d
    # G2: keyingi horizon_days ichidagi tuzatish commit'lari
    fut = proj_df[(proj_df["time"] > t_end) & (proj_df["time"] <= t_end + horizon_days * 86400)
                  & (proj_df["fix"] == 1)]
    future = defaultdict(int)
    for h in fut["hash"]:
        for k in {key(p) for _, _, p in ch.get(h, [])}:
            future[k] += 1
    loc = defaultdict(int)
    for p, s in size.items():
        loc[key(p)] += s
    rows = []
    for k, v in agg.items():
        rows.append({"module": k, "jit_sum": sum(v["p"]), "jit_mean": float(np.mean(v["p"])),
                     "jit_max": max(v["p"]), "base_changes": len(v["p"]), "base_churn": v["churn"],
                     "base_loc": loc[k], "g1": v["buggy"], "g2": future[k]})
    return pd.DataFrame(rows)


def metrics(tab, score, g):
    y = (tab[g] > 0).astype(int).to_numpy()
    s = tab[score].to_numpy(dtype=float)
    out = {"n_modules": len(tab), "positive": int(y.sum())}
    if 0 < y.sum() < len(y):
        out["auc"] = float(roc_auc_score(y, s))
        r20, popt = jitdp.effort_metrics(y, s, tab["base_loc"].clip(lower=1).to_numpy())
        out["recall@20%loc"], out["popt"] = r20, popt
    else:
        out["auc"] = out["recall@20%loc"] = out["popt"] = float("nan")
    out["spearman"] = float(spearmanr(s, tab[g]).statistic) if tab[g].nunique() > 1 else float("nan")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--repos", default="repos")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--horizon", type=int, default=90, help="G2 uchun test davridan keyingi kunlar")
    ap.add_argument("-o", "--out", default="model")
    args = ap.parse_args()

    df = pd.concat([pd.read_csv(p) for p in args.csv], ignore_index=True)
    train, test = temporal_split(df, 0.8, 90)
    fit, _ = temporal_split(train, 0.8, 0)
    hist = {p: file_history(os.path.join(args.repos, p)) for p in sorted(df["project"].unique())}
    print("tarix o'qildi", file=sys.stderr)

    # (seed, model) -> test ehtimollari
    preds = {}
    for seed in range(args.seeds):
        for name, m in models(seed).items():
            m.fit(train[F], train["buggy"])
            preds[(seed, name)] = m.predict_proba(test[F])[:, 1]
        print(f"seed {seed}", file=sys.stderr)
    model_names = list(models(0))

    res = {}
    for level in ("file", "dir"):
        res[level] = {}
        for proj, (ch, times) in hist.items():
            mask = (test["project"] == proj).to_numpy()
            tp = test[mask]
            pdf = df[df["project"] == proj]
            r = {"jit": {}, "base": {}}
            for (seed, name), pr in preds.items():
                tab = module_table(pdf, tp, pr[mask], ch, times, level, args.horizon)
                for sc in ("jit_sum", "jit_mean", "jit_max"):
                    for g in ("g1", "g2"):
                        r["jit"].setdefault(name, {}).setdefault(sc, {}).setdefault(g, []).append(metrics(tab, sc, g))
                if (seed, name) == (0, model_names[0]):  # bazaviy baholar modelga bog'liq emas
                    for sc in ("base_changes", "base_churn", "base_loc"):
                        r["base"][sc] = {g: metrics(tab, sc, g) for g in ("g1", "g2")}
                    r["n_modules"] = len(tab)
                    r["g1_pos"] = int((tab.g1 > 0).sum())
                    r["g2_pos"] = int((tab.g2 > 0).sum())
            res[level][proj] = r
            print(f"[{level}] {proj}: {r['n_modules']} modul, G1+ {r['g1_pos']}, G2+ {r['g2_pos']}", file=sys.stderr)

    # jamlash: har bir (daraja, baho, model, G, metrika) uchun loyihalar bo'yicha o'rtacha (seed o'rtachasi)
    def proj_means(level, getter, g, k):
        return [getter(res[level][p])[g][k] if isinstance(getter(res[level][p])[g], dict)
                else float(np.nanmean([x[k] for x in getter(res[level][p])[g]])) for p in hist]

    summary, lines = {}, []
    for level in ("file", "dir"):
        summary[level] = {}
        for g in ("g1", "g2"):
            title = {"g1": "G1: test davridagi xato kirituvchi o'zgarishlar",
                     "g2": f"G2: keyingi {args.horizon} kundagi tuzatishlar"}[g]
            lines += [f"\n### {('Fayl' if level == 'file' else 'Katalog')} darajasi, {title}",
                      "Har bir loyiha uchun 10 seed o'rtachasi; oxirgi ustunda 4 loyiha o'rtachasi.", "",
                      "| Baho | Model | " + " | ".join(f"{p} AUC" for p in hist) + " | O'rt. AUC | O'rt. Spearman | O'rt. R@20%LOC | O'rt. Popt |",
                      "|" + " --- |" * (len(hist) + 6)]
            rows = []
            for sc in ("jit_sum", "jit_mean", "jit_max"):
                for name in model_names:
                    vals = {k: proj_means(level, lambda r: r["jit"][name][sc], g, k) for k in MMETRICS}
                    rows.append((sc, name, vals))
            for sc in ("base_changes", "base_churn", "base_loc"):
                vals = {k: proj_means(level, lambda r: r["base"][sc], g, k) for k in MMETRICS}
                rows.append((sc, "–", vals))
            for sc, name, vals in rows:
                summary[level].setdefault(g, {}).setdefault(sc, {})[name] = vals
                lines.append(f"| {sc} | {name} | " + " | ".join(f"{v:.3f}" for v in vals["auc"]) +
                             f" | {np.nanmean(vals['auc']):.3f} | {np.nanmean(vals['spearman']):.3f} | "
                             f"{np.nanmean(vals['recall@20%loc']):.3f} | {np.nanmean(vals['popt']):.3f} |")
            lines.append("")
            lines.append("| Loyiha | Modullar | G+ |")
            lines.append("| --- | --- | --- |")
            for p in hist:
                lines.append(f"| {p} | {res[level][p]['n_modules']} | {res[level][p][g + '_pos']} |")

    # Asosiy savol: jit_sum (har model) eng yaxshi bazaviy usuldan (base_changes) yaxshimi? Loyiha darajasi n=4
    tests = {}
    for level in ("file", "dir"):
        for g in ("g1", "g2"):
            for name in model_names:
                for sc in ("jit_sum", "jit_mean"):
                    for k in ("auc", "popt"):
                        a = np.array(summary[level][g][sc][name][k]); b = np.array(summary[level][g]["base_changes"]["–"][k])
                        ok = ~(np.isnan(a) | np.isnan(b))
                        p = float(wilcoxon(a[ok], b[ok]).pvalue) if ok.sum() > 1 and not np.allclose(a[ok], b[ok]) else float("nan")
                        d = float(cliffs_delta(a[ok], b[ok]))
                        tests[f"{level}|{g}|{name}|{sc}|{k}"] = {"jit": float(np.mean(a[ok])), "base_changes": float(np.mean(b[ok])),
                                                                "p": p, "delta": d, "magnitude": magnitude(d), "n": int(ok.sum())}
    lines += ["\n### JIT jamlash vs base_changes (loyiha darajasi, n=4, Wilcoxon; δ>0: JIT yaxshi)",
              "| Daraja | G | Model | Baho | Metrika | JIT | base_changes | p | Cliff's δ |", "|" + " --- |" * 9]
    for key, s in tests.items():
        level, g, name, sc, k = key.split("|")
        lines.append(f"| {level} | {g} | {name} | {sc} | {k} | {s['jit']:.3f} | {s['base_changes']:.3f} | {s['p']:.3g} | {s['delta']:+.3f} |")

    json.dump({"per_project": res, "summary": summary, "tests": tests, "horizon_days": args.horizon},
              open(os.path.join(args.out, "module_eval.json"), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False, default=float)
    open(os.path.join(args.out, "module_eval.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
