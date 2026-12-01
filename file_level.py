#!/usr/bin/env python3
"""Fayl darajasidagi (klassik) nuqson bashorati va uni JIT jamlash hamda bazaviy usullar bilan
solishtirish.

Savol: "keyingi 90 kunda bu faylga tuzatish (fix=1) commit'i tegadimi?" (module_eval.py dagi G2).

Test: har bir loyiha uchun T2 = JIT test davrining oxiri (module_eval.py bilan bir xil); fayllar to'plami
ham bir xil - test davrida kamida bitta test commit'i tekkan fayllar.
O'qitish: T2 dan oldingi snapshot'lar, har 90 kunda: T = T2-90-k*90 (belgi oynasi (T, T+90] <= T2,
ya'ni kelajak ma'lumoti o'qitishga kirmaydi). Snapshot to'plami: oxirgi 365 kunda o'zgargan va mavjud
fayllar. Oxirgi 4 snapshot validatsiya (model tanlovi), keyin barcha o'qitish snapshot'larida qayta o'qitiladi.

Xususiyatlar (faqat T vaqtigacha bo'lgan ma'lumot):
  F1 (process): loc, age, n_all, n_365, n_90, churn_365, churn_90, authors_all, authors_365,
                fixes_all, fixes_365, days_last
  F2 = F1 + kod (faylning T dagi versiyasi, lizard): f_ccn_sum, f_ccn_max, f_ccn_avg, f_nfunc, f_params_avg
  F3 = F2 + JIT (o'qitish qismida o'qitilgan LR JIT modeli ehtimollari): jit_sum_365, jit_max_365,
                jit_mean_365, jit_sum_90

    python file_level.py data/*.csv --repos repos --seeds 10 -o model
"""
import os

# Windows'da Pool ishchilari bu faylni qayta import qiladi; har biri numpy/OpenBLAS'ni barcha yadrolar
# uchun buferlar bilan yuklasa, xotira tugaydi ("OpenBLAS error: Memory allocation failed") va pool qotadi.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
import bisect  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import roc_auc_score

import jitdp
from code_metrics import ZERO, analyze, raw_changes, read_blobs
from experiments import cliffs_delta, magnitude
from train import F, models, temporal_split

DAY = 86400
H, STEP, WIN = 90, 90, 365
PROC = ["loc", "age", "n_all", "n_365", "n_90", "churn_365", "churn_90", "authors_all", "authors_365",
        "fixes_all", "fixes_365", "days_last"]
CODE = ["f_ccn_sum", "f_ccn_max", "f_ccn_avg", "f_nfunc", "f_params_avg"]
JIT = ["jit_sum_365", "jit_max_365", "jit_mean_365", "jit_sum_90"]
SETS = {"F1_process": PROC, "F2_process_code": PROC + CODE, "F3_process_code_jit": PROC + CODE + JIT}
MET = ["auc", "spearman", "recall@20%loc", "popt"]


def file_events(repo, fix_of, prob_of):
    """{fayl: ro'yxat[(vaqt, hash, muallif, a, d, yangi_blob, fix, p)]} eskidan yangiga."""
    blobs = {}
    for h, lst in raw_changes(repo).items():
        for old, new, path in lst:
            blobs[(h, path)] = new
    ev = defaultdict(list)
    for h, author, t, _, changes in jitdp.iter_commits(repo):
        for a, d, p in changes:
            if jitdp.is_code(p):
                ev[p].append((t, h, author, a, d, blobs.get((h, p), ZERO), fix_of.get(h, 0),
                              prob_of.get(h, np.nan)))
    return ev


class FileState:
    """Bitta faylning hodisalari bo'yicha T vaqtdagi xususiyatlarni tez hisoblash."""

    def __init__(self, events):
        self.e = events
        self.t = [x[0] for x in events]
        size, s = [], 0
        for x in events:
            s = max(0, s + x[3] - x[4])
            size.append(s)
        self.size = size
        self.churn = np.cumsum([x[3] + x[4] for x in events])
        self.fix = np.cumsum([x[6] for x in events])

    def k(self, T):
        return bisect.bisect_right(self.t, T)

    def blob(self, T):
        k = self.k(T)
        return self.e[k - 1][5] if k else ZERO

    def features(self, T):
        k = self.k(T)
        if k == 0:
            return None
        k365, k90 = self.k(T - WIN * DAY), self.k(T - 90 * DAY)
        win = self.e[k365:k]
        p365 = [x[7] for x in win if not np.isnan(x[7])]
        p90 = [x[7] for x in self.e[k90:k] if not np.isnan(x[7])]
        csum = lambda arr, a, b: float(arr[b - 1] - (arr[a - 1] if a else 0)) if b > a else 0.0
        return {
            "loc": self.size[k - 1], "age": (T - self.t[0]) / DAY, "n_all": k, "n_365": k - k365,
            "n_90": k - k90, "churn_365": csum(self.churn, k365, k), "churn_90": csum(self.churn, k90, k),
            "authors_all": len({x[2] for x in self.e[:k]}), "authors_365": len({x[2] for x in win}),
            "fixes_all": float(self.fix[k - 1]), "fixes_365": csum(self.fix, k365, k),
            "days_last": (T - self.t[k - 1]) / DAY,
            "jit_sum_365": float(np.sum(p365)) if p365 else 0.0,
            "jit_max_365": float(np.max(p365)) if p365 else 0.0,
            "jit_mean_365": float(np.mean(p365)) if p365 else 0.0,
            "jit_sum_90": float(np.sum(p90)) if p90 else 0.0,
        }

    def label(self, T):
        a, b = self.k(T), self.k(T + H * DAY)
        return int(any(x[6] for x in self.e[a:b])), int(sum(x[6] for x in self.e[a:b]))

    def touched(self, t0, t1):
        return self.k(t1) > self.k(t0)


def eval_scores(y, cnt, score, loc):
    out = {"auc": float("nan"), "recall@20%loc": float("nan"), "popt": float("nan")}
    if 0 < y.sum() < len(y):
        out["auc"] = float(roc_auc_score(y, score))
        out["recall@20%loc"], out["popt"] = jitdp.effort_metrics(y, score, np.clip(loc, 1, None))
    out["spearman"] = float(spearmanr(score, cnt).statistic) if len(set(cnt)) > 1 else float("nan")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--repos", default="repos")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("-o", "--out", default="model")
    args = ap.parse_args()
    if os.environ.get("FL_DEBUG"):  # qotib qolsa, har N soniyada stack'ni chiqaradi
        import faulthandler
        faulthandler.dump_traceback_later(int(os.environ["FL_DEBUG"]), repeat=True)

    df = pd.concat([pd.read_csv(p) for p in args.csv], ignore_index=True)
    train, test = temporal_split(df, 0.8, 90)
    # JIT LR: train.py bilan bir xil o'qitish qismida (o'qitish snapshot'lari uchun in-sample, LR past
    # dispersiyali bo'lgani uchun bu siljish kichik; cheklov sifatida yoziladi)
    jit = models(0)["Logistik regressiya"].fit(train[F], train["buggy"])
    df["p_jit"] = jit.predict_proba(df[F])[:, 1]

    rows_train, rows_test, base_test = [], [], []
    for proj in sorted(df["project"].unique()):
        pdf = df[df["project"] == proj]
        tp = test[test["project"] == proj]
        T2 = tp["time"].max()
        ev = file_events(os.path.join(args.repos, proj), dict(zip(pdf.hash, pdf.fix)), dict(zip(pdf.hash, pdf.p_jit)))
        states = {p: FileState(e) for p, e in ev.items()}
        t_first = min(s.t[0] for s in states.values())
        snaps = []
        T = T2 - H * DAY
        while T >= t_first + WIN * DAY:
            snaps.append(T)
            T -= STEP * DAY
        # kod metrikalari kerak bo'lgan bloblar
        need = {}
        univ = {}
        for i, T in enumerate(snaps):
            univ[T] = [p for p, s in states.items() if s.touched(T - WIN * DAY, T) and s.blob(T) != ZERO]
            for p in univ[T]:
                need.setdefault(states[p].blob(T), p)
        # test to'plami: module_eval.py bilan bir xil (test commit'lari tekkan fayllar)
        test_hashes = set(tp["hash"])
        tchanges = defaultdict(int)
        for p, s in states.items():
            for x in s.e:
                if x[1] in test_hashes:
                    tchanges[p] += 1
        jit_sum_test = defaultdict(float)
        p_of = dict(zip(pdf.hash, pdf.p_jit))
        for p, s in states.items():
            for h in {x[1] for x in s.e if x[1] in test_hashes}:
                jit_sum_test[p] += p_of[h]
        for p in tchanges:
            b = states[p].blob(T2)
            if b != ZERO:
                need.setdefault(b, p)
        items = list(need.items())
        metrics = {}
        with Pool(args.jobs) as pool:
            for i in range(0, len(items), 1500):
                metrics.update(pool.map(analyze, read_blobs(os.path.join(args.repos, proj), items[i:i + 1500]), chunksize=20))

        def code_feats(b):
            c = metrics.get(b, (0, 0, 0, 0, 0)) if b != ZERO else (0, 0, 0, 0, 0)
            return {"f_ccn_sum": c[0], "f_ccn_max": c[1], "f_ccn_avg": c[0] / c[2] if c[2] else 0.0,
                    "f_nfunc": c[2], "f_params_avg": c[4] / c[2] if c[2] else 0.0}

        for i, T in enumerate(snaps):
            for p in univ[T]:
                s = states[p]
                y, cnt = s.label(T)
                rows_train.append({"project": proj, "snap": i, "T": T, "file": p, **s.features(T),
                                   **code_feats(s.blob(T)), "y": y, "cnt": cnt})
        for p in tchanges:
            s = states[p]
            y, cnt = s.label(T2)
            f = s.features(T2)
            rows_test.append({"project": proj, "file": p, **f, **code_feats(s.blob(T2)), "y": y, "cnt": cnt,
                              "base_changes": tchanges[p], "jit_sum": jit_sum_test[p]})
        print(f"{proj}: {len(snaps)} snapshot, o'qitish qatorlari {sum(len(univ[T]) for T in snaps)}, "
              f"test fayllari {len(tchanges)} (y=1: {sum(r['y'] for r in rows_test if r['project'] == proj)})",
              file=sys.stderr)

    tr = pd.DataFrame(rows_train)
    te = pd.DataFrame(rows_test)
    # validatsiya: har loyihaning oxirgi 4 snapshot'i (snap 0..3 = T2 ga eng yaqin)
    val_mask = tr["snap"] <= 3
    fit, val = tr[~val_mask], tr[val_mask]
    print(f"o'qitish {len(tr)} (fit {len(fit)}, val {len(val)}), y=1 ulushi {tr.y.mean():.3f}; test {len(te)}",
          file=sys.stderr)

    res = {"n": {"train": len(tr), "fit": len(fit), "val": len(val), "test": len(te),
                 "train_pos": float(tr.y.mean()), "test_pos": float(te.y.mean())},
           "per_project_test": {p: {"files": int((te.project == p).sum()), "pos": int(te[te.project == p].y.sum())}
                                for p in sorted(te.project.unique())},
           "models": {}, "baselines": {}}
    for sname, feats in SETS.items():
        res["models"][sname] = {}
        for seed in range(args.seeds):
            for name, m in models(seed, signed=True).items():
                m.fit(fit[feats], fit["y"])
                vauc = float(roc_auc_score(val["y"], m.predict_proba(val[feats])[:, 1]))
                m.fit(tr[feats], tr["y"])
                pr = m.predict_proba(te[feats])[:, 1]
                per = {}
                for p, g in te.assign(pr=pr).groupby("project"):
                    per[p] = eval_scores(g.y.to_numpy(), g.cnt.to_numpy(), g.pr.to_numpy(), g["loc"].to_numpy())
                res["models"][sname].setdefault(name, []).append({"val_auc": vauc, "per_project": per})
        print(f"[{sname}] tayyor", file=sys.stderr)
    for b in ("base_loc", "base_changes", "base_prior_fixes", "jit_sum"):
        col = {"base_loc": "loc", "base_prior_fixes": "fixes_all"}.get(b, b)
        res["baselines"][b] = {p: eval_scores(g.y.to_numpy(), g.cnt.to_numpy(), g[col].to_numpy(dtype=float),
                                              g["loc"].to_numpy()) for p, g in te.groupby("project")}

    projects = sorted(te.project.unique())

    def model_proj(sname, name, k):  # loyiha bo'yicha seed o'rtachasi
        return [float(np.nanmean([r["per_project"][p][k] for r in res["models"][sname][name]])) for p in projects]

    sel = {s: max(res["models"][s], key=lambda n: np.mean([r["val_auc"] for r in res["models"][s][n]]))
           for s in SETS}
    res["selected"] = sel
    lines = [f"O'qitish: {len(tr)} fayl-snapshot (y=1 {tr.y.mean() * 100:.1f}%), test: {len(te)} fayl "
             f"(y=1 {te.y.mean() * 100:.1f}%). Validatsiya AUC bo'yicha tanlangan: "
             + ", ".join(f"{s} = {n}" for s, n in sel.items()), "",
             "| Usul | Model | " + " | ".join(f"{p} AUC" for p in projects) + " | O'rt. AUC | O'rt. Spearman | O'rt. R@20%LOC | O'rt. Popt | val AUC |",
             "|" + " --- |" * (len(projects) + 7)]
    summary = {}
    for sname in SETS:
        for name in res["models"][sname]:
            v = {k: model_proj(sname, name, k) for k in MET}
            summary[f"{sname}|{name}"] = v
            vauc = np.mean([r["val_auc"] for r in res["models"][sname][name]])
            mark = " *" if sel[sname] == name else ""
            lines.append(f"| {sname} | {name}{mark} | " + " | ".join(f"{x:.3f}" for x in v["auc"]) +
                         f" | {np.nanmean(v['auc']):.3f} | {np.nanmean(v['spearman']):.3f} | "
                         f"{np.nanmean(v['recall@20%loc']):.3f} | {np.nanmean(v['popt']):.3f} | {vauc:.3f} |")
    for b in res["baselines"]:
        v = {k: [res["baselines"][b][p][k] for p in projects] for k in MET}
        summary[f"{b}|–"] = v
        lines.append(f"| {b} | – | " + " | ".join(f"{x:.3f}" for x in v["auc"]) +
                     f" | {np.nanmean(v['auc']):.3f} | {np.nanmean(v['spearman']):.3f} | "
                     f"{np.nanmean(v['recall@20%loc']):.3f} | {np.nanmean(v['popt']):.3f} | – |")
    lines.append("\n\\* validatsiya AUC bo'yicha tanlangan model (har bir xususiyat to'plami uchun).")

    # loyiha darajasidagi testlar (n=4): tanlangan modellar vs base_loc va jit_sum
    tests = {}
    lines += ["\n| Taqqoslash | Metrika | Model | Bazaviy | p (Wilcoxon, n=4) | Cliff's δ |", "|" + " --- |" * 6]
    for sname in SETS:
        for base in ("base_loc", "jit_sum", "base_prior_fixes"):
            for k in ("auc", "popt"):
                a = np.array(summary[f"{sname}|{sel[sname]}"][k]); b = np.array(summary[f"{base}|–"][k])
                ok = ~(np.isnan(a) | np.isnan(b))
                p = float(wilcoxon(a[ok], b[ok]).pvalue) if ok.sum() > 1 and not np.allclose(a[ok], b[ok]) else float("nan")
                d = float(cliffs_delta(a[ok], b[ok]))
                tests[f"{sname}|{base}|{k}"] = {"model": float(a[ok].mean()), "base": float(b[ok].mean()), "p": p,
                                                "delta": d, "magnitude": magnitude(d)}
                lines.append(f"| {sname} ({sel[sname]}) vs {base} | {k} | {a[ok].mean():.3f} | {b[ok].mean():.3f} | {p:.3g} | {d:+.3f} |")
    res["summary"], res["tests"] = summary, tests
    lines += ["\n| Loyiha | Test fayllari | y=1 |", "| --- | --- | --- |"]
    lines += [f"| {p} | {v['files']} | {v['pos']} |" for p, v in res["per_project_test"].items()]
    json.dump(res, open(os.path.join(args.out, "file_level.json"), "w", encoding="utf-8"), indent=1,
              ensure_ascii=False, default=float)
    open(os.path.join(args.out, "file_level.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
