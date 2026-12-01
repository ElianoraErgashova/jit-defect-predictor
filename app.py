"""Hugging Face Space: ochiq Git-repozitoriyning oxirgi commit'lari va modullarini baholaydi.

Interfeys ikki tilli (o'zbekcha / English). Tahlil natijasi tilga bog'liq bo'lmagan holda
gr.State'da saqlanadi; til almashtirilganda barcha matn, jadval va grafiklar qayta chiziladi,
repozitoriy qayta yuklanmaydi. Boshlang'ich tilni URL bilan ham berish mumkin: ?lang=en.
"""
import datetime as dt
import json
import os
import re
import subprocess
import tempfile

import gradio as gr
import joblib
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

import jitdp
from predict import explain, order, reasons, score

MODEL_REPO = os.environ.get("MODEL_REPO", "")  # masalan: username/jit-defect-predictor
URL_RE = re.compile(r"^https://(github\.com|gitlab\.com)/[\w.\-]+/[\w.\-]+?(\.git)?/?$")

RED, BLUE = "#ec4647", "#257de0"  # xavfli / xavfsiz; xavfni oshiradi / kamaytiradi
MODEL_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
LANGS = [("O'zbekcha", "uz"), ("English", "en")]

# Til almashganda grafiklar bir lahzaga bo'shatiladi (switch() izohiga qarang). Shu paytda bloklar
# qisqarib, sahifa balandligi o'zgarar, scroll yo'qolib-paydo bo'lib, interfeys "sakrardi".
# Yechim: almashishdan oldin har bir grafik blokining joriy balandligi qotiriladi (LOCK_JS),
# ma'lumot qayta chizilgach qo'yib yuboriladi (RELEASE_JS); scroll uchun joy doim ajratilgan (CSS).
PLOT_CLS = ["jit-plot"]
CSS = "html { scrollbar-gutter: stable; overflow-y: scroll; }"
LOCK_JS = """() => { document.querySelectorAll('.jit-plot').forEach(e => {
    if (e.offsetHeight) e.style.minHeight = e.offsetHeight + 'px'; }); }"""
RELEASE_JS = """() => { setTimeout(() => document.querySelectorAll('.jit-plot')
    .forEach(e => { e.style.minHeight = ''; }), 1500); }"""


def _fetch(name, local):
    return hf_hub_download(MODEL_REPO, name) if MODEL_REPO else local


BUNDLE = joblib.load(_fetch("model.joblib", "model_deploy_issue/model.joblib"))
try:
    METRICS = json.load(open(_fetch("metrics.json", "model_deploy_issue/metrics.json"), encoding="utf-8"))
except Exception:  # metrics.json bo'lmasa "Model sifati" bo'limi bo'sh qoladi
    METRICS = None

# ---------- matnlar ----------
# Ustun nomlari grafik maydonlari sifatida ham ishlatiladi (Vega-Lite), shuning uchun ularda oddiy
# apostrof (') o'rniga o'zbek lotin yozuvidagi ʻ (U+02BB) va ʼ (U+02BC) belgilari qo'llangan.

T = {
    "uz": {
        "header": "# Dasturiy nuqsonlarni bashorat qilish\n"
                  "Git tarixi asosida xatolik ehtimoli yuqori commit va modullarni ko'rsatadi. "
                  "Natija ehtimoliy baho, xato borligining isboti emas.",
        "lang": "Til / Language",
        "url": "Ochiq repozitoriy manzili",
        "last": "Oxirgi commit'lar soni",
        "btn": "Tahlil qilish",
        "tab_charts": "Grafiklar", "tab_explain": "Commit izohi", "tab_commits": "Commit'lar",
        "tab_files": "Fayllar", "tab_dirs": "Kataloglar", "tab_quality": "Model sifati",
        "err_url": "Faqat https://github.com/... yoki https://gitlab.com/... ko'rinishidagi ochiq repozitoriy",
        "err_clone": "Repozitoriyni yuklab bo'lmadi (yopiq, juda katta yoki manzil xato)",
        "err_empty": "Kod o'zgartirgan commit topilmadi",
        "summary": "**{n}** ta commit baholandi, ulardan **{risky}** tasi xavfli (chegara {thr:.2f}). "
                   "O'rtacha xavf: **{mean:.3f}**",
        "summary_cal": ", ya'ni bu commit'lar orasida taxminan **{exp:.0f}** ta xato kirituvchi commit "
                       "kutiladi (xavf kalibrlangan ehtimollik)",
        "charts_note": "Nuqtalar va ustunlar ustiga sichqonchani olib borsangiz, aniq qiymatlar chiqadi. "
                       "SHAP grafigidagi hissa: shu omil model bahosini o'rtacha qanchalik siljitgani "
                       "(kalibrlashdan oldingi shkalada), shu repozitoriyning tahlil qilingan commit'lari bo'yicha.",
        "explain_note": "Commit tanlang: har bir omil uning xavfini qanchaga oshirgan (qizil) yoki "
                        "kamaytirgan (ko'k). Tooltip'da commit'dagi qiymat va o'qitish ma'lumotidagi "
                        "odatiy (median) qiymat ko'rsatiladi.",
        "rank_density": "**Tartib:** jadval *xavf / o'zgargan qatorlar* (\"100 qatorga xavf\") bo'yicha: avval "
                        "kichik, lekin xavfli commit'lar. Ularni ko'rib chiqish arzon, shuning uchun bir xil "
                        "vaqtda ko'proq xato topiladi (validatsiyada tanlangan). **navbat** - ko'rib chiqish tartibi.",
        "rank_risk": "**Tartib:** jadval xavf bo'yicha saralangan. **navbat** - ko'rib chiqish tartibi.",
        "reason_note": "**xavfni oshirgan omillar**: ↑ qiymat odatdagidan yuqori, ↓ past; qavs ichida "
                       "o'qitish ma'lumotidagi odatiy (median) qiymat. Masalan, \"muallif tajribasi ↓ 3 "
                       "(odatda 120)\" - muallifning tajribasi kamligi xavfni oshirgan.",
        "files_note": "**o'rtacha xavf**: faylga tekkan o'zgarishlar qanchalik xavfli. "
                      "**xavflar yig'indisi**: o'zgarishlar soniga ham bog'liq, shuning uchun u asosan "
                      "eng faol fayllarni ko'rsatadi. Jadval yig'indi bo'yicha saralangan.",
        "dirs_note": "Kataloglar ham fayllar kabi xavflar yig'indisi bo'yicha saralangan.",
        "risky": "xavfli (chegaradan yuqori)", "safe": "chegaradan past",
        "up": "xavfni oshiradi", "down": "xavfni kamaytiradi", "yes": "ha",
        "pick": "Commit", "pick_item": "{h}  (xavf {p:.2f})",
        "p_time": "Commit'lar xavfi vaqt bo'yicha", "p_time_y": "xato kiritish ehtimoli",
        "p_hist": "Xavf taqsimoti", "p_hist_x": "xavf oralig'i", "p_hist_y": "commit'lar soni",
        "p_files": "Eng xavfli 15 fayl (xavflar yig'indisi)",
        "p_glob": "Qaysi omillar bashoratga ko'proq ta'sir qildi (SHAP)",
        "p_commit_y": "hissa (SHAP)",
        "c": {"date": "sana", "risk": "xavf", "status": "holat", "commit": "commit", "added": "+qator",
              "deleted": "-qator", "files": "fayllar", "bin": "oraliq", "count": "soni", "file": "fayl",
              "dir": "katalog", "sum": "xavflar yigʻindisi", "mean": "oʻrtacha xavf",
              "changes": "oʻzgarishlar", "path": "yoʻl", "factor": "omil", "mean_contrib": "oʻrtacha hissa",
              "contrib": "hissa", "effect": "taʼsir", "value": "qiymat", "typical": "odatda",
              "rank": "navbat", "risk100": "100 qatorga xavf", "risky": "xavfli",
              "why": "xavfni oshirgan omillar", "auc_drop": "AUC pasayishi", "model": "model", "std": "std",
              "n": "n", "pred": "bashorat", "actual": "haqiqiy"},
        "q_missing": "metrics.json topilmadi.",
        "q_intro": "Bu natijalar repozitoriyingizga emas, modelning o'zi qanchalik ishonchli ekaniga tegishli. "
                   "O'qitish: {projects} ochiq loyihalari, vaqt bo'yicha bo'lish (o'qitish {n_train} ta, test "
                   "{n_test} ta commit, testda xatoli ulushi {share:.1%}), {seeds} ta seed o'rtachasi. "
                   "Model validatsiya AUC bo'yicha tanlangan: **{best}**. AUC 0.5 tasodifiy taxminga teng.",
        "q_cal": "**Kalibrlash.** \"xavf\" validatsiya qismida Platt usuli bilan kalibrlangan. Testda "
                 "o'rtacha bashorat {mc:.3f}, haqiqiy xatoli ulush {bs:.3f} (kalibrlashsiz o'rtacha bashorat "
                 "{mr:.3f} edi). Brier: {br:.3f} → {bc:.3f}, ECE: {er:.3f} → {ec:.3f} (ikkalasi ham kichik = "
                 "yaxshi). Quyidagi jadval: har bir xavf oralig'ida bashorat qilingan va haqiqiy xatoli ulush.",
        "q_base": "**Taqqoslash uchun:** o'qitishsiz oddiy usul \"eng kichik commit birinchi\" shu testda "
                  "Recall@20%Effort {r:.3f}, Popt {p:.3f} beradi. Model foydasi shu qiymatlardan qanchalik "
                  "yuqoriligi bilan o'lchanadi.",
        "selected": " (tanlangan)",
        "q_imp": "Permutation importance ({best}, test): omil aralashtirilganda AUC qanchaga tushadi",
        "models": {},
    },
    "en": {
        "header": "# Software defect prediction\n"
                  "Flags commits and modules that are likely to introduce a defect, based on Git history. "
                  "The output is a probabilistic estimate, not proof that a defect exists.",
        "lang": "Til / Language",
        "url": "Public repository URL",
        "last": "Number of latest commits",
        "btn": "Analyze",
        "tab_charts": "Charts", "tab_explain": "Commit explanation", "tab_commits": "Commits",
        "tab_files": "Files", "tab_dirs": "Directories", "tab_quality": "Model quality",
        "err_url": "Only public repositories of the form https://github.com/... or https://gitlab.com/...",
        "err_clone": "Could not clone the repository (private, too large, or wrong URL)",
        "err_empty": "No commits that change code were found",
        "summary": "**{n}** commits scored, **{risky}** of them risky (threshold {thr:.2f}). "
                   "Mean risk: **{mean:.3f}**",
        "summary_cal": ", i.e. about **{exp:.0f}** defect-introducing commits are expected among them "
                       "(risk is a calibrated probability)",
        "charts_note": "Hover over points and bars to see exact values. In the SHAP chart, a factor's "
                       "contribution is how far it moved the model's score on average (on the scale before "
                       "calibration), over the analysed commits of this repository.",
        "explain_note": "Pick a commit to see how much each factor increased (red) or decreased (blue) its "
                        "risk. The tooltip shows the commit's value and the typical (median) value in the "
                        "training data.",
        "rank_density": "**Order:** the table is sorted by *risk / changed lines* (\"risk per 100 lines\"): "
                        "small but risky commits first. They are cheap to review, so more defects are found "
                        "in the same time (chosen on validation). **rank** is the review order.",
        "rank_risk": "**Order:** the table is sorted by risk. **rank** is the review order.",
        "reason_note": "**factors raising risk**: ↑ the value is above typical, ↓ below; in brackets, the "
                       "typical (median) value in the training data. For example, \"author experience ↓ 3 "
                       "(typically 120)\" means the author's low experience raised the risk.",
        "files_note": "**mean risk**: how risky the changes that touched the file were. **risk sum** also "
                      "depends on the number of changes, so it mostly highlights the most active files. "
                      "The table is sorted by the sum.",
        "dirs_note": "Directories are sorted by risk sum, like files.",
        "risky": "risky (above threshold)", "safe": "below threshold",
        "up": "increases risk", "down": "decreases risk", "yes": "yes",
        "pick": "Commit", "pick_item": "{h}  (risk {p:.2f})",
        "p_time": "Commit risk over time", "p_time_y": "probability of introducing a defect",
        "p_hist": "Risk distribution", "p_hist_x": "risk bin", "p_hist_y": "number of commits",
        "p_files": "Top 15 riskiest files (risk sum)",
        "p_glob": "Which factors influenced the predictions most (SHAP)",
        "p_commit_y": "contribution (SHAP)",
        "c": {"date": "date", "risk": "risk", "status": "status", "commit": "commit", "added": "+lines",
              "deleted": "-lines", "files": "files", "bin": "bin", "count": "count", "file": "file",
              "dir": "directory", "sum": "risk sum", "mean": "mean risk", "changes": "changes",
              "path": "path", "factor": "factor", "mean_contrib": "mean contribution",
              "contrib": "contribution", "effect": "effect", "value": "value", "typical": "typical",
              "rank": "rank", "risk100": "risk per 100 lines", "risky": "risky",
              "why": "factors raising risk", "auc_drop": "AUC drop", "model": "model", "std": "std",
              "n": "n", "pred": "predicted", "actual": "actual"},
        "q_missing": "metrics.json not found.",
        "q_intro": "These results describe how reliable the model itself is, not your repository. "
                   "Training: open-source projects {projects}; time-based split ({n_train} training and "
                   "{n_test} test commits, {share:.1%} defective in test); mean over {seeds} seeds. "
                   "Model chosen by validation AUC: **{best}**. AUC 0.5 equals random guessing.",
        "q_cal": "**Calibration.** \"risk\" is calibrated on the validation part with Platt scaling. On the "
                 "test set the mean prediction is {mc:.3f} and the actual defective share is {bs:.3f} "
                 "(without calibration the mean prediction was {mr:.3f}). Brier: {br:.3f} → {bc:.3f}, "
                 "ECE: {er:.3f} → {ec:.3f} (smaller is better for both). The table below shows the "
                 "predicted and actual defective share in each risk bin.",
        "q_base": "**For comparison:** the untrained baseline \"smallest commit first\" gives "
                  "Recall@20%Effort {r:.3f} and Popt {p:.3f} on the same test set. The model's value is "
                  "measured by how far it exceeds these.",
        "selected": " (selected)",
        "q_imp": "Permutation importance ({best}, test): how much AUC drops when the factor is shuffled",
        "models": {"Logistik regressiya": "Logistic regression"},
    },
}


def _lang(lang):
    return lang if lang in T else "uz"


def model_name(name, t):
    return t["models"].get(name, name)


# ---------- tahlil (tilga bog'liq emas) ----------

def analyze_path(path, last):
    """Lokal repozitoriyni baholaydi. Natija: tilga bog'liq bo'lmagan lug'at (gr.State uchun) yoki None."""
    rows, files_of, X, probs = score(path, BUNDLE, int(last))
    if not rows:
        return None
    vals = explain(BUNDLE, X)
    feats = BUNDLE["features"]
    bg = BUNDLE.get("background")
    return {
        "rows": [{k: r[k] for k in ("hash", "time", "la", "ld", "nf")} for r in rows],
        "probs": np.asarray(probs, dtype=float),
        "thr": float(BUNDLE["threshold"]),
        "X": X, "vals": vals, "feats": feats,
        "median": (bg if bg is not None else X)[feats].median(),
        "idx": order(BUNDLE, rows, probs),  # ko'rib chiqish tartibi (bundle["ranking"])
        "files": jitdp.module_risk(rows, files_of, probs, 30),
        "dirs": jitdp.module_risk(rows, files_of, probs, 15, by_dir=True),
    }


# ---------- jadval va grafiklar (tilga bog'liq) ----------

def upper(probs):
    """Grafik o'qining yuqori chegarasi: kalibrlangan baholar odatda kichik, 0-1 shkala ularni siqadi."""
    if len(probs) == 0:
        return 1.0
    return float(min(1.0, max(0.1, np.ceil(float(np.max(probs)) * 10) / 10)))


def _ylim(hi):
    """y o'qi chegarasi faqat ma'lumot bo'lganda."""
    return {"y_lim": [0, hi]} if hi else {}


# Muhim: ma'lumot yo'q grafikka bo'sh DataFrame emas, None beriladi. Gradio 6 bo'sh DataFrame
# ustunlarini "nominal" turga qo'yadi va keyingi yangilanishda nuqta/ustunlar chizilmay qoladi
# (brauzerda takrorlangan).


def _status(p, thr, t):
    return t["risky"] if p >= thr - 1e-9 else t["safe"]


def _short_names(paths):
    """Grafik uchun fayl nomlari: odatda basename; bir xil nomlar (masalan, index.ts) bo'lsa,
    ustunlar qo'shilib ketmasligi uchun ota katalog bilan, kerak bo'lsa to'liq yo'l bilan."""
    names = [os.path.basename(p) or p for p in paths]
    for depth in (2, None):
        dup = {n for n in names if names.count(n) > 1}
        if not dup:
            break
        names = [("/".join(p.split("/")[-depth:]) if depth else p) if n in dup else n
                 for p, n in zip(paths, names)]
    return names


def timeline_plot(res, t):
    c = t["c"]
    if res is None:
        df, hi = None, None
    else:
        rows, probs, thr = res["rows"], res["probs"], res["thr"]
        df = pd.DataFrame({
            c["date"]: [dt.datetime.fromtimestamp(r["time"]) for r in rows],
            c["risk"]: np.round(probs, 3),
            c["status"]: [_status(p, thr, t) for p in probs],
            c["commit"]: [r["hash"][:10] for r in rows],
            c["added"]: [r["la"] for r in rows],
            c["files"]: [r["nf"] for r in rows],
        })
        hi = upper(probs)
    return gr.ScatterPlot(value=df, elem_classes=PLOT_CLS, x=c["date"], y=c["risk"], color=c["status"],
                          color_map={t["risky"]: RED, t["safe"]: BLUE},
                          tooltip=[c["commit"], c["date"], c["risk"], c["added"], c["files"]],
                          title=t["p_time"], x_title=c["date"], y_title=t["p_time_y"], **_ylim(hi))


def histogram_plot(res, t):
    c = t["c"]
    if res is None:
        df = None
    else:
        probs, thr = res["probs"], res["thr"]
        # qadam 0.025: chegara (validatsiya to'ri 0.05..0.95, qadam 0.025) oraliq chetiga to'g'ri keladi
        hi = upper(probs)
        step = 0.025 if hi <= 0.5 else 0.1
        edges = np.round(np.arange(0, hi + step / 2, step), 4)
        counts, _ = np.histogram(probs, bins=edges)
        df = pd.DataFrame({
            c["bin"]: [f"{a:.3f}–{b:.3f}" if step < 0.1 else f"{a:.1f}–{b:.1f}"
                       for a, b in zip(edges[:-1], edges[1:])],
            c["count"]: counts,
            c["status"]: [_status(a, thr, t) for a in edges[:-1]],
        })
    return gr.BarPlot(value=df, elem_classes=PLOT_CLS, x=c["bin"], y=c["count"], color=c["status"],
                      color_map={t["risky"]: RED, t["safe"]: BLUE}, sort="x", title=t["p_hist"],
                      tooltip=[c["bin"], c["count"]], x_title=t["p_hist_x"], y_title=t["p_hist_y"])


def files_plot(res, t):
    c = t["c"]
    if res is None or not res["files"]:
        df, hi = None, None
    else:
        items = res["files"][:15]
        df = pd.DataFrame({
            c["file"]: _short_names([p for p, _, _ in items]),
            c["sum"]: [round(r, 2) for _, r, _ in items],
            c["mean"]: [round(r / n, 3) for _, r, n in items],
            c["changes"]: [n for _, _, n in items],
            c["path"]: [p for p, _, _ in items],
        })
        hi = float(df[c["sum"]].max()) * 1.05
    return gr.BarPlot(value=df, elem_classes=PLOT_CLS, x=c["file"], y=c["sum"], sort="-y", x_label_angle=-40,
                      tooltip=[c["path"], c["sum"], c["mean"], c["changes"]], y_title=c["sum"],
                      x_title=c["file"], title=t["p_files"], **_ylim(hi))


def shap_global_plot(res, t):
    c = t["c"]
    names = jitdp.FEATURE_NAMES[_lang_of(t)]
    if res is None or res["vals"] is None:
        df = None
    else:
        m = np.abs(res["vals"]).mean(axis=0)
        df = pd.DataFrame({c["factor"]: [names.get(f, f) for f in res["feats"]],
                           c["mean_contrib"]: np.round(m, 4)})
    return gr.BarPlot(value=df, elem_classes=PLOT_CLS, x=c["factor"], y=c["mean_contrib"], sort="-y", x_label_angle=-40,
                      title=t["p_glob"], tooltip=[c["factor"], c["mean_contrib"]],
                      x_title=c["factor"], y_title=c["mean_contrib"])


def shap_commit_plot(res, h, t):
    """Tanlangan commit uchun har bir xususiyatning hissasi (SHAP, log-odds)."""
    c = t["c"]
    names = jitdp.FEATURE_NAMES[_lang_of(t)]
    cols = [c["factor"], c["contrib"], c["effect"], c["value"], c["typical"]]
    hashes = [r["hash"][:10] for r in res["rows"]] if res else []
    if res is None or res["vals"] is None or h not in hashes:
        df = None
    else:
        i = hashes.index(h)
        feats, X, vals, med = res["feats"], res["X"], res["vals"], res["median"]
        df = pd.DataFrame({
            c["factor"]: [names.get(f, f) for f in feats],
            c["contrib"]: np.round(vals[i], 4),
            c["effect"]: [t["up"] if v > 0 else t["down"] for v in vals[i]],
            c["value"]: [float(X.iloc[i][f]) for f in feats],
            c["typical"]: [float(med[f]) for f in feats],
        })
        df = df[df[c["contrib"]] != 0]
        df = df if len(df) else None
    return gr.BarPlot(value=df, elem_classes=PLOT_CLS, x=c["factor"], y=c["contrib"], color=c["effect"],
                      color_map={t["up"]: RED, t["down"]: BLUE}, sort="-y", x_label_angle=-40,
                      x_title=c["factor"], y_title=t["p_commit_y"], tooltip=cols)


def commits_table(res, t):
    c = t["c"]
    cols = [c["rank"], c["commit"], c["risk"], c["risk100"], c["risky"], c["added"], c["deleted"],
            c["files"], c["why"]]
    if res is None:
        return gr.Dataframe(value=pd.DataFrame(columns=cols))
    rows, probs, thr = res["rows"], res["probs"], res["thr"]
    out = []
    for rank, i in enumerate(res["idx"], 1):
        r, p = rows[i], float(probs[i])
        size = max(r["la"] + r["ld"], 1)
        out.append([rank, r["hash"][:10], round(p, 3), round(p / size * 100, 3),
                    t["yes"] if p >= thr else "", r["la"], r["ld"], r["nf"],
                    reasons(BUNDLE, res["X"], res["vals"], i, lang=_lang_of(t))])
    return gr.Dataframe(value=pd.DataFrame(out, columns=cols))


def module_table(res, t, key, name_col):
    c = t["c"]
    cols = [c[name_col], c["mean"], c["changes"], c["sum"]]
    items = res[key] if res else []
    return gr.Dataframe(value=pd.DataFrame([[p, round(r / n, 3), n, round(r, 2)] for p, r, n in items],
                                           columns=cols))


def summary_text(res, t):
    if res is None:
        return ""
    probs, thr = res["probs"], res["thr"]
    s = t["summary"].format(n=len(probs), risky=int((probs >= thr).sum()), thr=thr, mean=probs.mean())
    if BUNDLE.get("calibrator"):
        s += t["summary_cal"].format(exp=probs.sum())
    return s + "."


def pick_dropdown(res, t, value=None):
    if res is None:
        return gr.Dropdown(label=t["pick"], choices=[], value=None)
    rows, probs = res["rows"], res["probs"]
    choices = [(t["pick_item"].format(h=rows[i]["hash"][:10], p=probs[i]), rows[i]["hash"][:10])
               for i in res["idx"]]
    keys = [v for _, v in choices]
    return gr.Dropdown(label=t["pick"], choices=choices, value=value if value in keys else keys[0])


def _lang_of(t):
    return next(k for k, v in T.items() if v is t)


def _first(res, picked):
    if res is None:
        return None
    keys = [res["rows"][i]["hash"][:10] for i in res["idx"]]
    return picked if picked in keys else keys[0]


def result_plots(res, t, picked=None):
    """Natija grafiklari, RESULT_PLOTS tartibida. res=None: bo'sh grafik (shu tilning ustunlari bilan)."""
    return [timeline_plot(res, t), histogram_plot(res, t), files_plot(res, t), shap_global_plot(res, t),
            shap_commit_plot(res, _first(res, picked), t)]


def render_results(res, t, picked=None, plots=True):
    """Natija komponentlari, RESULT_OUTPUTS tartibida. plots=False: grafiklar bo'sh qaytadi
    (til almashganda 1-bosqich, pastdagi switch() izohiga qarang)."""
    p = result_plots(res if plots else None, t, picked)
    return [commits_table(res, t), module_table(res, t, "files", "file"),
            module_table(res, t, "dirs", "dir"), summary_text(res, t),
            p[0], p[1], p[2], p[3], pick_dropdown(res, t, _first(res, picked)), p[4]]


# ---------- model sifati (o'qitishdagi test natijalari, metrics.json) ----------

QUALITY = [("auc", "AUC"), ("f1", "F1"), ("mcc", "MCC"), ("popt", "Popt"),
           ("recall@20%effort", "Recall@20%Effort")]


def q_intro(t):
    m = METRICS
    return gr.Markdown(t["q_intro"].format(
        projects=", ".join(m["projects"]), n_train=m["n_train"], n_test=m["n_test"],
        share=m["buggy_share_test"], seeds=m["seeds"], best=model_name(m["best"], t)))


def q_cal_md(t):
    cal = METRICS["calibration"]
    return gr.Markdown(t["q_cal"].format(
        mc=cal["test_mean_cal"], bs=cal["test_buggy_share"], mr=cal["test_mean_raw"],
        br=cal["test_brier_raw"], bc=cal["test_brier_cal"], er=cal["test_ece_raw"], ec=cal["test_ece_cal"]))


def q_cal_df(t):
    c = t["c"]
    df = pd.DataFrame(METRICS["calibration"]["table_cal"]).round(3)
    return gr.Dataframe(value=df.rename(columns={"oraliq": c["bin"], "n": c["n"], "bashorat": c["pred"],
                                                 "haqiqiy": c["actual"]}))


def q_base(t):
    b = METRICS["baseline_smallest_first"]
    return gr.Markdown(t["q_base"].format(r=b["recall@20%effort"], p=b["popt"]))


def q_table(t):
    out = []
    for name, m in METRICS["metrics"].items():
        row = {t["c"]["model"]: model_name(name, t) + (t["selected"] if name == METRICS["best"] else "")}
        for k, lab in QUALITY:
            row[lab] = round(m[k]["mean"], 3)
        out.append(row)
    return gr.Dataframe(value=pd.DataFrame(out))


def q_plot(key, lab, angle):
    def build(t, empty=False):
        c = t["c"]
        names = [model_name(n, t) for n in METRICS["metrics"]]
        df = None if empty else pd.DataFrame({c["model"]: names,
                           c["value"]: [round(m[key]["mean"], 3) for m in METRICS["metrics"].values()],
                           c["std"]: [round(m[key]["std"], 3) for m in METRICS["metrics"].values()]})
        return gr.BarPlot(value=df, elem_classes=PLOT_CLS, x=c["model"], y=c["value"], color=c["model"],
                          color_map={n: MODEL_COLORS[i % 4] for i, n in enumerate(names)}, sort=names,
                          y_lim=[0, 1], title=f"Test {lab}", y_title=lab, x_title=c["model"],
                          x_label_angle=angle, x_axis_labels_visible=False,
                          tooltip=[c["model"], c["value"], c["std"]])
    return build


def q_imp(t, empty=False):
    c = t["c"]
    names = jitdp.FEATURE_NAMES[_lang_of(t)]
    pi = METRICS["permutation_importance"]
    df = None if empty else pd.DataFrame({c["factor"]: [names.get(f, f) for f, _ in pi],
                                          c["auc_drop"]: [round(v, 4) for _, v in pi]})
    return gr.BarPlot(value=df, elem_classes=PLOT_CLS, x=c["factor"], y=c["auc_drop"], y_title=c["auc_drop"], x_title=c["factor"],
                      sort="-y", x_label_angle=-40, tooltip=[c["factor"], c["auc_drop"]],
                      title=t["q_imp"].format(best=model_name(METRICS["best"], t)))


# ---------- interfeys ----------

def rank_note(t):
    return t["rank_density"] if BUNDLE.get("ranking") == "zichlik" else t["rank_risk"]


T0 = T["uz"]
Q_BUILDERS, Q_COMPS = [], []  # model sifati: matn va jadvallar
QP_BUILDERS, QP_COMPS = [], []  # model sifati: grafiklar (build(t, empty))


def put(build):
    """Model sifati komponentini yaratadi va til almashganda qayta qurish uchun eslab qoladi."""
    Q_BUILDERS.append(build)
    Q_COMPS.append(build(T0))


def put_plot(build):
    QP_BUILDERS.append(build)
    QP_COMPS.append(build(T0))


with gr.Blocks(title="JIT defect prediction / JIT nuqson bashorati") as demo:
    with gr.Row():
        header = gr.Markdown(T0["header"])
        lang = gr.Radio(choices=LANGS, value="uz", label=T0["lang"], scale=0, min_width=220)
    with gr.Row():
        url = gr.Textbox(label=T0["url"], placeholder="https://github.com/user/repo", scale=4)
        last = gr.Slider(20, 500, value=100, step=10, label=T0["last"])
    btn = gr.Button(T0["btn"], variant="primary")
    state = gr.State()
    with gr.Tab(T0["tab_charts"]) as tab_charts:
        summary = gr.Markdown()
        with gr.Row():
            p_time = timeline_plot(None, T0)
            p_hist = histogram_plot(None, T0)
        with gr.Row():
            p_files = files_plot(None, T0)
            p_glob = shap_global_plot(None, T0)
        charts_note = gr.Markdown(T0["charts_note"])
    with gr.Tab(T0["tab_explain"]) as tab_explain:
        explain_note = gr.Markdown(T0["explain_note"])
        pick = pick_dropdown(None, T0)
        p_commit = shap_commit_plot(None, None, T0)
    with gr.Tab(T0["tab_commits"]) as tab_commits:
        rank_md = gr.Markdown(rank_note(T0))
        reason_md = gr.Markdown(T0["reason_note"])
        t1 = commits_table(None, T0)
    with gr.Tab(T0["tab_files"]) as tab_files:
        files_md = gr.Markdown(T0["files_note"])
        t2 = module_table(None, T0, "files", "file")
    with gr.Tab(T0["tab_dirs"]) as tab_dirs:
        dirs_md = gr.Markdown(T0["dirs_note"])
        t3 = module_table(None, T0, "dirs", "dir")
    with gr.Tab(T0["tab_quality"]) as tab_quality:
        if METRICS is None:
            put(lambda t: gr.Markdown(t["q_missing"]))
        else:
            put(q_intro)
            if METRICS.get("calibration"):
                put(q_cal_md)
                put(q_cal_df)
            if METRICS.get("baseline_smallest_first"):
                put(q_base)
            put(q_table)
            with gr.Row():
                for key, lab in QUALITY[:3]:
                    put_plot(q_plot(key, lab, -30))
            with gr.Row():
                for key, lab in QUALITY[3:]:
                    put_plot(q_plot(key, lab, 0))
            put_plot(q_imp)

    RESULT_OUTPUTS = [t1, t2, t3, summary, p_time, p_hist, p_files, p_glob, pick, p_commit]
    RESULT_PLOTS = [p_time, p_hist, p_files, p_glob, p_commit]
    STATIC_OUTPUTS = [header, lang, url, last, btn, tab_charts, tab_explain, tab_commits, tab_files,
                      tab_dirs, tab_quality, charts_note, explain_note, rank_md, reason_md, files_md,
                      dirs_md] + Q_COMPS + QP_COMPS

    def analyze(url_text, n_last, lg):
        t = T[_lang(lg)]
        url_text = (url_text or "").strip()
        if not URL_RE.match(url_text):
            raise gr.Error(t["err_url"])
        with tempfile.TemporaryDirectory() as tmp:
            try:
                subprocess.run(["git", "clone", "--quiet", "--single-branch", "--depth", "3000",
                                "--", url_text, tmp], check=True, capture_output=True, timeout=300)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                raise gr.Error(t["err_clone"])
            res = analyze_path(tmp, n_last)
        if res is None:
            raise gr.Error(t["err_empty"])
        return res

    # Til almashtirish ikki bosqichda. Gradio 6 grafikka bir vaqtda yangi ustun nomlari (x/y) va yangi
    # ma'lumot kelsa, eski holatdan to'g'ri o'tolmaydi ("undefined" chiqadi; brauzerda takrorlangan).
    # Shuning uchun 1-bosqich (switch) grafiklarni yangi tildagi ustunlar bilan bo'shatadi,
    # 2-bosqich (fill, .then) ularga ma'lumotni beradi; bo'sh -> ma'lumot o'tishi to'g'ri ishlaydi.
    def switch(lg, res, picked):
        t = T[_lang(lg)]
        static = [gr.Markdown(t["header"]), gr.Radio(label=t["lang"]), gr.Textbox(label=t["url"]),
                  gr.Slider(label=t["last"]), gr.Button(t["btn"]),
                  gr.Tab(t["tab_charts"]), gr.Tab(t["tab_explain"]), gr.Tab(t["tab_commits"]),
                  gr.Tab(t["tab_files"]), gr.Tab(t["tab_dirs"]), gr.Tab(t["tab_quality"]),
                  gr.Markdown(t["charts_note"]), gr.Markdown(t["explain_note"]), gr.Markdown(rank_note(t)),
                  gr.Markdown(t["reason_note"]), gr.Markdown(t["files_note"]), gr.Markdown(t["dirs_note"])]
        return (static + [b(t) for b in Q_BUILDERS] + [b(t, empty=True) for b in QP_BUILDERS]
                + render_results(res, t, picked, plots=False))

    def fill(lg, res, picked):
        t = T[_lang(lg)]
        return [b(t) for b in QP_BUILDERS] + result_plots(res, t, picked)

    def initial_lang(request: gr.Request):
        q = (request.query_params.get("lang") or "").lower() if request else ""
        return q if q in T else "uz"

    # Tahlil faqat state'ni qaytaradi, jadval/grafiklar .success() bilan chiziladi: shunda xato
    # (noto'g'ri manzil va h.k.) bo'lganda grafik oynalarida "Error" belgisi chiqmaydi.
    btn.click(analyze, [url, last, lang], state).success(
        lambda res, lg: render_results(res, T[_lang(lg)]), [state, lang], RESULT_OUTPUTS)
    pick.change(lambda res, h, lg: shap_commit_plot(res, h, T[_lang(lg)]), [state, pick, lang], p_commit)
    lang.change(None, None, None, js=LOCK_JS)
    lang.change(switch, [lang, state, pick], STATIC_OUTPUTS + RESULT_OUTPUTS).then(
        fill, [lang, state, pick], QP_COMPS + RESULT_PLOTS).then(None, None, None, js=RELEASE_JS)
    demo.load(initial_lang, None, lang)

if __name__ == "__main__":
    demo.launch(css=CSS)
