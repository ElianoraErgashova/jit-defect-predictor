"""JIT defect prediction: Git tarixidan xususiyatlar, SZZ belgilash, modul xavfi.

Faqat `git` CLI va standart kutubxona ishlatiladi (PyDriller shart emas).
"""
import math
import os
import re
import subprocess
from collections import defaultdict

FEATURES = ["ns", "nd", "nf", "entropy", "la", "ld", "lt", "fix",
            "ndev", "age", "nuc", "exp", "rexp", "sexp"]

FEATURE_UZ = {
    "ns": "o'zgargan quyi tizimlar soni", "nd": "o'zgargan kataloglar soni",
    "nf": "o'zgargan fayllar soni", "entropy": "o'zgarishning tarqoqligi",
    "la": "qo'shilgan qatorlar", "ld": "o'chirilgan qatorlar",
    "lt": "fayllarning avvalgi hajmi", "fix": "tuzatish commit'i",
    "ndev": "fayllarga teggan dasturchilar soni", "age": "oxirgi o'zgarishdan beri kunlar",
    "nuc": "noyob oldingi o'zgarishlar", "exp": "muallif tajribasi",
    "rexp": "muallifning yaqindagi tajribasi", "sexp": "muallifning quyi tizimdagi tajribasi",
    # statik kod metrikalari (code_metrics.py)
    "ccn_sum": "o'zgargan fayllarning umumiy murakkabligi (CCN)",
    "ccn_max": "eng murakkab funksiya (CCN)",
    "ccn_avg": "funksiyalarning o'rtacha murakkabligi",
    "nloc": "o'zgargan fayllarning kod qatorlari (NLOC)",
    "nfunc": "o'zgargan fayllardagi funksiyalar soni",
    "params_avg": "funksiyalarning o'rtacha parametrlari",
    "dccn": "commit qo'shgan murakkablik (CCN o'zgarishi)",
    "dnfunc": "commit qo'shgan funksiyalar soni",
}
# ilova (app.py) inglizcha interfeysi uchun
FEATURE_EN = {
    "ns": "subsystems changed", "nd": "directories changed",
    "nf": "files changed", "entropy": "spread of the change (entropy)",
    "la": "lines added", "ld": "lines deleted",
    "lt": "prior size of the files", "fix": "fix commit",
    "ndev": "developers who touched the files", "age": "days since last change",
    "nuc": "unique prior changes", "exp": "author experience",
    "rexp": "author's recent experience", "sexp": "author's experience in the subsystem",
    "ccn_sum": "total complexity of changed files (CCN)",
    "ccn_max": "most complex function (CCN)",
    "ccn_avg": "mean function complexity",
    "nloc": "lines of code in changed files (NLOC)",
    "nfunc": "functions in changed files",
    "params_avg": "mean function parameters",
    "dccn": "complexity added by the commit (CCN change)",
    "dnfunc": "functions added by the commit",
}
FEATURE_NAMES = {"uz": FEATURE_UZ, "en": FEATURE_EN}

CODE_EXT = {
    ".py", ".js", ".jsx", ".ts", ".tsx", ".vue", ".java", ".kt", ".go", ".rb", ".php",
    ".c", ".h", ".cc", ".cpp", ".hpp", ".cs", ".rs", ".swift", ".scala", ".dart",
    ".sql", ".sh", ".m", ".mm", ".lua", ".pl", ".r",
    ".mjs", ".cjs", ".mts", ".cts",  # 2-bosqich: zamonaviy JS/TS modullari
}
SKIP_DIRS = ("node_modules/", "vendor/", "dist/", "build/", ".min.")

FIX_RE = re.compile(
    r"\b(fix(e[sd])?|bug(s|fix)?|defect|error|fault|crash|hotfix|regression|"
    r"xato\w*|tuzat\w*|исправ\w*|ошибк\w*|баг\w*)\b", re.I)
# --- "clean" rejimi (qo'shimcha tajriba; standart rejimga ta'sir qilmaydi) ---
# Qoidalar asl SZZ belgilarini qo'lda tekshirish (seed=0 namunasi) natijasida oldindan yozilgan,
# aniqlik esa yangi namunada (seed=1) o'lchanadi.
# 1) "error" so'zi tuzatish belgisi emas ("error message", "error handling rework").
FIX_RE_CLEAN = re.compile(
    r"\b(fix(e[sd])?|bug(s|fix)?|defect|fault|crash|hotfix|regression|"
    r"xato\w*|tuzat\w*|исправ\w*|ошибк\w*|баг\w*)\b", re.I)
# 2) Kosmetik commit: tuzatish hisoblanmaydi va blame'da o'tkazib yuboriladi (--ignore-revs-file).
COSMETIC_RE = re.compile(
    r"\b(typos?|javadoc|docstrings?|docs?|documentation|comments?|checkstyle|spotbugs|findbugs|"
    r"pmd|lint\w*|flake8|bugbear|pylint|mypy|typing|type hints?|warnings?|deprecat\w*|"
    r"format(t)?ing|reformat\w*|whitespace|indent\w*|style|spell\w*|braces?|parenpad|"
    r"raw types?|generics|black|isort)\b", re.I)
# 3) Test, hujjat va misol fayllaridagi o'chirilgan qatorlar blame qilinmaydi.
TEST_DOC_RE = re.compile(
    r"(^|/)(tests?|testsuite|testing|docs?|examples?)/|(^|/)test_[^/]*\.py$|_tests?\.py$|"
    r"Tests?\.java$|(^|/)(setup|conftest|conf)\.py$", re.I)


def is_fix(msg, clean=False):
    if not clean:
        return bool(FIX_RE.search(msg))
    return bool(FIX_RE_CLEAN.search(msg)) and not COSMETIC_RE.search(msg)


# --- 2-bosqich: tuzatishni muallifning o'z belgisi bo'yicha aniqlash ---
# a) Conventional Commits: "fix: ..." yoki "fix(scope): ...". Bog'liqlik, hujjat, CI va reliz
#    doirasidagi "fix" lar kod xatosi emas.
CONV_RE = re.compile(r"^(?P<type>[a-z]+)(\((?P<scope>[^)]*)\))?!?:\s", re.I)
CONV_SKIP_SCOPES = {"deps", "deps-dev", "dev-deps", "dependencies", "docs", "doc", "readme",
                    "changelog", "ci", "build", "release", "test", "tests", "lint", "style",
                    "chore", "typo", "examples", "example", "playground", "website", "site"}


def is_conventional(msg):
    return bool(CONV_RE.match(msg.strip()))


def is_fix_conv(msg):
    m = CONV_RE.match(msg.strip())
    if not m or m.group("type").lower() != "fix":
        return False
    scopes = {x.strip().lower() for x in re.split(r"[,/ ]", m.group("scope") or "") if x.strip()}
    return not (scopes & CONV_SKIP_SCOPES) and not COSMETIC_RE.search(msg)


# b) Issue tracker: izohda turi "Bug" bo'lgan issue'ga havola (Jira kaliti yoki GitHub #raqam).
def ref_fix_fn(pattern, ids):
    r"""pattern: bitta guruhli regex (masalan r"((?:LANG|IO)-\d+)" yoki r"#(\d+)"),
    ids: bug issue'lar identifikatorlari to'plami (satr)."""
    rx, ids = re.compile(pattern, re.I), {str(i).upper() for i in ids}
    # havola butun izohda qidiriladi, kosmetik filtr esa faqat sarlavhada (tanada "docs", "javadoc"
    # kabi so'zlar haqiqiy tuzatishlarda ham ko'p uchraydi)
    return lambda msg: (any(x.upper() in ids for x in rx.findall(msg))
                        and not COSMETIC_RE.search(msg.split("\n", 1)[0]))


def full_messages(repo):
    """{hash: to'liq commit izohi (sarlavha + tana)}; issue havolalari ko'pincha tanada bo'ladi."""
    raw = git(repo, "log", "--no-merges", "--format=%H%x00%B%x1e")
    out = {}
    for rec in raw.split("\x1e"):
        h, _, body = rec.strip("\r\n").partition("\x00")
        if h:
            out[h] = body
    return out


def cosmetic_commits(repo):
    raw = git(repo, "log", "--no-merges", f"--format=%H{SEP}%s")
    return [h for h, _, s in (ln.partition(SEP) for ln in raw.splitlines()) if COSMETIC_RE.search(s)]


HUNK_RE = re.compile(r"^@@ -(\d+)(?:,\d+)? \+")
BLAME_RE = re.compile(r"^([0-9a-f]{40}) \d+ \d+")
COMMENT_PREFIX = ("//", "#", "*", "/*", "*/", "--", "<!--", '"""', "'''")

SEP, REC = "\x1f", "\x1e"


def git(repo, *args):
    out = subprocess.run(
        ["git", "-C", repo, "-c", "core.quotepath=off", *args],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=True)
    return out.stdout


def is_code(path):
    low = path.lower()
    if any(s in low for s in SKIP_DIRS):
        return False
    return os.path.splitext(low)[1] in CODE_EXT


def iter_commits(repo):
    """Eskidan yangiga: (hash, muallif, vaqt, izoh, [(qo'shilgan, o'chirilgan, fayl)])."""
    fmt = f"--format={REC}%H{SEP}%ae{SEP}%ct{SEP}%s"
    raw = git(repo, "log", "--reverse", "--no-merges", "--no-renames", "--numstat", fmt)
    for rec in raw.split(REC)[1:]:
        lines = rec.split("\n")
        head = lines[0].split(SEP)
        if len(head) < 4:
            continue
        changes = []
        for ln in lines[1:]:
            parts = ln.split("\t")
            if len(parts) != 3 or parts[0] == "-":
                continue  # bo'sh qator yoki binar fayl
            changes.append((int(parts[0]), int(parts[1]), parts[2]))
        yield head[0], head[1].lower(), int(head[2]), head[3], changes


def mine(repo, clean=False, fix_fn=None):
    """Har bir commit uchun Kamei xususiyatlari. Qaytaradi: (qatorlar, {hash: [fayllar]}).
    clean=True: FIX xususiyati is_fix(..., clean=True) bilan aniqlanadi.
    fix_fn: berilsa, FIX xususiyati (va SZZ uchun tuzatishlar) shu funksiya bilan aniqlanadi.
    Har bir qatorda "conv" - izoh Conventional Commits formatidami (tanlov mezoni uchun)."""
    rows, files_of = [], {}
    file_devs = defaultdict(set)
    file_last_t, file_last_c = {}, {}
    file_size = defaultdict(int)
    dev_times = defaultdict(list)
    dev_sub = defaultdict(lambda: defaultdict(int))

    for h, author, t, msg, changes in iter_commits(repo):
        code = [(a, d, p) for a, d, p in changes if is_code(p)]
        if not code:
            continue
        paths = [p for _, _, p in code]
        subs = {p.split("/")[0] if "/" in p else "." for p in paths}
        dirs = {os.path.dirname(p) or "." for p in paths}
        la = sum(a for a, _, _ in code)
        ld = sum(d for _, d, _ in code)
        total = la + ld
        entropy = 0.0
        if total and len(code) > 1:
            for a, d, _ in code:
                if a + d:
                    pk = (a + d) / total
                    entropy -= pk * math.log2(pk)
        known = [p for p in paths if p in file_last_t]
        devs = set().union(*(file_devs[p] for p in paths)) if paths else set()
        age = sum((t - file_last_t[p]) / 86400 for p in known) / len(known) if known else 0.0
        hist = dev_times[author]
        rows.append({
            "hash": h, "time": t,
            "ns": len(subs), "nd": len(dirs), "nf": len(paths),
            "entropy": round(entropy, 4), "la": la, "ld": ld,
            "lt": sum(file_size[p] for p in paths),
            "fix": int(fix_fn(msg) if fix_fn else is_fix(msg, clean)),
            "conv": int(is_conventional(msg)),
            "ndev": len(devs), "age": round(max(age, 0.0), 3),
            "nuc": len({file_last_c[p] for p in known}),
            "exp": len(hist),
            "rexp": round(sum(1.0 / (max(t - tt, 0) / 31536000 + 1) for tt in hist), 4),
            "sexp": sum(dev_sub[author][s] for s in subs),
        })
        files_of[h] = paths
        for a, d, p in code:
            file_devs[p].add(author)
            file_last_t[p], file_last_c[p] = t, h
            file_size[p] = max(0, file_size[p] + a - d)
        hist.append(t)
        for s in subs:
            dev_sub[author][s] += 1
    return rows, files_of


def _meaningful(text):
    s = text.strip()
    return bool(s) and not s.startswith(COMMENT_PREFIX)


def _ranges(nums):
    nums = sorted(set(nums))
    start = prev = nums[0]
    for n in nums[1:]:
        if n != prev + 1:
            yield start, prev
            start = n
        prev = n
    yield start, prev


def szz(repo, rows, files_of, max_files=50, progress=None, fixes=None, links=None, clean=False, v2=False,
        first_fix=None):
    """SZZ: tuzatish commit'larida o'chirilgan qatorlarni git blame qilib,
    xato kiritgan commit'lar to'plamini qaytaradi.

    fixes: faqat shu tuzatish commit'larini ko'rish (standart: barcha fix=1).
    links: dict berilsa, links[(kirituvchi, tuzatuvchi)] ga blame qilingan qatorlar yoziladi
    (belgilarni qo'lda tekshirish uchun; natijaga ta'sir qilmaydi).
    clean: test/hujjat fayllari blame qilinmaydi, kosmetik commit'lar blame'da o'tkaziladi.
    v2 (2-bosqich, clean bilan birga): JS/TS test yo'llari, faqat qavs yoki import qatorlari blame
    qilinmaydi; Conventional refactor/style/test/docs commit'lari ham blame'da o'tkaziladi.
    first_fix: dict berilsa, first_fix[kirituvchi] = uni "xatoli" qilgan ENG ERTA tuzatish vaqti
    (realistik baholash uchun: o'qitish paytida hali ma'lum bo'lmagan belgilarni ajratish)."""
    if not clean:
        return _szz(repo, rows, files_of, max_files, progress, fixes, links, None, first_fix=first_fix)
    import tempfile
    fd, ignore = tempfile.mkstemp(suffix=".revs")
    try:
        revs = cosmetic_commits(repo) + (nonbehavioral_commits(repo) if v2 else [])
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write("\n".join(sorted(set(revs))) + "\n")
        return _szz(repo, rows, files_of, max_files, progress, fixes, links, ignore, v2, first_fix)
    finally:
        os.remove(ignore)


# --- 2-bosqich "v2" qoidalari: seed=2 namunasini qo'lda ko'rib chiqish natijasida yozilgan,
# aniqlik esa yangi namunada (seed=3) o'lchanadi.
# 1) JS/TS test va namuna fayllari (TEST_DOC_RE faqat Python/Java nomlarini taniydi).
TEST_JS_RE = re.compile(
    r"(^|/)(__tests__|__mocks__|__snapshots__|e2e|fixtures?|playground)/|"
    r"\.(spec|test)\.[cm]?[jt]sx?$|\.(spec|test)\.vue$", re.I)
# 2) Ma'nosiz qatorlar: faqat qavs/tinish belgilari, import/eksport-dan qatorlari.
TRIVIAL_LINE_RE = re.compile(
    r"^[\s()\[\]{};,]*$|^import\b|^export\s+(\*|\{[^}]*\})\s+from\b|^\}\s*from\s+['\"]|^from\s+\S+\s+import\b")
# 3) Xulq-atvorni o'zgartirmaydigan Conventional turlari (blame ulardan o'tib ketadi).
NONBEHAVIORAL_TYPES = {"refactor", "style", "test", "tests", "docs"}


def nonbehavioral_commits(repo):
    raw = git(repo, "log", "--no-merges", f"--format=%H{SEP}%s")
    out = []
    for h, _, s in (ln.partition(SEP) for ln in raw.splitlines()):
        m = CONV_RE.match(s.strip())
        if m and m.group("type").lower() in NONBEHAVIORAL_TYPES:
            out.append(h)
    return out


def _szz(repo, rows, files_of, max_files, progress, fixes, links, ignore_revs, v2=False, first_fix=None):
    clean = ignore_revs is not None
    extra = ["--ignore-revs-file", ignore_revs] if clean else []
    times = {r["hash"]: r["time"] for r in rows}
    buggy = set()
    if fixes is None:
        fixes = [r for r in rows if r["fix"]]
    for i, r in enumerate(fixes):
        if progress and i % 50 == 0:
            progress(i, len(fixes))
        files = files_of[r["hash"]]
        if len(files) > max_files:
            continue  # katta refaktoring: shovqin manbai
        try:
            diff = git(repo, "show", "--no-renames", "--unified=0", "--format=",
                       r["hash"], "--", *files)
        except (subprocess.CalledProcessError, OSError):
            continue
        removed = defaultdict(list)
        cur, old, in_hunk = None, 0, False
        for ln in diff.split("\n"):
            if ln.startswith("diff --git"):
                cur, in_hunk = None, False
            elif not in_hunk and ln.startswith("--- "):
                cur = ln[6:] if ln.startswith("--- a/") else None
            elif ln.startswith("@@"):
                m = HUNK_RE.match(ln)
                if m:
                    old, in_hunk = int(m.group(1)), True
            elif in_hunk and ln.startswith("-"):
                if cur and _meaningful(ln[1:]) and not (v2 and TRIVIAL_LINE_RE.match(ln[1:].strip())):
                    removed[cur].append(old)
                old += 1
        for path, nums in removed.items():
            if clean and (TEST_DOC_RE.search(path) or (v2 and TEST_JS_RE.search(path))):
                continue
            args = list(extra)
            for a, b in _ranges(nums):
                args += ["-L", f"{a},{b}"]
            try:
                out = git(repo, "blame", "-w", "--porcelain", *args,
                          r["hash"] + "^", "--", path)
            except (subprocess.CalledProcessError, OSError):
                continue  # OSError: Windows'da juda uzun buyruq qatori
            cur_h = None
            for ln in out.split("\n"):
                m = BLAME_RE.match(ln)
                if m:
                    cur_h = m.group(1)
                    if cur_h in times and times[cur_h] < r["time"]:
                        buggy.add(cur_h)
                        if first_fix is not None:
                            first_fix[cur_h] = min(first_fix.get(cur_h, r["time"]), r["time"])
                    else:
                        cur_h = None
                elif links is not None and cur_h and ln.startswith("\t"):
                    links.setdefault((cur_h, r["hash"]), []).append(f"{path}: {ln[1:].strip()}")
    return buggy


def platt(cal, p):
    """Platt kalibrlash: sigmoid(a * logit(p) + b). cal = {"a": .., "b": ..} (deploy_train.py)."""
    import numpy as np
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return 1 / (1 + np.exp(-(cal["a"] * np.log(p / (1 - p)) + cal["b"])))


def rank_key(p, la, ld, ranking="xavf"):
    """Ko'rib chiqish tartibi uchun ball: 'xavf' - ehtimollik, 'zichlik' - ehtimollik / o'zgargan qatorlar."""
    import numpy as np
    p = np.asarray(p, dtype=float)
    return p if ranking == "xavf" else p / np.maximum(np.asarray(la) + np.asarray(ld), 1)


def slog1p(x):
    """Ishorali log: sign(x)*log1p(|x|). Manfiy bo'lmagan qiymatlarda np.log1p bilan bir xil;
    manfiy bo'lishi mumkin bo'lgan kod metrikalari (dccn, dnfunc) uchun."""
    import numpy as np
    return np.sign(x) * np.log1p(np.abs(x))


def effort_metrics(y, score, effort):
    """Recall@20%Effort va Popt. Commit'lar xavf bahosi bo'yicha kamayish tartibida tekshiriladi."""
    import numpy as np
    y, score, effort = map(lambda v: np.asarray(v, dtype=float), (y, score, effort))
    effort = np.maximum(effort, 1.0)
    if y.sum() == 0:
        return float("nan"), float("nan")

    def curve(order):
        x = np.concatenate([[0], np.cumsum(effort[order]) / effort.sum()])
        yy = np.concatenate([[0], np.cumsum(y[order]) / y.sum()])
        return x, yy

    def area(order):
        x, yy = curve(order)
        return float(np.sum((x[1:] - x[:-1]) * (yy[1:] + yy[:-1]) / 2))

    model = np.argsort(-score, kind="stable")
    density = y / effort
    best = np.argsort(-density, kind="stable")
    worst = np.argsort(density, kind="stable")
    x, yy = curve(model)
    recall20 = float(np.interp(0.2, x, yy))
    a_m, a_o, a_w = area(model), area(best), area(worst)
    popt = 1 - (a_o - a_m) / (a_o - a_w) if a_o != a_w else float("nan")
    return recall20, popt


def module_risk(rows, files_of, probs, top=20, by_dir=False):
    """Oxirgi commit'lar xavfini fayl (yoki katalog) bo'yicha jamlaydi.
    Qaytaradi: (nom, kutilayotgan xatoli o'zgarishlar soni = sum(p), o'zgarishlar soni)."""
    keep = defaultdict(lambda: [0.0, 0])
    for r, p in zip(rows, probs):
        keys = {(os.path.dirname(f) or ".") if by_dir else f for f in files_of[r["hash"]]}
        for key in keys:
            keep[key][0] += float(p)
            keep[key][1] += 1
    out = [(k, v[0], v[1]) for k, v in keep.items()]
    out.sort(key=lambda x: -x[1])
    return out[:top]
