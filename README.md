---
library_name: sklearn
tags:
  - software-defect-prediction
  - just-in-time
  - tabular-classification
language:
  - uz
---

# JIT nuqson bashorati: Git tarixi asosida xavfli commit va modullarni aniqlash

Model commit kiritilgan paytda uning xato kiritish ehtimolini baholaydi va shu
baholar asosida eng xavfli fayl va kataloglarni ko'rsatadi.

## Qanday ishlaydi

1. `mine.py` repozitoriy tarixini `git log` orqali o'qiydi va har bir commit uchun
   14 ta Kamei metrikasini hisoblaydi (NS, ND, NF, Entropy, LA, LD, LT, FIX, NDEV,
   AGE, NUC, EXP, REXP, SEXP).
2. Xato kiritgan commit'lar SZZ bilan belgilanadi: tuzatish commit'ida o'chirilgan
   qatorlar `git blame` qilinadi.
3. `train.py` modellarni vaqt bo'yicha bo'lingan ma'lumotda solishtiradi
   (dastlabki 80% o'qitish, oxirgi 20% test; oxirgi 90 kun tashlanadi) va
   validatsiya AUC bo'yicha eng yaxshisini saqlaydi.
4. `predict.py` yangi commit'larni baholaydi va modul bo'yicha jamlaydi.

## Ishga tushirish

```bash
pip install -r requirements.txt

# 1. Dataset (bir nechta repozitoriy uchun takrorlang)
python mine.py /path/to/repo -o data/repo.csv

# 2. O'qitish va solishtirish -> model/model.joblib, metrics.json, results.md
python train.py data/*.csv -o model --seeds 10

# 2a. Qo'shimcha tajribalar: within-project, cross-project (LOPO), SHAP rasmlari, statistik testlar
python experiments.py data/*.csv --model-dir model --fig figures --seeds 10
python stats.py --model-dir model

# 2b. Tozalangan belgilar varianti
python mine.py /path/to/repo -o data_clean/repo.csv --clean

# 2c. 2-bosqich: 20 loyiha, Conventional Commits / issue belgilari (REPORT 9-bo'lim)
python fetch_bugs.py jira LANG -o logs/bugs/commons-lang.json      # va IO, GitHub uchun ham
python mine_issue_all.py --jobs 8                                    # -> data_issue/
python code_metrics.py <repo> data_issue/<loyiha>.csv -o data_code/<loyiha>_metrics.csv
python train.py data_issue/*.csv -o model_issue --seeds 10
python experiments.py data_issue/*.csv --model-dir model_issue --fig figures_issue --seeds 10
python stats.py --model-dir model_issue
python size_baseline.py data_issue/*.csv --model-dir model_issue

# 2d. Ilova modeli: kod metrikalari, kalibrlangan, kuch bo'yicha tartib
python deploy_train.py --data data_issue --metrics data_code -o model_deploy_issue --seeds 10

# 2e. Tashqi repozitoriyda baholash
python evaluate_repo.py <repo_yo'li> --name <nom>

# 2f. Metodologik mustahkamlash (REPORT 10-bo'lim)
#     --labels realistic: o'qitish belgilari faqat test boshlanishigacha ma'lum tuzatishlardan
python label_timing.py data_issue/*.csv > logs/label_timing_issue.md
python train.py data_issue/*.csv -o model_issue_rt --seeds 10 --labels realistic
python experiments.py data_issue/*.csv --model-dir model_issue_rt --fig figures_issue_rt --seeds 10 --labels realistic
python compare_features.py --data data_issue --metrics data_code -o model_code_issue_rt --seeds 10 --labels realistic
python baselines.py data_issue/*.csv --model-dir model_issue_rt --labels realistic -o logs/baselines_issue_rt
python windows.py data_issue/*.csv --model-dir model_issue_rt --seeds 3 -o logs/windows_issue
python apachejit_eval.py -o logs/apachejit      # external/apachejit/apachejit_total.csv kerak
python tune.py data_issue/*.csv --labels realistic --n-iter 20 -o logs/tuning_issue_rt

# 2g. Maqola qoralamasi va takrorlash to'plami (faqat lokal; hech narsa yuklanmaydi)
python build_paper.py                            # PAPER.template.md -> PAPER.md, logs/paper_numbers.json
python make_replication.py -o replication_package --deny "<yopiq repo nomlari, vergul bilan>"

# 3. Bashorat (standart: model_deploy_issue/model.joblib)
python predict.py /path/to/repo --last 100

# 4. Ilova (lokal), interfeys o'zbekcha / inglizcha; inglizchada ochish: http://127.0.0.1:7860/?lang=en
python app.py
```

## Natijalar

Barcha raqamlar `train.py`, `experiments.py`, `stats.py` va `dataset_stats.py` chiqishidan olingan
(`model/metrics.json`, `model/results.md`, `model/experiments.md`, `model/stats.md`).

### 2-bosqich: 20 loyiha (`model_issue/`, `model_deploy_issue/`)

Belgilar: Conventional Commits `fix:` (17 ta TS/JS loyiha) va Jira/GitHub "Bug" issue'lari
(commons-io, commons-lang, requests). Qo'lda tekshiruvda aniqlik 57.0% (asl variantda 25.0%).
O'qitish 55305 commit, test 13835 commit. To'liq tahlil: `REPORT.md`, 9-bo'lim.

| Test | AUC | F1 | Recall@20%Effort | Popt |
| --- | --- | --- | --- | --- |
| HistGradientBoosting (14 Kamei metrikasi, `model_issue/`) | 0.815 | 0.481 | 0.226 | 0.650 |
| Ilova modeli: HistGradientBoosting + kod metrikalari, kalibrlangan, zichlik tartibi | 0.832 | 0.486 | 0.882 | 0.941 |
| O'qitishsiz: "eng kichik commit birinchi" | 0.292 | – | 0.815 | 0.916 |
| Avvalgi ilova modeli (`model/`) shu testda | 0.747 | 0.434 | 0.005 | 0.249 |

- Ilova (`app.py`) va `predict.py` `model_deploy_issue/` modelini ishlatadi. "xavf" Platt bilan
  kalibrlangan (test ECE 0.221 → 0.049).
- Effort-aware yutuqning katta qismini "eng kichik commit birinchi" usuli ham beradi. AUC bo'yicha
  esa model commit hajmidan cross-project'da 20 loyihaning hammasida yaxshi (REPORT 9.7).
- Avvalgi ilova modeli (`model_deploy/`, 4 loyiha, tozalangan belgilar): `model_deploy/results.md`.

### O'qitish ma'lumotlari

To'rtta ochiq loyiha (har birining `HEAD` holati jadvalda). "Kod commit'lari" deganda kamida
bitta kod faylini o'zgartirgan, merge bo'lmagan commit'lar tushuniladi.

| Loyiha | Til | Davr | Commit (merge'siz) | Kod commit'lari | Tuzatish | Xato kirituvchi | HEAD |
| --- | --- | --- | --- | --- | --- | --- | --- |
| commons-io | Java | 2002-01-26 – 2026-11-21 | 6332 | 4147 | 485 (11.7%) | 621 (15.0%) | bafb955976 |
| commons-lang | Java | 2002-07-19 – 2026-11-20 | 10004 | 7129 | 944 (13.2%) | 877 (12.3%) | dfc6c4c946 |
| flask | Python | 2010-04-06 – 2026-10-30 | 3832 | 2033 | 425 (20.9%) | 459 (22.6%) | 49943b5a94 |
| requests | Python | 2011-02-13 – 2026-06-09 | 4884 | 2833 | 464 (16.4%) | 551 (19.4%) | 3c7baaa05a |

Django (23 627 kod commit'i) ham yig'ilgan, lekin chiqarib tashlangan. Unda "Fixed #N" har qanday
yopilgan ticket'ni bildiradi, jumladan yangi funksiyalarni ham, natijada 54.6% commit "xato
kirituvchi" deb belgilangan.

### Modellar solishtiruvi

Vaqt bo'yicha bo'lish: har bir loyiha alohida, oxirgi 90 kun tashlanadi, qolganining dastlabki
80% i o'qitish, oxirgi 20% i test. O'qitish 12 499 commit (17.6% xatoli), test 3 127 commit (9.1% xatoli).
Natijalar 10 seed bo'yicha o'rtacha ± std. Logistik regressiya va HistGradientBoosting seed'ga
bog'liq emas, shuning uchun ularning std = 0.

| Model | precision | recall | f1 | auc | mcc | recall@20%effort | popt |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Logistik regressiya | 0.282 ± 0.000 | 0.428 ± 0.000 | 0.340 ± 0.000 | 0.769 ± 0.000 | 0.266 ± 0.000 | 0.035 ± 0.000 | 0.363 ± 0.000 |
| Random Forest | 0.274 ± 0.009 | 0.422 ± 0.029 | 0.331 ± 0.005 | 0.741 ± 0.003 | 0.256 ± 0.005 | 0.123 ± 0.006 | 0.416 ± 0.005 |
| HistGradientBoosting | 0.266 ± 0.000 | 0.418 ± 0.000 | 0.325 ± 0.000 | 0.741 ± 0.000 | 0.248 ± 0.000 | 0.103 ± 0.000 | 0.476 ± 0.000 |
| LightGBM | 0.257 ± 0.020 | 0.446 ± 0.058 | 0.323 ± 0.006 | 0.751 ± 0.003 | 0.248 ± 0.007 | 0.096 ± 0.015 | 0.429 ± 0.006 |

Saqlangan model **logistik regressiya**. U validatsiya AUC bo'yicha tanlangan (0.737), test
natijasiga qaralmagan. Klassifikatsiya chegarasi validatsiyada F1 bo'yicha tanlangan: 0.70.

Permutation importance bo'yicha eng muhim xususiyatlar (test, ΔAUC): la (+0.217), sexp (+0.171),
rexp (+0.074), entropy (+0.028), nf (+0.021).

### Muhim ogohlantirishlar

- SZZ belgilari qo'lda tekshirildi: 80 ta tasodifiy `buggy=1` commit'dan 20 tasi (25.0%) haqiqatan xato
  kiritganga o'xshaydi. Baholashni Claude (AI) bajargan, inson uni tasdiqlamagan. Tozalangan
  belgilash qoidalari bilan aniqlik 48.8% ga chiqdi (yangi namuna, n=80); bu variant natijalari
  `model_clean/` da.
- Logistik regressiya AUC bo'yicha eng yaxshi, lekin effort-aware metrikalarda eng yomon
  (Recall@20%Effort 0.035). U katta commit'larni yuqori baholaydi, katta commit'larni tekshirish
  esa ko'p vaqt oladi.
- Ilovadagi fayl va katalog reytingi (commit xavflari yig'indisi) keyingi 90 kunda tuzatiladigan
  fayllarni oddiy "o'zgarishlar soni" bilan deyarli bir xil aniqlikda topadi: fayl AUC 0.830 va 0.817.
  Fayl hajmi esa bu vazifada undan yaxshi (0.880). Reytingni "eng faol va xavfli joylar" deb o'qing,
  nuqsonlar soni deb emas.

## Cheklovlar

- SZZ belgilari shovqinli: har bir tuzatish haqiqiy xato emas, har bir blame
  qilingan commit ham aybdor emas.
- Tuzatish commit'lari izohdagi kalit so'zlar bilan topiladi ("fix", "bug",
  "xato", "tuzat..."). Jamoa bunday yozmasa, belgilar kam chiqadi.
- Model o'qitilgan loyihalarga moslashgan; boshqa loyihada natija pasayishi mumkin.
- `model.joblib` pickle formatida: faqat ishonchli manbadan yuklang.
- Baho ehtimoliy: u kod tekshiruvini yo'naltiradi, xato borligini isbotlamaydi.
