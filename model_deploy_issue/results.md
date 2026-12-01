Belgilar: `data_issue`; fit 44236, val 11069, test 13835 commit; xatoli ulush val 0.211, test 0.170.

**Validatsiya (tanlov shu yerda):**

| To'plam / model | val AUC | val Popt (xavf) | val Popt (zichlik) |
| --- | --- | --- | --- |
| A_kamei / Logistik regressiya | 0.792 | 0.260 | 0.948 |
| A_kamei / Random Forest | 0.812 | 0.663 | 0.951 |
| A_kamei / HistGradientBoosting | 0.815 | 0.631 | 0.953 |
| A_kamei / LightGBM | 0.812 | 0.676 | 0.953 |
| B_kamei_code / Logistik regressiya | 0.816 | 0.482 | 0.952 |
| B_kamei_code / Random Forest | 0.828 | 0.695 | 0.955 |
| B_kamei_code / HistGradientBoosting **(tanlandi)** | 0.832 | 0.690 | 0.957 |
| B_kamei_code / LightGBM | 0.832 | 0.705 | 0.957 |

**Test (B_kamei_code, kalibrlangan, tartib: zichlik; 10 seed):**

| Model | precision | recall | f1 | auc | mcc | recall@20%effort | popt | brier | ece |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistik regressiya | 0.354 ± 0.000 | 0.791 ± 0.000 | 0.490 ± 0.000 | 0.820 ± 0.000 | 0.384 ± 0.000 | 0.861 ± 0.000 | 0.936 ± 0.000 | 0.117 ± 0.000 | 0.054 ± 0.000 |
| Random Forest | 0.352 ± 0.016 | 0.796 ± 0.041 | 0.487 ± 0.008 | 0.830 ± 0.000 | 0.382 ± 0.004 | 0.879 ± 0.001 | 0.940 ± 0.000 | 0.113 ± 0.000 | 0.052 ± 0.000 |
| HistGradientBoosting (tanlandi) | 0.346 ± 0.000 | 0.821 ± 0.000 | 0.486 ± 0.000 | 0.832 ± 0.000 | 0.385 ± 0.000 | 0.882 ± 0.000 | 0.941 ± 0.000 | 0.113 ± 0.000 | 0.049 ± 0.000 |
| LightGBM | 0.361 ± 0.006 | 0.786 ± 0.014 | 0.495 ± 0.004 | 0.834 ± 0.001 | 0.390 ± 0.003 | 0.881 ± 0.001 | 0.942 ± 0.000 | 0.112 ± 0.000 | 0.047 ± 0.001 |

Tanlangan modelda boshqa tartib (xavf): Recall@20%Effort 0.195, Popt 0.673.

Avvalgi ilova modeli (asl belgilar, Kamei LR) shu testda: AUC 0.747, F1 0.434, Recall@20%Effort 0.005, Popt 0.249, Brier 0.271, ECE 0.357.

Bazaviy usul "eng kichik commit birinchi" (o'qitishsiz): AUC 0.292, Recall@20%Effort 0.815, Popt 0.916.

**Kalibrlash (seed 0, test):**

- Platt: a = 0.978, b = -1.185
- O'rtacha bashorat: kalibrlashsiz 0.391, kalibrlangan 0.219; haqiqiy xatoli ulush 0.170
- Brier: 0.176 → 0.113; ECE: 0.221 → 0.049

| Oraliq | n | bashorat (kalibrlangan) | haqiqiy ulush |
| --- | --- | --- | --- |
| 0.0-0.1 | 5741 | 0.037 | 0.020 |
| 0.1-0.2 | 2056 | 0.148 | 0.109 |
| 0.2-0.3 | 1754 | 0.249 | 0.198 |
| 0.3-0.4 | 1576 | 0.348 | 0.271 |
| 0.4-0.5 | 1101 | 0.447 | 0.330 |
| 0.5-0.6 | 712 | 0.547 | 0.441 |
| 0.6-0.7 | 458 | 0.644 | 0.539 |
| 0.7-0.8 | 217 | 0.746 | 0.645 |
| 0.8-0.9 | 147 | 0.843 | 0.735 |
| 0.9-1.0 | 73 | 0.923 | 0.918 |

Chegara (validatsiya F1, kalibrlangan shkalada): 0.225
