# Raport z eksperymentów — MNIST MLP / DNN

## Konfiguracja bazowa

- MLP 784 -> 256 -> 128 -> 10 | aktywacja=relu, dropout=0, batchnorm=False | optymalizator=adam, lr=0.001, weight_decay=0.0001, scheduler=none | epochs=20, batch_size=128, augment=none
- podział: walidacja=5000, ziarno podziału=42
- liczba powtórzeń na wariant: 3

Model jest wybierany na podstawie walidacyjnego macro-F1, a wszystkie
podane niżej metryki są liczone na **nietkniętym zbiorze testowym**.
Wartości to średnia ± odchylenie standardowe po powtórzeniach; precyzja,
czułość i F1 są uśrednione makro po klasach. „Gap train-val” to różnica
dokładności trening - walidacja w wybranej epoce (miara przeuczenia; przy
augmentacji dokładność treningowa jest liczona na zniekształconych obrazach).
Strata testowa przy label smoothing nie jest porównywalna z pozostałymi.

## Zestawy eksperymentów

### depth

| Wariant | Konfiguracja | Parametry | Accuracy | Precyzja | Czułość | Macro-F1 | Test loss | Najl. epoka | Gap train-val | Czas |
|---|---|---|---|---|---|---|---|---|---|---|
| 4L_bn_do0.2 | hidden=512-256-128-64, akt=relu, opt=adam, lr=0.001, bs=128, dropout=0.2, bn=True, aug=none | 576 970 | 98.39% ± 0.04 pp | 98.39% ± 0.03 pp | 98.38% ± 0.04 pp | 98.38% ± 0.04 pp | 0.0568 | 16.7 | 0.12 pp | 51 s |
| 2L_bn_do0.2 | hidden=256-128, akt=relu, opt=adam, lr=0.001, bs=128, dropout=0.2, bn=True, aug=none | 235 914 | 98.20% ± 0.06 pp | 98.19% ± 0.06 pp | 98.18% ± 0.06 pp | 98.19% ± 0.06 pp | 0.0555 | 18.3 | 0.43 pp | 41 s |
| 6L_bn_do0.2 | hidden=512-512-256-256-128-64, akt=relu, opt=adam, lr=0.001, bs=128, dropout=0.2, bn=True, aug=none | 906 954 | 98.19% ± 0.01 pp | 98.19% ± 0.01 pp | 98.17% ± 0.02 pp | 98.18% ± 0.02 pp | 0.0671 | 13.7 | -0.14 pp | 56 s |
| 2L_plain | hidden=256-128, akt=relu, opt=adam, lr=0.001, bs=128, dropout=0, bn=False, aug=none | 235 146 | 98.06% ± 0.08 pp | 98.05% ± 0.07 pp | 98.03% ± 0.08 pp | 98.04% ± 0.08 pp | 0.0743 | 16.0 | 1.49 pp | 47 s |
| 6L_plain | hidden=512-512-256-256-128-64, akt=relu, opt=adam, lr=0.001, bs=128, dropout=0, bn=False, aug=none | 903 498 | 97.98% ± 0.05 pp | 97.98% ± 0.05 pp | 97.97% ± 0.05 pp | 97.97% ± 0.05 pp | 0.0807 | 14.3 | 0.99 pp | 44 s |
| 4L_plain | hidden=512-256-128-64, akt=relu, opt=adam, lr=0.001, bs=128, dropout=0, bn=False, aug=none | 575 050 | 97.95% ± 0.16 pp | 97.94% ± 0.16 pp | 97.93% ± 0.17 pp | 97.93% ± 0.17 pp | 0.0783 | 17.3 | 1.22 pp | 42 s |

![Porównanie depth](comparison_depth.png)

![Krzywe walidacyjne depth](curves_depth.png)

F1 per klasa (%, pogrubiona najsłabsza klasa wariantu):

| Wariant | F1 0 | F1 1 | F1 2 | F1 3 | F1 4 | F1 5 | F1 6 | F1 7 | F1 8 | F1 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| 4L_bn_do0.2 | 98.83 | 99.19 | 98.42 | 98.27 | 98.19 | 98.26 | 98.66 | 98.18 | 98.25 | **97.59** |
| 2L_bn_do0.2 | 98.63 | 99.11 | 98.11 | 97.99 | 98.10 | 98.20 | 98.48 | 97.81 | 97.91 | **97.54** |
| 6L_bn_do0.2 | 98.42 | 99.03 | 98.30 | 98.07 | 98.22 | 98.27 | 98.40 | 97.77 | 97.76 | **97.56** |
| 2L_plain | 98.83 | 99.18 | 98.20 | 98.01 | 97.75 | 97.70 | 98.00 | 97.94 | 97.59 | **97.18** |
| 6L_plain | 98.56 | 98.98 | 97.91 | 98.05 | 97.83 | 97.83 | 97.97 | 97.55 | 97.58 | **97.43** |
| 4L_plain | 98.83 | 99.10 | 97.63 | 97.68 | 97.81 | 97.77 | 98.24 | 97.77 | 97.34 | **97.16** |

Najlepszy wariant: **4L_bn_do0.2** (macro-F1 98.38% ± 0.04 pp). Różnica macro-F1 między najlepszym i najgorszym wariantem: **0.45 pp**.

Macierz pomyłek najlepszego wariantu (suma po ziarnach): średnio 161 błędów na model; najczęstsze pomyłki: 9→4 (11.0), 4→9 (8.3), 7→2 (6.7), 5→3 (5.3), 2→7 (5.0).

![Macierz pomyłek depth](confusion_depth_best.png)

### regularization

| Wariant | Konfiguracja | Parametry | Accuracy | Precyzja | Czułość | Macro-F1 | Test loss | Najl. epoka | Gap train-val | Czas |
|---|---|---|---|---|---|---|---|---|---|---|
| bn_do0.2 | hidden=512-512-256-256-128-64, akt=relu, opt=adam, lr=0.001, bs=128, dropout=0.2, bn=True, aug=none | 906 954 | 98.19% ± 0.01 pp | 98.19% ± 0.01 pp | 98.17% ± 0.02 pp | 98.18% ± 0.02 pp | 0.0671 | 13.7 | -0.14 pp | 56 s |
| do0.2 | hidden=512-512-256-256-128-64, akt=relu, opt=adam, lr=0.001, bs=128, dropout=0.2, bn=False, aug=none | 903 498 | 98.01% ± 0.08 pp | 98.01% ± 0.08 pp | 97.99% ± 0.08 pp | 98.00% ± 0.08 pp | 0.0832 | 17.0 | 0.36 pp | 45 s |
| none | hidden=512-512-256-256-128-64, akt=relu, opt=adam, lr=0.001, bs=128, dropout=0, bn=False, aug=none | 903 498 | 97.98% ± 0.05 pp | 97.98% ± 0.05 pp | 97.97% ± 0.05 pp | 97.97% ± 0.05 pp | 0.0807 | 14.3 | 0.99 pp | 44 s |
| bn | hidden=512-512-256-256-128-64, akt=relu, opt=adam, lr=0.001, bs=128, dropout=0, bn=True, aug=none | 906 954 | 97.95% ± 0.06 pp | 97.96% ± 0.05 pp | 97.92% ± 0.07 pp | 97.93% ± 0.06 pp | 0.0672 | 14.3 | 0.85 pp | 46 s |
| do0.5 | hidden=512-512-256-256-128-64, akt=relu, opt=adam, lr=0.001, bs=128, dropout=0.5, bn=False, aug=none | 903 498 | 96.78% ± 0.09 pp | 96.80% ± 0.10 pp | 96.75% ± 0.10 pp | 96.76% ± 0.10 pp | 0.1428 | 19.0 | -2.42 pp | 41 s |

![Porównanie regularization](comparison_regularization.png)

![Krzywe walidacyjne regularization](curves_regularization.png)

F1 per klasa (%, pogrubiona najsłabsza klasa wariantu):

| Wariant | F1 0 | F1 1 | F1 2 | F1 3 | F1 4 | F1 5 | F1 6 | F1 7 | F1 8 | F1 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| bn_do0.2 | 98.42 | 99.03 | 98.30 | 98.07 | 98.22 | 98.27 | 98.40 | 97.77 | 97.76 | **97.56** |
| do0.2 | 98.81 | 98.83 | 98.07 | 97.67 | 97.97 | 97.95 | 98.44 | 97.62 | 97.36 | **97.26** |
| none | 98.56 | 98.98 | 97.91 | 98.05 | 97.83 | 97.83 | 97.97 | 97.55 | 97.58 | **97.43** |
| bn | 98.59 | 99.02 | 97.90 | 97.92 | 98.20 | 97.60 | 98.03 | 97.39 | 97.51 | **97.19** |
| do0.5 | 98.13 | 97.65 | 97.44 | 96.88 | 97.00 | 96.73 | 97.80 | 96.28 | 95.11 | **94.61** |

Najlepszy wariant: **bn_do0.2** (macro-F1 98.18% ± 0.02 pp). Różnica macro-F1 między najlepszym i najgorszym wariantem: **1.42 pp**.

Macierz pomyłek najlepszego wariantu (suma po ziarnach): średnio 181 błędów na model; najczęstsze pomyłki: 9→4 (9.3), 4→9 (9.0), 2→7 (7.3), 5→3 (6.7), 7→1 (6.0).

![Macierz pomyłek regularization](confusion_regularization_best.png)

### activation_deep

| Wariant | Konfiguracja | Parametry | Accuracy | Precyzja | Czułość | Macro-F1 | Test loss | Najl. epoka | Gap train-val | Czas |
|---|---|---|---|---|---|---|---|---|---|---|
| relu | hidden=512-512-256-256-128-64, akt=relu, opt=adam, lr=0.001, bs=128, dropout=0.2, bn=True, aug=none | 906 954 | 98.19% ± 0.01 pp | 98.19% ± 0.01 pp | 98.17% ± 0.02 pp | 98.18% ± 0.02 pp | 0.0671 | 13.7 | -0.14 pp | 56 s |
| gelu | hidden=512-512-256-256-128-64, akt=gelu, opt=adam, lr=0.001, bs=128, dropout=0.2, bn=True, aug=none | 906 954 | 98.19% ± 0.12 pp | 98.18% ± 0.12 pp | 98.17% ± 0.13 pp | 98.18% ± 0.13 pp | 0.0620 | 16.3 | 0.12 pp | 48 s |
| silu | hidden=512-512-256-256-128-64, akt=silu, opt=adam, lr=0.001, bs=128, dropout=0.2, bn=True, aug=none | 906 954 | 98.10% ± 0.05 pp | 98.09% ± 0.05 pp | 98.08% ± 0.05 pp | 98.09% ± 0.05 pp | 0.0622 | 17.0 | -0.12 pp | 48 s |
| elu | hidden=512-512-256-256-128-64, akt=elu, opt=adam, lr=0.001, bs=128, dropout=0.2, bn=True, aug=none | 906 954 | 97.62% ± 0.19 pp | 97.63% ± 0.18 pp | 97.60% ± 0.19 pp | 97.61% ± 0.19 pp | 0.0764 | 17.7 | -0.62 pp | 48 s |
| tanh | hidden=512-512-256-256-128-64, akt=tanh, opt=adam, lr=0.001, bs=128, dropout=0.2, bn=True, aug=none | 906 954 | 97.61% ± 0.08 pp | 97.62% ± 0.08 pp | 97.58% ± 0.07 pp | 97.59% ± 0.08 pp | 0.0811 | 18.0 | -0.48 pp | 48 s |
| sigmoid | hidden=512-512-256-256-128-64, akt=sigmoid, opt=adam, lr=0.001, bs=128, dropout=0.2, bn=True, aug=none | 906 954 | 97.19% ± 0.07 pp | 97.19% ± 0.07 pp | 97.17% ± 0.08 pp | 97.17% ± 0.08 pp | 0.0932 | 19.0 | -3.12 pp | 48 s |

![Porównanie activation_deep](comparison_activation_deep.png)

![Krzywe walidacyjne activation_deep](curves_activation_deep.png)

F1 per klasa (%, pogrubiona najsłabsza klasa wariantu):

| Wariant | F1 0 | F1 1 | F1 2 | F1 3 | F1 4 | F1 5 | F1 6 | F1 7 | F1 8 | F1 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| relu | 98.42 | 99.03 | 98.30 | 98.07 | 98.22 | 98.27 | 98.40 | 97.77 | 97.76 | **97.56** |
| gelu | 98.75 | 99.09 | 97.92 | 97.99 | 98.34 | 97.99 | 98.34 | 97.88 | 97.74 | **97.71** |
| silu | 98.59 | 99.12 | 98.22 | 97.75 | 97.99 | 98.18 | 98.12 | 97.68 | 97.73 | **97.47** |
| elu | 98.35 | 98.84 | 97.04 | 97.38 | 98.00 | 97.42 | 97.97 | 97.12 | 97.07 | **96.93** |
| tanh | 98.24 | 98.92 | 97.47 | 97.42 | 97.41 | 97.44 | 97.85 | 97.04 | 97.23 | **96.87** |
| sigmoid | 98.06 | 98.68 | 97.06 | 97.11 | 97.23 | 97.16 | 97.45 | 96.48 | 96.45 | **96.02** |

Najlepszy wariant: **relu** (macro-F1 98.18% ± 0.02 pp). Różnica macro-F1 między najlepszym i najgorszym wariantem: **1.01 pp**.

Macierz pomyłek najlepszego wariantu (suma po ziarnach): średnio 181 błędów na model; najczęstsze pomyłki: 9→4 (9.3), 4→9 (9.0), 2→7 (7.3), 5→3 (6.7), 7→1 (6.0).

![Macierz pomyłek activation_deep](confusion_activation_deep_best.png)

### training_strategy

| Wariant | Konfiguracja | Parametry | Accuracy | Precyzja | Czułość | Macro-F1 | Test loss | Najl. epoka | Gap train-val | Czas |
|---|---|---|---|---|---|---|---|---|---|---|
| cosine | hidden=512-512-256-256-128-64, akt=relu, opt=adam, lr=0.001, bs=128, dropout=0.2, bn=True, aug=none, sched=cosine | 906 954 | 98.66% ± 0.05 pp | 98.66% ± 0.05 pp | 98.65% ± 0.05 pp | 98.65% ± 0.05 pp | 0.0506 | 19.0 | 0.79 pp | 48 s |
| plateau | hidden=512-512-256-256-128-64, akt=relu, opt=adam, lr=0.001, bs=128, dropout=0.2, bn=True, aug=none, sched=plateau | 906 954 | 98.60% ± 0.09 pp | 98.60% ± 0.09 pp | 98.58% ± 0.09 pp | 98.59% ± 0.09 pp | 0.0537 | 18.3 | 0.59 pp | 48 s |
| label_smoothing0.1 | hidden=512-512-256-256-128-64, akt=relu, opt=adam, lr=0.001, bs=128, dropout=0.2, bn=True, aug=none, ls=0.1 | 906 954 | 98.21% ± 0.12 pp | 98.20% ± 0.12 pp | 98.19% ± 0.13 pp | 98.19% ± 0.12 pp | 0.5482 | 17.7 | 0.00 pp | 51 s |
| constant_lr | hidden=512-512-256-256-128-64, akt=relu, opt=adam, lr=0.001, bs=128, dropout=0.2, bn=True, aug=none | 906 954 | 98.19% ± 0.01 pp | 98.19% ± 0.01 pp | 98.17% ± 0.02 pp | 98.18% ± 0.02 pp | 0.0671 | 13.7 | -0.14 pp | 56 s |

![Porównanie training_strategy](comparison_training_strategy.png)

![Krzywe walidacyjne training_strategy](curves_training_strategy.png)

F1 per klasa (%, pogrubiona najsłabsza klasa wariantu):

| Wariant | F1 0 | F1 1 | F1 2 | F1 3 | F1 4 | F1 5 | F1 6 | F1 7 | F1 8 | F1 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| cosine | 98.85 | 99.30 | 98.69 | 98.63 | 98.54 | 98.73 | 98.66 | **98.17** | 98.75 | 98.24 |
| plateau | 99.03 | 99.27 | 98.59 | 98.61 | 98.46 | 98.65 | 98.56 | 98.25 | 98.29 | **98.17** |
| label_smoothing0.1 | 98.61 | 99.08 | 98.35 | 98.16 | 98.01 | 98.03 | 98.41 | 98.03 | 97.74 | **97.51** |
| constant_lr | 98.42 | 99.03 | 98.30 | 98.07 | 98.22 | 98.27 | 98.40 | 97.77 | 97.76 | **97.56** |

Najlepszy wariant: **cosine** (macro-F1 98.65% ± 0.05 pp). Różnica macro-F1 między najlepszym i najgorszym wariantem: **0.47 pp**.

Macierz pomyłek najlepszego wariantu (suma po ziarnach): średnio 134 błędów na model; najczęstsze pomyłki: 4→9 (9.0), 7→2 (6.7), 5→3 (6.0), 2→7 (5.0), 9→4 (5.0).

![Macierz pomyłek training_strategy](confusion_training_strategy_best.png)

### dnn_vs_mlp

| Wariant | Konfiguracja | Parametry | Accuracy | Precyzja | Czułość | Macro-F1 | Test loss | Najl. epoka | Gap train-val | Czas |
|---|---|---|---|---|---|---|---|---|---|---|
| dnn_affine | hidden=512-512-256-256-128-64, akt=relu, opt=adam, lr=0.001, bs=128, dropout=0.2, bn=True, aug=affine | 906 954 | 98.57% ± 0.02 pp | 98.57% ± 0.02 pp | 98.54% ± 0.03 pp | 98.55% ± 0.03 pp | 0.0467 | 17.7 | -3.17 pp | 53 s |
| mlp_affine | hidden=256-128, akt=relu, opt=adam, lr=0.001, bs=128, dropout=0, bn=False, aug=affine | 235 146 | 98.43% ± 0.01 pp | 98.43% ± 0.02 pp | 98.42% ± 0.01 pp | 98.42% ± 0.01 pp | 0.0480 | 17.3 | -1.41 pp | 39 s |
| dnn | hidden=512-512-256-256-128-64, akt=relu, opt=adam, lr=0.001, bs=128, dropout=0.2, bn=True, aug=none | 906 954 | 98.19% ± 0.01 pp | 98.19% ± 0.01 pp | 98.17% ± 0.02 pp | 98.18% ± 0.02 pp | 0.0671 | 13.7 | -0.14 pp | 56 s |
| mlp | hidden=256-128, akt=relu, opt=adam, lr=0.001, bs=128, dropout=0, bn=False, aug=none | 235 146 | 98.06% ± 0.08 pp | 98.05% ± 0.07 pp | 98.03% ± 0.08 pp | 98.04% ± 0.08 pp | 0.0743 | 16.0 | 1.49 pp | 47 s |

![Porównanie dnn_vs_mlp](comparison_dnn_vs_mlp.png)

![Krzywe walidacyjne dnn_vs_mlp](curves_dnn_vs_mlp.png)

F1 per klasa (%, pogrubiona najsłabsza klasa wariantu):

| Wariant | F1 0 | F1 1 | F1 2 | F1 3 | F1 4 | F1 5 | F1 6 | F1 7 | F1 8 | F1 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| dnn_affine | 99.05 | 99.44 | 98.62 | 98.31 | 98.57 | 98.19 | 98.82 | 98.15 | 98.43 | **97.96** |
| mlp_affine | 99.15 | 99.44 | 98.47 | 98.48 | 98.39 | 98.14 | 98.75 | 97.83 | 98.07 | **97.48** |
| dnn | 98.42 | 99.03 | 98.30 | 98.07 | 98.22 | 98.27 | 98.40 | 97.77 | 97.76 | **97.56** |
| mlp | 98.83 | 99.18 | 98.20 | 98.01 | 97.75 | 97.70 | 98.00 | 97.94 | 97.59 | **97.18** |

Najlepszy wariant: **dnn_affine** (macro-F1 98.55% ± 0.03 pp). Różnica macro-F1 między najlepszym i najgorszym wariantem: **0.52 pp**.

Macierz pomyłek najlepszego wariantu (suma po ziarnach): średnio 143 błędów na model; najczęstsze pomyłki: 5→3 (11.3), 4→9 (9.3), 7→2 (9.0), 9→4 (8.3), 9→7 (8.3).

![Macierz pomyłek dnn_vs_mlp](confusion_dnn_vs_mlp_best.png)

## Wnioski automatyczne

- Najlepszy wynik w całym badaniu: **training_strategy / cosine** — accuracy 98.66% ± 0.05 pp, macro-F1 98.65% ± 0.05 pp.
- Różnice mniejsze niż około 0,2–0,3 pp należy traktować ostrożnie; przy pojedynczym ziarnie mogą wynikać z wariancji inicjalizacji i kolejności danych.
- Pełne, szczegółowe metryki (precision/recall/F1 per klasa) oraz macierze pomyłek znajdują się w katalogach poszczególnych uruchomień (`metrics.json`).

## Pliki

- `runs.csv` — wyniki każdego uruchomienia (każde ziarno osobno),
- `summary.csv` — agregacja średnia ± odchylenie standardowe,
- `comparison_*.png` — wykresy porównawcze, `curves_*.png` — krzywe walidacyjne,
- `confusion_*_best.png` — macierz pomyłek najlepszego wariantu zestawu,
- `*/**/metrics.json` — metryki, macierz pomyłek i informacje o modelu.
