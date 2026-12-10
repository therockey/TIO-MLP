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

### final

| Wariant | Konfiguracja | Parametry | Accuracy | Precyzja | Czułość | Macro-F1 | Test loss | Najl. epoka | Gap train-val | Czas |
|---|---|---|---|---|---|---|---|---|---|---|
| dnn_affine_cosine | hidden=512-512-256-256-128-64, akt=relu, opt=adam, lr=0.001, bs=128, dropout=0.2, bn=True, aug=affine, sched=cosine | 906 954 | 98.98% ± 0.04 pp | 98.98% ± 0.05 pp | 98.96% ± 0.04 pp | 98.97% ± 0.04 pp | 0.0320 | 19.3 | -2.24 pp | 56 s |
| mlp_affine_cosine | hidden=256-128, akt=relu, opt=adam, lr=0.001, bs=128, dropout=0, bn=False, aug=affine, sched=cosine | 235 146 | 98.88% ± 0.09 pp | 98.88% ± 0.09 pp | 98.87% ± 0.09 pp | 98.87% ± 0.09 pp | 0.0353 | 19.7 | -0.60 pp | 41 s |

![Porównanie final](comparison_final.png)

![Krzywe walidacyjne final](curves_final.png)

F1 per klasa (%, pogrubiona najsłabsza klasa wariantu):

| Wariant | F1 0 | F1 1 | F1 2 | F1 3 | F1 4 | F1 5 | F1 6 | F1 7 | F1 8 | F1 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| dnn_affine_cosine | 99.35 | 99.59 | 99.05 | 98.88 | 98.83 | 98.80 | 99.10 | 98.58 | 98.96 | **98.56** |
| mlp_affine_cosine | 99.32 | 99.56 | 98.82 | 99.04 | 98.78 | 98.86 | 98.99 | 98.43 | 98.60 | **98.33** |

Najlepszy wariant: **dnn_affine_cosine** (macro-F1 98.97% ± 0.04 pp). Różnica macro-F1 między najlepszym i najgorszym wariantem: **0.10 pp**.

Macierz pomyłek najlepszego wariantu (suma po ziarnach): średnio 102 błędów na model; najczęstsze pomyłki: 5→3 (8.0), 4→9 (7.0), 7→2 (7.0), 9→4 (6.7), 9→7 (5.0).

![Macierz pomyłek final](confusion_final_best.png)

## Wnioski automatyczne

- Najlepszy wynik w całym badaniu: **final / dnn_affine_cosine** — accuracy 98.98% ± 0.04 pp, macro-F1 98.97% ± 0.04 pp.
- Różnice mniejsze niż około 0,2–0,3 pp należy traktować ostrożnie; przy pojedynczym ziarnie mogą wynikać z wariancji inicjalizacji i kolejności danych.
- Pełne, szczegółowe metryki (precision/recall/F1 per klasa) oraz macierze pomyłek znajdują się w katalogach poszczególnych uruchomień (`metrics.json`).

## Pliki

- `runs.csv` — wyniki każdego uruchomienia (każde ziarno osobno),
- `summary.csv` — agregacja średnia ± odchylenie standardowe,
- `comparison_*.png` — wykresy porównawcze, `curves_*.png` — krzywe walidacyjne,
- `confusion_*_best.png` — macierz pomyłek najlepszego wariantu zestawu,
- `*/**/metrics.json` — metryki, macierz pomyłek i informacje o modelu.
