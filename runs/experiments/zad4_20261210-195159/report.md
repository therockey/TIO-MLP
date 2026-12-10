# Raport z eksperymentów — MNIST MLP

## Konfiguracja bazowa

- MLP 784 -> 256 -> 128 -> 10 | aktywacja=relu, dropout=0, batchnorm=False | optymalizator=adam, lr=0.001, weight_decay=0.0001, scheduler=none | epochs=15, batch_size=64, augment=none
- podział: walidacja=5000, ziarno podziału=42
- liczba powtórzeń na wariant: 3

Model jest wybierany na podstawie walidacyjnego macro-F1, a wszystkie
podane niżej metryki są liczone na **nietkniętym zbiorze testowym**.
Wartości to średnia ± odchylenie standardowe po powtórzeniach.

## Zestawy eksperymentów

### architecture

| Wariant | Konfiguracja | Accuracy (test) | Macro-F1 (test) | Czas / uruchomienie |
|---|---|---|---|---|
| 512-256 | hidden=512-256, akt=relu, opt=adam, lr=0.001, bs=64, dropout=0, bn=False, aug=none | 97.97% ± 0.05 pp | 97.96% ± 0.06 pp | 39.3 s |
| 256-128-64 | hidden=256-128-64, akt=relu, opt=adam, lr=0.001, bs=64, dropout=0, bn=False, aug=none | 97.97% ± 0.13 pp | 97.95% ± 0.13 pp | 42.8 s |
| 256-128 | hidden=256-128, akt=relu, opt=adam, lr=0.001, bs=64, dropout=0, bn=False, aug=none | 97.79% ± 0.11 pp | 97.77% ± 0.12 pp | 39.6 s |
| 128 | hidden=128, akt=relu, opt=adam, lr=0.001, bs=64, dropout=0, bn=False, aug=none | 97.69% ± 0.10 pp | 97.67% ± 0.09 pp | 37.9 s |
| 64 | hidden=64, akt=relu, opt=adam, lr=0.001, bs=64, dropout=0, bn=False, aug=none | 97.30% ± 0.16 pp | 97.27% ± 0.16 pp | 37.8 s |

![Porównanie architecture](comparison_architecture.png)

Najlepszy wariant: **512-256** (macro-F1 97.96% ± 0.06 pp). Różnica macro-F1 między najlepszym i najgorszym wariantem: **0.69 pp**.

### activation

| Wariant | Konfiguracja | Accuracy (test) | Macro-F1 (test) | Czas / uruchomienie |
|---|---|---|---|---|
| gelu | hidden=256-128, akt=gelu, opt=adam, lr=0.001, bs=64, dropout=0, bn=False, aug=none | 97.89% ± 0.13 pp | 97.88% ± 0.13 pp | 63.6 s |
| sigmoid | hidden=256-128, akt=sigmoid, opt=adam, lr=0.001, bs=64, dropout=0, bn=False, aug=none | 97.87% ± 0.10 pp | 97.85% ± 0.11 pp | 69.4 s |
| relu | hidden=256-128, akt=relu, opt=adam, lr=0.001, bs=64, dropout=0, bn=False, aug=none | 97.79% ± 0.11 pp | 97.77% ± 0.12 pp | 40.3 s |
| leaky_relu | hidden=256-128, akt=leaky_relu, opt=adam, lr=0.001, bs=64, dropout=0, bn=False, aug=none | 97.70% ± 0.10 pp | 97.68% ± 0.10 pp | 61.2 s |
| tanh | hidden=256-128, akt=tanh, opt=adam, lr=0.001, bs=64, dropout=0, bn=False, aug=none | 97.57% ± 0.08 pp | 97.55% ± 0.08 pp | 61.1 s |

![Porównanie activation](comparison_activation.png)

Najlepszy wariant: **gelu** (macro-F1 97.88% ± 0.13 pp). Różnica macro-F1 między najlepszym i najgorszym wariantem: **0.32 pp**.

### optimizer

| Wariant | Konfiguracja | Accuracy (test) | Macro-F1 (test) | Czas / uruchomienie |
|---|---|---|---|---|
| adamw | hidden=256-128, akt=relu, opt=adamw, lr=0.001, bs=64, dropout=0, bn=False, aug=none | 97.89% ± 0.09 pp | 97.87% ± 0.09 pp | 57.1 s |
| sgd_momentum_lr0.05 | hidden=256-128, akt=relu, opt=sgd, lr=0.05, bs=64, dropout=0, bn=False, aug=none | 97.84% ± 0.13 pp | 97.82% ± 0.13 pp | 71.3 s |
| adam | hidden=256-128, akt=relu, opt=adam, lr=0.001, bs=64, dropout=0, bn=False, aug=none | 97.79% ± 0.11 pp | 97.77% ± 0.12 pp | 71.8 s |

![Porównanie optimizer](comparison_optimizer.png)

Najlepszy wariant: **adamw** (macro-F1 97.87% ± 0.09 pp). Różnica macro-F1 między najlepszym i najgorszym wariantem: **0.10 pp**.

### learning_rate

| Wariant | Konfiguracja | Accuracy (test) | Macro-F1 (test) | Czas / uruchomienie |
|---|---|---|---|---|
| lr3e-4 | hidden=256-128, akt=relu, opt=adam, lr=0.0003, bs=64, dropout=0, bn=False, aug=none | 97.95% ± 0.09 pp | 97.93% ± 0.09 pp | 69.7 s |
| lr1e-3 | hidden=256-128, akt=relu, opt=adam, lr=0.001, bs=64, dropout=0, bn=False, aug=none | 97.79% ± 0.11 pp | 97.77% ± 0.12 pp | 73.5 s |
| lr1e-4 | hidden=256-128, akt=relu, opt=adam, lr=0.0001, bs=64, dropout=0, bn=False, aug=none | 97.79% ± 0.13 pp | 97.77% ± 0.14 pp | 54.6 s |
| lr3e-3 | hidden=256-128, akt=relu, opt=adam, lr=0.003, bs=64, dropout=0, bn=False, aug=none | 97.26% ± 0.15 pp | 97.24% ± 0.15 pp | 72.3 s |
| lr1e-2 | hidden=256-128, akt=relu, opt=adam, lr=0.01, bs=64, dropout=0, bn=False, aug=none | 95.73% ± 0.34 pp | 95.69% ± 0.34 pp | 67.4 s |

![Porównanie learning_rate](comparison_learning_rate.png)

Najlepszy wariant: **lr3e-4** (macro-F1 97.93% ± 0.09 pp). Różnica macro-F1 między najlepszym i najgorszym wariantem: **2.24 pp**.

### batch_size

| Wariant | Konfiguracja | Accuracy (test) | Macro-F1 (test) | Czas / uruchomienie |
|---|---|---|---|---|
| bs256 | hidden=256-128, akt=relu, opt=adam, lr=0.001, bs=256, dropout=0, bn=False, aug=none | 97.92% ± 0.22 pp | 97.90% ± 0.22 pp | 24.1 s |
| bs128 | hidden=256-128, akt=relu, opt=adam, lr=0.001, bs=128, dropout=0, bn=False, aug=none | 97.89% ± 0.13 pp | 97.87% ± 0.13 pp | 30.0 s |
| bs64 | hidden=256-128, akt=relu, opt=adam, lr=0.001, bs=64, dropout=0, bn=False, aug=none | 97.79% ± 0.11 pp | 97.77% ± 0.12 pp | 49.3 s |
| bs32 | hidden=256-128, akt=relu, opt=adam, lr=0.001, bs=32, dropout=0, bn=False, aug=none | 97.68% ± 0.09 pp | 97.66% ± 0.09 pp | 127.0 s |

![Porównanie batch_size](comparison_batch_size.png)

Najlepszy wariant: **bs256** (macro-F1 97.90% ± 0.22 pp). Różnica macro-F1 między najlepszym i najgorszym wariantem: **0.24 pp**.

### augmentation

| Wariant | Konfiguracja | Accuracy (test) | Macro-F1 (test) | Czas / uruchomienie |
|---|---|---|---|---|
| affine | hidden=256-128, akt=relu, opt=adam, lr=0.001, bs=64, dropout=0, bn=False, aug=affine | 98.22% ± 0.16 pp | 98.21% ± 0.16 pp | 49.8 s |
| rotation | hidden=256-128, akt=relu, opt=adam, lr=0.001, bs=64, dropout=0, bn=False, aug=rotation | 98.11% ± 0.09 pp | 98.10% ± 0.08 pp | 46.4 s |
| none | hidden=256-128, akt=relu, opt=adam, lr=0.001, bs=64, dropout=0, bn=False, aug=none | 97.79% ± 0.11 pp | 97.77% ± 0.12 pp | 47.9 s |

![Porównanie augmentation](comparison_augmentation.png)

Najlepszy wariant: **affine** (macro-F1 98.21% ± 0.16 pp). Różnica macro-F1 między najlepszym i najgorszym wariantem: **0.44 pp**.

## Wnioski automatyczne

- Najlepszy wynik w całym badaniu: **augmentation / affine** — accuracy 98.22% ± 0.16 pp, macro-F1 98.21% ± 0.16 pp.
- Różnice mniejsze niż około 0,2–0,3 pp należy traktować ostrożnie; przy pojedynczym ziarnie mogą wynikać z wariancji inicjalizacji i kolejności danych.
- Pełne, szczegółowe metryki (precision/recall/F1 per klasa) oraz macierze pomyłek znajdują się w katalogach poszczególnych uruchomień (`metrics.json`).

## Pliki

- `runs.csv` — wyniki każdego uruchomienia (każde ziarno osobno),
- `summary.csv` — agregacja średnia ± odchylenie standardowe,
- `comparison_*.png` — wykresy porównawcze,
- `*/**/metrics.json` — metryki, macierz pomyłek i informacje o modelu.
