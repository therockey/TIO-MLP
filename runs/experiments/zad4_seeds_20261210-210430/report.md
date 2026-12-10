# Raport z eksperymentów — MNIST MLP

## Konfiguracja bazowa

- MLP 784 -> 256 -> 128 -> 10 | aktywacja=relu, dropout=0, batchnorm=False | optymalizator=adam, lr=0.001, weight_decay=0.0001, scheduler=none | epochs=15, batch_size=64, augment=none
- podział: walidacja=5000, ziarno podziału=42
- liczba powtórzeń na wariant: 10

Model jest wybierany na podstawie walidacyjnego macro-F1, a wszystkie
podane niżej metryki są liczone na **nietkniętym zbiorze testowym**.
Wartości to średnia ± odchylenie standardowe po powtórzeniach.

## Zestawy eksperymentów

### seeds

| Wariant | Konfiguracja | Accuracy (test) | Macro-F1 (test) | Czas / uruchomienie |
|---|---|---|---|---|
| baseline | hidden=256-128, akt=relu, opt=adam, lr=0.001, bs=64, dropout=0, bn=False, aug=none | 97.85% ± 0.12 pp | 97.83% ± 0.12 pp | 42.2 s |

![Porównanie seeds](comparison_seeds.png)

Najlepszy wariant: **baseline** (macro-F1 97.83% ± 0.12 pp). Różnica macro-F1 między najlepszym i najgorszym wariantem: **0.00 pp**.

## Wnioski automatyczne

- Najlepszy wynik w całym badaniu: **seeds / baseline** — accuracy 97.85% ± 0.12 pp, macro-F1 97.83% ± 0.12 pp.
- Różnice mniejsze niż około 0,2–0,3 pp należy traktować ostrożnie; przy pojedynczym ziarnie mogą wynikać z wariancji inicjalizacji i kolejności danych.
- Pełne, szczegółowe metryki (precision/recall/F1 per klasa) oraz macierze pomyłek znajdują się w katalogach poszczególnych uruchomień (`metrics.json`).

## Pliki

- `runs.csv` — wyniki każdego uruchomienia (każde ziarno osobno),
- `summary.csv` — agregacja średnia ± odchylenie standardowe,
- `comparison_*.png` — wykresy porównawcze,
- `*/**/metrics.json` — metryki, macierz pomyłek i informacje o modelu.
