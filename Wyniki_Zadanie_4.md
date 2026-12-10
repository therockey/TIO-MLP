# Zadanie 4: wyniki eksperymentów (MLP, MNIST)

Problem: **klasyfikacja cyfr MNIST** (problem nr 2 z listy), czyli 10 klas, obrazy 28×28 w odcieniach szarości.
Implementacja: pakiet `tio_mlp` (PyTorch), uruchamiany przez `run.py`.

## 1. Przygotowanie danych

| Element | Realizacja |
|---|---|
| Źródło | oryginalne pliki IDX MNIST (te same dane co `mnist-in-csv` z Kaggle), 60 000 train + 10 000 test |
| Czyszczenie / kontrola | sprawdzenie kształtu (28×28), zakresu pikseli [0, 255] i etykiet [0, 9]. Braków danych nie ma (zbiór jest kompletny) |
| Podział | stratyfikowany podział oficjalnego zbioru treningowego na **55 000 train / 5 000 val** (stałe `split_seed=42`). Oficjalne **10 000 test** nie jest używane do wyboru modelu |
| Normalizacja | standaryzacja `(x/255 − μ)/σ`, gdzie μ = 0,1307 i σ = 0,3081 policzono **wyłącznie na części treningowej** (bez wycieku informacji) |
| Augmentacja | opcjonalna, tylko na zbiorze treningowym: `RandomAffine` (±10°, przesunięcie ±10%, skala 0,95–1,05) albo `RandomRotation` (±10°). Jej wpływ zbadano w eksperymencie (pkt 4.6) |

## 2. Model i strategia uczenia (konfiguracja bazowa)

- **Architektura:** `784 → 256 → 128 → 10`, aktywacja ReLU, inicjalizacja Kaiming (He). 235 146 parametrów.
- **Funkcja straty:** entropia krzyżowa (`CrossEntropyLoss`, softmax wbudowany w stratę).
- **Optymalizator:** Adam, `lr = 1e-3`, `weight_decay = 1e-4`, batch 64, 15 epok, bez schedulera.
- **Wybór modelu:** zapamiętywana jest epoka z najwyższym **walidacyjnym macro-F1**, a metryki końcowe liczone są na zbiorze testowym.
- **Metryki:** accuracy, precyzja, czułość, F1 (macro i ważone), macierz pomyłek, metryki per klasa. Wszystkie zaimplementowane w `metrics.py`, bez użycia sklearn.

## 3. Metodyka eksperymentów

- Każdy wariant zmienia **jeden** hiperparametr względem konfiguracji bazowej. Wyjątek: SGD ma `lr=0.05`, bo przy `1e-3` uczyłby się zbyt wolno.
- Każdy wariant uruchomiono **3 razy** (ziarna 42, 1042, 2042). Ziarno zmienia inicjalizację wag i kolejność danych, a podział danych pozostaje ten sam.
- Model bazowy uruchomiono dodatkowo **10 razy** (zestaw `seeds`), aby oszacować naturalny rozrzut wyników.
- Wszystkie uruchomienia: 15 epok, GPU RTX 4070, `--num-workers 8`.
- Łącznie 75 + 10 = 85 treningów (ok. 77 min).

Polecenia:

```bash
python run.py experiment --suite architecture activation optimizer learning_rate batch_size augmentation \
    --repeats 3 --epochs 15 --num-workers 8 --experiment-name zad4
python run.py experiment --suite seeds --repeats 10 --epochs 15 --num-workers 8 --experiment-name zad4_seeds
```

Wyniki surowe są w `runs/experiments/zad4_*/` (`runs.csv`, `summary.csv`, `report.md`, a także `metrics.json` i `confusion_matrix.csv` dla każdego treningu). Katalog `runs/` jest w `.gitignore`, dlatego wykresy skopiowano do `docs/zad4/`.

**Jak czytać tabele:** wartości to średnia ± odchylenie standardowe z 3 ziaren, w %, na zbiorze testowym. „Gap” to różnica train acc − val acc w najlepszej epoce (miara przeuczenia).
Kolumna z czasem jest orientacyjna: ta sama konfiguracja bazowa trwała od 40 do 73 s zależnie od obciążenia maszyny. Wiarygodny jest tylko trend czasu w eksperymencie z batch size.

## 4. Wyniki

### 4.0 Powtarzalność: rozrzut modelu bazowego (10 ziaren)

| | Średnia | Odch. std. | Min | Max |
|---|---|---|---|---|
| Accuracy [%] | 97,85 | 0,12 | 97,70 | 98,07 |
| Macro-F1 [%] | 97,83 | 0,12 | 97,68 | 98,06 |

Najlepsza epoka wahała się od 10 do 15. Sama zmiana ziarna, przy identycznym modelu i danych, daje rozrzut **~0,4 pp** (min–max).
Wynika z tego, że przy 3 powtórzeniach **różnice średnich mniejsze niż ok. 0,2–0,25 pp nie są istotne**. Poniżej różnice mniejsze od tego progu traktujemy jako szum.

Program jest też w pełni deterministyczny: konfiguracja bazowa, uruchomiona niezależnie w każdym z 6 zestawów, dała za każdym razem identyczny wynik (97,79 ± 0,11).

### 4.1 Architektura (liczba warstw i neuronów)

| Wariant | Parametry | Accuracy | Precyzja | Czułość | F1 | Test loss | Najl. epoka | Gap |
|---|---|---|---|---|---|---|---|---|
| 64 | 50 890 | 97,30 ± 0,16 | 97,29 ± 0,18 | 97,27 ± 0,14 | 97,27 ± 0,16 | 0,0956 | 10,7 | 1,52 |
| 128 | 101 770 | 97,69 ± 0,10 | 97,68 ± 0,11 | 97,67 ± 0,07 | 97,67 ± 0,09 | 0,0826 | 10,7 | 1,53 |
| 256-128 (baza) | 235 146 | 97,79 ± 0,11 | 97,78 ± 0,12 | 97,77 ± 0,11 | 97,77 ± 0,12 | 0,0873 | 12,0 | 1,19 |
| 512-256 | 535 818 | **97,97 ± 0,05** | 97,96 ± 0,05 | 97,97 ± 0,06 | **97,96 ± 0,06** | 0,0743 | 13,7 | 1,12 |
| 256-128-64 | 242 762 | **97,97 ± 0,13** | 97,97 ± 0,14 | 97,94 ± 0,13 | 97,95 ± 0,13 | 0,0784 | 13,7 | 1,10 |

![architektura](docs/zad4/comparison_architecture.png)
![architektura - krzywe](docs/zad4/curves_architecture.png)

**Wnioski:**
- Pojemność sieci ma wyraźny, ale **szybko malejący** wpływ. Przejście z 64 na 128 neuronów daje +0,4 pp. Dalsze 2–5-krotne zwiększenie liczby parametrów daje już tylko +0,1–0,3 pp.
- Sieć `512-256` ma ponad 2× więcej parametrów niż `256-128-64`, a obie dają ten sam wynik. Trzecia warstwa (+3% parametrów) daje więc tyle samo co podwojenie szerokości.
- Większe sieci osiągają najlepszy wynik później (epoka ~14 wobec ~11), mają mniejszą stratę testową i nieco mniejszy gap. W tym zakresie większy model **nie przeucza się bardziej**, bo 55 000 przykładów wystarcza dla ~0,5 mln parametrów.

### 4.2 Funkcja aktywacji

| Wariant | Accuracy | F1 | Test loss | Najl. epoka | Gap |
|---|---|---|---|---|---|
| gelu | 97,89 ± 0,13 | 97,88 ± 0,13 | 0,0868 | 14,0 | 1,39 |
| sigmoid | 97,87 ± 0,10 | 97,85 ± 0,11 | **0,0670** | 12,3 | 1,26 |
| relu (baza) | 97,79 ± 0,11 | 97,77 ± 0,12 | 0,0873 | 12,0 | 1,19 |
| leaky_relu | 97,70 ± 0,10 | 97,68 ± 0,10 | 0,0797 | 9,7 | 1,07 |
| tanh | 97,57 ± 0,08 | 97,55 ± 0,08 | 0,0831 | 13,0 | 1,38 |

![aktywacje](docs/zad4/comparison_activation.png)

**Wnioski:**
- Różnice między ReLU, GELU, LeakyReLU i sigmoidą (≤ 0,2 pp) mieszczą się w szumie. Dla płytkiej sieci (2 warstwy ukryte) wybór aktywacji **nie jest krytyczny**.
- Sigmoida działa tu dobrze, wbrew obiegowej opinii. Problem zanikającego gradientu ujawnia się dopiero w głębszych sieciach. Pomaga też inicjalizacja Xaviera i optymalizator Adam, który skaluje kroki dla każdego parametru. Sigmoida ma przy tym najniższą stratę testową, czyli jest najlepiej skalibrowana.
- Tanh wypada najsłabiej (−0,22 pp względem ReLU, na granicy istotności).
- Do zadania 5 (głębsza sieć) warto porównać te same aktywacje ponownie, bo tam różnice powinny się powiększyć.

### 4.3 Optymalizator

| Wariant | Accuracy | F1 | Test loss | Najl. epoka |
|---|---|---|---|---|
| adamw (lr 1e-3) | 97,89 ± 0,09 | 97,87 ± 0,09 | 0,0996 | 13,7 |
| sgd + momentum 0,9 Nesterov (lr 0,05) | 97,84 ± 0,13 | 97,82 ± 0,13 | 0,0924 | 12,3 |
| adam (lr 1e-3, baza) | 97,79 ± 0,11 | 97,77 ± 0,12 | 0,0873 | 12,0 |

![optymalizatory](docs/zad4/comparison_optimizer.png)

**Wnioski:** przy dobrze dobranym `lr` wszystkie trzy optymalizatory dają **ten sam wynik** (różnice ≤ 0,1 pp, w szumie). Adam jest wygodniejszy, bo działa dobrze z domyślnym `lr=1e-3`. SGD wymaga dobrania `lr` około 50× większego, ale potem nie ustępuje Adamowi.

### 4.4 Współczynnik uczenia (Adam)

| Wariant | Accuracy | F1 | Test loss | Najl. epoka | Gap |
|---|---|---|---|---|---|
| 1e-4 | 97,79 ± 0,13 | 97,77 ± 0,14 | **0,0727** | 14,7 | 1,94 |
| 3e-4 | **97,95 ± 0,09** | **97,93 ± 0,09** | 0,0748 | 12,7 | 1,59 |
| 1e-3 (baza) | 97,79 ± 0,11 | 97,77 ± 0,12 | 0,0873 | 12,0 | 1,19 |
| 3e-3 | 97,26 ± 0,15 | 97,24 ± 0,15 | 0,0991 | 12,7 | 0,68 |
| 1e-2 | 95,73 ± 0,34 | 95,69 ± 0,34 | 0,1691 | 13,3 | 0,03 |

![lr](docs/zad4/comparison_learning_rate.png)
![lr - krzywe](docs/zad4/curves_learning_rate.png)

**Wnioski:** współczynnik uczenia ma **największy wpływ ze wszystkich badanych hiperparametrów** (rozpiętość 2,2 pp).
- **Za duży lr** (1e-2) daje niestabilne uczenie: oscylująca strata walidacyjna (0,20–0,25), wynik niższy o 2 pp i 3× większy rozrzut między ziarnami. Gap bliski zeru nie oznacza tu dobrej generalizacji, tylko **niedouczenie**: model nie dopasował się nawet do zbioru treningowego.
- **Za mały lr** (1e-4) wolno zbiega (na krzywych najgorszy start), ale po 15 epokach dogania bazę. Najlepszą epoką była prawie zawsze ostatnia, więc dłuższy trening mógłby jeszcze coś dać.
- Optimum leży w okolicy **3e-4 – 1e-3**. 3e-4 było najlepsze (+0,16 pp względem 1e-3, na granicy istotności).

### 4.5 Rozmiar batcha

| Wariant | Accuracy | F1 | Test loss | Najl. epoka | Czas 15 epok |
|---|---|---|---|---|---|
| 32 | 97,68 ± 0,09 | 97,66 ± 0,09 | 0,0885 | 11,3 | 127 s |
| 64 (baza) | 97,79 ± 0,11 | 97,77 ± 0,12 | 0,0873 | 12,0 | 49 s |
| 128 | 97,89 ± 0,13 | 97,87 ± 0,13 | 0,0761 | 10,3 | 30 s |
| 256 | 97,92 ± 0,22 | 97,90 ± 0,22 | 0,0723 | 10,3 | 24 s |

![batch](docs/zad4/comparison_batch_size.png)

**Wnioski:**
- Większy batch daje lekki trend wzrostowy (+0,24 pp między 32 a 256, na granicy istotności) i **5× krótszy trening**.
- Przy stałym `lr=1e-3` większy batch oznacza mniej kroków i mniejszy szum gradientu, więc działa podobnie do mniejszego efektywnego kroku. To spójne z wynikiem z p. 4.4, gdzie mniejszy lr też pomagał.
- Batch 256 ma jednak największy rozrzut między ziarnami (0,22).
- Praktycznie: 128–256 to dobry kompromis jakości i czasu.

### 4.6 Augmentacja danych

| Wariant | Accuracy | F1 | Test loss | Najl. epoka | Gap |
|---|---|---|---|---|---|
| affine | **98,22 ± 0,16** | **98,21 ± 0,16** | **0,0554** | 13,3 | −1,43 |
| rotation | 98,11 ± 0,09 | 98,10 ± 0,08 | 0,0638 | 13,3 | 0,42 |
| none (baza) | 97,79 ± 0,11 | 97,77 ± 0,12 | 0,0873 | 12,0 | 1,19 |

![augmentacja](docs/zad4/comparison_augmentation.png)
![augmentacja - krzywe](docs/zad4/curves_augmentation.png)

**Wnioski:**
- Augmentacja to **jedyna zmiana, która jednoznacznie poprawia wynik** bez zmiany architektury: +0,43 pp accuracy (−20% błędów) i strata testowa niższa o 37%.
- MLP widzi obraz jako płaski wektor 784 pikseli i nie ma wbudowanej niezmienniczości na przesunięcia ani obroty. Augmentacja uczy jej z danych, dlatego tak dobrze działa właśnie dla MLP.
- Ujemny gap przy `affine` (train acc < val acc) wynika z tego, że dokładność treningowa jest liczona na trudniejszych, zniekształconych obrazach. Model przestaje zapamiętywać zbiór treningowy, czyli augmentacja działa jak **regularyzacja**.
- Po 15 epokach krzywe z augmentacją wciąż rosną, więc dłuższy trening powinien dać jeszcze więcej.

## 5. Szczegółowa ocena modelu bazowego (10 ziaren)

### Krzywe uczenia

![krzywe uczenia](docs/zad4/learning_curves_baseline.png)

Strata treningowa maleje monotonicznie (0,218 → 0,021). Strata walidacyjna osiąga minimum ok. 0,095 w epokach 5–11, a potem lekko rośnie (0,105 w 15. epoce). Dokładność walidacyjna przez ten czas jeszcze powoli rośnie (97,3% → 97,7%).

To **łagodne przeuczenie**: model staje się zbyt pewny swoich odpowiedzi (rośnie strata na źle sklasyfikowanych przykładach), choć liczba błędów jeszcze maleje. Końcowa różnica train/val accuracy to ok. 1,5 pp. Wybór epoki po walidacyjnym F1 i augmentacja ograniczają ten efekt. W zadaniu 5 będzie to miejsce na dropout, batch normalization i early stopping.

### Metryki per klasa (średnia z 10 modeli, %)

| Klasa | Precyzja | Czułość | F1 | Liczność (test) |
|---|---|---|---|---|
| 0 | 97,97 | 99,04 | 98,50 | 980 |
| 1 | 98,88 | 99,25 | **99,06** | 1135 |
| 2 | 98,20 | 97,45 | 97,82 | 1032 |
| 3 | 97,93 | 97,65 | 97,78 | 1010 |
| 4 | 98,20 | 97,48 | 97,84 | 982 |
| 5 | 97,12 | 97,85 | 97,48 | 892 |
| 6 | 98,56 | 97,93 | 98,25 | 958 |
| 7 | 97,34 | 97,48 | 97,41 | 1028 |
| 8 | 97,44 | 97,22 | 97,32 | 974 |
| 9 | 96,77 | 96,99 | **96,87** | 1009 |

Klasy są prawie zrównoważone (892–1135 przykładów), więc accuracy, macro-F1 i weighted-F1 są niemal równe (różnice ~0,02 pp) i accuracy jest tu wiarygodną miarą. Najłatwiejsze są **1** i **0**, a najtrudniejsze **9**, **8** i **7**.

### Macierz pomyłek (model z ziarnem 42, zbiór testowy)

| prawdziwa \ przewidziana | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| **0** | **975** | 0 | 1 | 0 | 0 | 0 | 2 | 1 | 1 | 0 |
| **1** | 0 | **1126** | 1 | 1 | 0 | 0 | 1 | 1 | 5 | 0 |
| **2** | 6 | 1 | **1008** | 2 | 3 | 0 | 0 | 9 | 3 | 0 |
| **3** | 0 | 0 | 3 | **988** | 0 | 9 | 0 | 3 | 5 | 2 |
| **4** | 2 | 0 | 1 | 0 | **965** | 0 | 5 | 1 | 1 | 7 |
| **5** | 6 | 0 | 0 | 6 | 1 | **866** | 6 | 2 | 5 | 0 |
| **6** | 7 | 2 | 4 | 1 | 3 | 1 | **937** | 0 | 2 | 1 |
| **7** | 1 | 4 | 15 | 2 | 1 | 1 | 1 | **991** | 4 | 8 |
| **8** | 7 | 0 | 2 | 5 | 3 | 2 | 2 | 3 | **947** | 3 |
| **9** | 6 | 2 | 0 | 7 | 11 | 4 | 0 | 6 | 6 | **967** |

![macierz pomyłek](docs/zad4/confusion_baseline.png)

Najczęstsze pomyłki (suma z 10 modeli, średnio 215 błędów na 10 000 obrazów na model):

| Prawdziwa → przewidziana | Średnio na model |
|---|---|
| 4 → 9 | 13,0 |
| 7 → 9, 9 → 4 | 8,2 |
| 3 → 5 | 7,9 |
| 2 → 7, 7 → 2 | 7,8 / 7,6 |
| 2 → 8 | 6,7 |
| 5 → 3, 9 → 7 | 6,1 / 6,0 |

Pomyłki są **symetryczne i mają sens wizualny**: 4↔9 (różnią się tylko domknięciem górnej pętli), 7↔9, 3↔5, 2↔7. Model nie myli się losowo. Myli kształty podobne po spłaszczeniu do wektora pikseli. Wzmacnia to wniosek z p. 4.6: brak informacji o lokalnej strukturze obrazu jest główną słabością MLP, i tu jest miejsce na zysk w zadaniu 5.

## 6. Wnioski końcowe

1. **Skuteczność:** proste MLP `784-256-128-10` osiąga na nietkniętym zbiorze testowym **97,85 ± 0,12% accuracy** (macro-F1 97,83%). Najlepsza zbadana pojedyncza zmiana, czyli augmentacja afiniczna, daje **98,22%**.
2. **Istotność:** zmiana samego ziarna daje rozrzut ~0,4 pp. Większość różnic między wariantami (aktywacje, optymalizatory, rozmiar sieci powyżej 128 neuronów) jest **w granicach szumu** i nie należy z nich wyciągać mocnych wniosków. Powtarzanie eksperymentów z kilkoma ziarnami jest konieczne.
3. **Ranking wpływu hiperparametrów:** learning rate (2,2 pp) > architektura (0,7 pp; tylko zbyt mała sieć jest wyraźnie gorsza) > augmentacja (0,4 pp) > aktywacja (0,3 pp) > batch size (0,24 pp) > optymalizator (0,1 pp).
4. **Pojemność modelu:** jest efekt nasycenia. Powyżej ~100–250 tys. parametrów dalsze powiększanie MLP prawie nic nie daje. Lepsze wyniki daje lepsze wykorzystanie danych (augmentacja) niż większa sieć.
5. **Przeuczenie:** jest łagodne (rosnąca strata walidacyjna przy malejącej treningowej). Ogranicza je wybór epoki po walidacji i augmentacja.
6. **Rekomendowana konfiguracja** (z połączenia najlepszych wyników; nie testowana łącznie): `512-256` lub `256-128-64`, ReLU/GELU, Adam `lr≈3e-4`, batch 128, augmentacja `affine`, więcej epok. Jej sprawdzenie, wraz z dropoutem i BatchNormem, to naturalny punkt startowy do zadania 5.

## 7. Uwagi do kodu (z analizy repozytorium)

- Kod pozwala przeprowadzić wszystkie wymagane w zadaniu 4 badania: przygotowanie i podział danych, augmentację, projekt sieci, dobór hiperparametrów, wielokrotne uruchomienia i wszystkie wymagane metryki.
- Automatyczny `report.md` podaje tylko accuracy i F1. Precyzję, czułość, metryki per klasa i zagregowaną macierz pomyłek w tym dokumencie wyliczono dodatkowo z plików `metrics.json`.
- Kolejność danych zależy od `--num-workers` (inna wartość daje inne wyniki przy tym samym ziarnie). Dla porównywalności wszystkie eksperymenty używały `--num-workers 8`.
- `Zasady zaliczenia.md` wymagają implementacji „zasadniczych algorytmów” bez zewnętrznych bibliotek. Projekt używa PyTorch do modelu i backpropagacji. README powołuje się na zgodę prowadzącego, warto mieć to potwierdzone.
- Do zadania 5 kod jest już przygotowany (`--dropout`, `--batchnorm`, dowolna głębokość, zestawy `dropout` i `batchnorm`). Brakuje jeszcze np. bardziej zaawansowanych aktywacji (SiLU/ELU) i zestawu porównującego płytkie MLP z głęboką siecią w jednym raporcie.
