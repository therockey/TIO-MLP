# Zadanie 5: głęboka sieć neuronowa (DNN) i porównanie z MLP

Problem: klasyfikacja cyfr MNIST, ten sam co w zadaniu 4 (wyniki MLP: `Wyniki_Zadanie_4.md`).

## 1. Dane

Przygotowanie danych jest identyczne jak w zadaniu 4:
- kontrola poprawności,
- stratyfikowany podział 55 000 train / 5 000 val / 10 000 test (stałe ziarno podziału),
- standaryzacja statystykami ze zbioru treningowego,
- opcjonalna augmentacja (`affine`) tylko na zbiorze treningowym.

Dzięki temu wyniki DNN i MLP są bezpośrednio porównywalne.

## 2. Architektura DNN

```
784 → [Linear → BatchNorm → ReLU → Dropout(0,2)] × 6 → Linear → 10
warstwy ukryte: 512 – 512 – 256 – 256 – 128 – 64      (906 954 parametrów)
```

| Element | Rola |
|---|---|
| **6 warstw ukrytych** (MLP z zad. 4: 2) | większa zdolność reprezentacji, hierarchia cech |
| **Batch Normalization** po każdej warstwie liniowej | stabilizuje rozkład aktywacji między warstwami, pozwala uczyć głęboką sieć szybko i bez zanikania gradientu |
| **Dropout 0,2** po każdej aktywacji | regularyzacja: losowe wyłączanie neuronów zapobiega współadaptacji i przeuczeniu |
| **Inicjalizacja Kaiming (He)** dla rodziny ReLU, Xavier dla tanh/sigmoid | właściwa skala wag na starcie uczenia |
| **Aktywacje** do wyboru: ReLU, LeakyReLU, **GELU, SiLU (Swish), ELU**, tanh, sigmoid | porównanie aktywacji „zaawansowanych” z klasycznymi (pkt 4.3) |

Konfigurację DNN ustalono **przed** eksperymentami i jest ona punktem odniesienia we wszystkich zestawach. Każdy zestaw zmienia względem niej jeden czynnik.

## 3. Strategia uczenia

- **Funkcja straty:** entropia krzyżowa. Wariant z label smoothing 0,1 zbadano w pkt 4.4.
- **Optymalizator:** Adam, `lr = 1e-3`, `weight_decay = 1e-4`, batch 128, 20 epok.
- **Harmonogram lr:** stały (bazowo), cosine annealing albo ReduceLROnPlateau. Zbadano w pkt 4.4.
- **Walidacja:** stały, stratyfikowany zbiór walidacyjny (5 000). Po każdej epoce liczone jest walidacyjne macro-F1 i zapamiętywane są wagi z najlepszej epoki (to tzw. checkpointing, odpowiednik early stoppingu bez przerywania uczenia). Zbiór testowy służy tylko do końcowej oceny.
- **Powtórzenia:** każdy wariant 3 razy (ziarna 42 / 1042 / 2042). Wynik to średnia ± odchylenie standardowe.
- Z zadania 4 wiemy, że sam rozrzut między ziarnami to ~0,12 pp (odch. std.). **Różnice poniżej ~0,2 pp traktujemy jako nieistotne.**

Polecenia (łącznie 63 treningi, ok. 50 min na RTX 4070):

```bash
python run.py experiment --suite zad5 --repeats 3 --epochs 20 --batch-size 128 --num-workers 8
```

`zad5` = `depth`, `regularization`, `activation_deep`, `training_strategy`, `dnn_vs_mlp` oraz `final`. Ta sama konfiguracja (np. bazowy DNN) występuje w kilku zestawach, a trening jest deterministyczny. Dlatego jest trenowana tylko raz, a wynik używany ponownie: zamiast 75 treningów wykonano 57. Zestaw `final` dodano i uruchomiono osobno, po analizie pozostałych.

Surowe wyniki są w `runs/experiments/zad5_*/report.md`, z precyzją, czułością, F1 per klasa i macierzami pomyłek. Wykresy są w `docs/zad5/`.

**Oznaczenia w tabelach:** wartości w %, zbiór testowy, średnia ± odch. std. z 3 ziaren. „Gap” to train acc − val acc w wybranej epoce. Ujemny gap oznacza, że model na zbiorze treningowym (z dropoutem lub augmentacją) radzi sobie gorzej niż na walidacji.

## 4. Wyniki

### 4.1 Głębokość sieci, z regularyzacją i bez

| Wariant | Parametry | Accuracy | Precyzja | Czułość | F1 | Test loss | Gap |
|---|---|---|---|---|---|---|---|
| 2 warstwy, bez reg. (= MLP z zad. 4) | 235 146 | 98,06 ± 0,08 | 98,05 | 98,03 | 98,04 | 0,0743 | 1,49 |
| 4 warstwy, bez reg. | 575 050 | 97,95 ± 0,16 | 97,94 | 97,93 | 97,93 | 0,0783 | 1,22 |
| 6 warstw, bez reg. | 903 498 | 97,98 ± 0,05 | 97,98 | 97,97 | 97,97 | 0,0807 | 0,99 |
| 2 warstwy, BN + dropout | 235 914 | 98,20 ± 0,06 | 98,19 | 98,18 | 98,19 | 0,0555 | 0,43 |
| **4 warstwy, BN + dropout** | 576 970 | **98,39 ± 0,04** | 98,39 | 98,38 | **98,38** | 0,0568 | 0,12 |
| 6 warstw, BN + dropout (DNN) | 906 954 | 98,19 ± 0,01 | 98,19 | 98,17 | 98,18 | 0,0671 | −0,14 |

![głębokość](docs/zad5/comparison_depth.png)
![głębokość - krzywe](docs/zad5/curves_depth.png)

**Wnioski:**
- **Sama głębokość nic nie daje.** Bez regularyzacji 2, 4 i 6 warstw dają ten sam wynik (różnice ≤ 0,1 pp, w szumie). Głębsze sieci bez regularyzacji mają nawet wyższą stratę testową: model jest pewny siebie także przy błędach.
- **Głębokość pomaga dopiero z BN i dropoutem.** BN + dropout poprawia każdą głębokość (+0,14 / +0,44 / +0,21 pp). Gap train−val spada z ~1–1,5 pp do ~0, czyli przeuczenie zostaje praktycznie wyeliminowane.
- **Optimum to 4 warstwy** (98,39%). 6 warstw nie daje już korzyści (98,19%). Przy 20 epokach i 55 tys. przykładów dalsze pogłębianie zwiększa tylko koszt.
- DNN do dalszych porównań zostaje 6-warstwowy, bo tak ustalono przed eksperymentami. 4-warstwowy byłby o ~0,2 pp lepszy, więc porównanie DNN–MLP poniżej jest raczej **ostrożne** (zaniża przewagę DNN).

### 4.2 Elementy regularyzacji (DNN 6 warstw)

| Wariant | Accuracy | F1 | Test loss | Najl. epoka | Gap |
|---|---|---|---|---|---|
| **BN + dropout 0,2** | **98,19 ± 0,01** | **98,18** | 0,0671 | 13,7 | −0,14 |
| dropout 0,2 | 98,01 ± 0,08 | 98,00 | 0,0832 | 17,0 | 0,36 |
| brak | 97,98 ± 0,05 | 97,97 | 0,0807 | 14,3 | 0,99 |
| BN | 97,95 ± 0,06 | 97,93 | 0,0672 | 14,3 | 0,85 |
| dropout 0,5 | 96,78 ± 0,09 | 96,76 | 0,1428 | 19,0 | −2,42 |

![regularyzacja - krzywe](docs/zad5/curves_regularization.png)

**Wnioski:**
- **BN i dropout działają tylko razem.** Każdy osobno nie zmienia dokładności (±0,05 pp), a łącznie dają +0,21 pp przy najmniejszym rozrzucie między ziarnami (0,01).
  - BN sam przyspiesza zbieżność (najwyższa dokładność w pierwszych epokach) i obniża stratę testową (0,067 zamiast 0,081). Bez dropoutu model jednak się przeucza (gap 0,85).
  - Dropout sam zmniejsza gap, ale uczy się wolniej.
  - Razem: BN pozwala szybko się uczyć, a dropout nie pozwala się przeuczyć.
- **Zbyt silny dropout (0,5) szkodzi** (−1,2 pp). W 6 warstwach z rzędu wyłączanie połowy neuronów kumuluje szum. Sieć na starcie ledwo się uczy (strata walidacyjna 1,9 po pierwszej epoce) i po 20 epokach jest wciąż **niedouczona**. Świadczą o tym gap −2,4 pp, najlepsza epoka 19–20 i rosnąca jeszcze krzywa.

### 4.3 Funkcja aktywacji w głębokiej sieci (BN + dropout)

| Aktywacja | Accuracy | F1 | Test loss | Najl. epoka | Gap |
|---|---|---|---|---|---|
| ReLU | 98,19 ± 0,01 | 98,18 | 0,0671 | 13,7 | −0,14 |
| GELU | 98,19 ± 0,12 | 98,18 | 0,0620 | 16,3 | 0,12 |
| SiLU (Swish) | 98,10 ± 0,05 | 98,09 | 0,0622 | 17,0 | −0,12 |
| ELU | 97,62 ± 0,19 | 97,61 | 0,0764 | 17,7 | −0,62 |
| tanh | 97,61 ± 0,08 | 97,59 | 0,0811 | 18,0 | −0,48 |
| sigmoid | 97,19 ± 0,07 | 97,17 | 0,0932 | 19,0 | −3,12 |

![aktywacje](docs/zad5/comparison_activation_deep.png)

**Wnioski:**
- **ReLU, GELU i SiLU są równorzędne** (98,1–98,2%). GELU i SiLU mają nieco niższą stratę testową (lepsza kalibracja), ale nie lepszą dokładność. Prosty ReLU wystarcza.
- **Aktywacje nasycające się wyraźnie przegrywają:** tanh −0,6 pp, sigmoid −1,0 pp. Zbiegają najwolniej (najlepsza epoka 18–19) i są niedouczone (ujemny gap).
- Potwierdza to przewidywanie z zadania 4. W płytkim MLP sigmoida była równie dobra jak ReLU, a **w głębokiej sieci różnica się ujawnia**. Gradient przechodzący przez 6 warstw z pochodną sigmoidy ≤ 0,25 maleje (zanikający gradient), nawet przy BatchNormie.
- ELU wypada słabiej niż ReLU, mimo że jest „zaawansowaną” aktywacją, i ma największy rozrzut (0,19). Możliwa przyczyna to słabsza współpraca z BN i dropoutem; tego nie badano.

### 4.4 Strategia uczenia (DNN)

| Wariant | Accuracy | F1 | Test loss | Najl. epoka |
|---|---|---|---|---|
| **cosine annealing lr** | **98,66 ± 0,05** | **98,65** | 0,0506 | 19,0 |
| ReduceLROnPlateau | 98,60 ± 0,09 | 98,59 | 0,0537 | 18,3 |
| label smoothing 0,1 | 98,21 ± 0,12 | 98,19 | (0,548)* | 17,7 |
| stały lr (bazowo) | 98,19 ± 0,01 | 98,18 | 0,0671 | 13,7 |

\* strata z label smoothing jest liczona względem „wygładzonych” etykiet i nie jest porównywalna z pozostałymi.

![strategia - krzywe](docs/zad5/curves_training_strategy.png)

**Wnioski:**
- **Harmonogram lr to najskuteczniejsza pojedyncza zmiana w całym badaniu: +0,47 pp** (cosine) i +0,41 pp (plateau).
- Przy stałym lr wynik walidacyjny stoi w miejscu od ~13. epoki i oscyluje. Kroki są za duże, by „dojść” do minimum. Zmniejszanie lr pod koniec uczenia pozwala dostroić wagi, więc krzywe cosine i plateau rosną aż do ostatniej epoki.
- Cosine jest prostszy (bez dodatkowych hiperparametrów) i odrobinę lepszy niż plateau.
- **Label smoothing nic nie daje** (+0,02 pp). MNIST ma czyste etykiety, a nadmierna pewność modelu jest już ograniczana przez dropout.

### 4.5 Porównanie DNN z MLP

Oba modele trenowano w identycznych warunkach: te same dane, epoki, batch, optymalizator i ziarna. Dlatego wynik MLP jest tu wyższy niż w zadaniu 4 (98,06% wobec 97,85%; tam batch 64 i 15 epok).

| Model | Parametry | Accuracy | Precyzja | Czułość | Macro-F1 | Test loss | Błędów / 10 000 | Czas 20 epok |
|---|---|---|---|---|---|---|---|---|
| MLP 256-128 | 235 146 | 98,06 ± 0,08 | 98,05 | 98,03 | 98,04 | 0,0743 | 194 | 47 s |
| DNN | 906 954 | 98,19 ± 0,01 | 98,19 | 98,17 | 98,18 | 0,0671 | 181 | 56 s |
| MLP + affine | 235 146 | 98,43 ± 0,01 | 98,43 | 98,42 | 98,42 | 0,0480 | 157 | 39 s |
| DNN + affine | 906 954 | 98,57 ± 0,02 | 98,57 | 98,54 | 98,55 | 0,0467 | 143 | 53 s |
| **MLP + affine + cosine** | 235 146 | **98,88 ± 0,09** | 98,88 | 98,87 | **98,87** | 0,0353 | 112 | 41 s |
| **DNN + affine + cosine** | 906 954 | **98,98 ± 0,04** | 98,98 | 98,96 | **98,97** | **0,0320** | **102** | 56 s |

Ostatnie dwa wiersze pochodzą z zestawu `final`. To oba modele z najlepszą strategią uczenia znalezioną w pkt 4.4 i 4.5 (augmentacja + cosine). Na zbiorze walidacyjnym ranking wariantów był taki sam jak na testowym, więc wybór tej strategii nie wynika z dopasowania do zbioru testowego.

Wyniki dla poszczególnych ziaren (accuracy, %):

| | seed 42 | seed 1042 | seed 2042 |
|---|---|---|---|
| MLP + affine + cosine | 98,97 | 98,76 | 98,91 |
| DNN + affine + cosine | 98,97 | 99,03 | 98,93 |

![final - porównanie](docs/zad5/comparison_final.png)
![final - krzywe](docs/zad5/curves_final.png)

**F1 per klasa** (%; najsłabsza klasa pogrubiona):

| Model | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| MLP (zad. 4, stały lr) | 98,83 | 99,18 | 98,20 | 98,01 | 97,75 | 97,70 | 98,00 | 97,94 | 97,59 | **97,18** |
| DNN (stały lr) | 98,42 | 99,03 | 98,30 | 98,07 | 98,22 | 98,27 | 98,40 | 97,77 | 97,76 | **97,56** |
| MLP + affine + cosine | 99,32 | 99,56 | 98,82 | 99,04 | 98,78 | 98,86 | 98,99 | 98,43 | 98,60 | **98,33** |
| DNN + affine + cosine | 99,35 | 99,59 | 99,05 | 98,88 | 98,83 | 98,80 | 99,10 | 98,58 | 98,96 | **98,56** |

![macierz pomyłek DNN final](docs/zad5/confusion_final_best.png)

Najczęstsze pomyłki najlepszego DNN (średnio na model): 5→3 (8,0), 4→9 (7,0), 7→2 (7,0), 9→4 (6,7), 9→7 (5,0). To **te same pary co w MLP** z zadania 4 (4↔9, 3↔5, 2↔7), tylko rzadsze.

**Wnioski z porównania:**
- **DNN jest lepszy od MLP w każdym z trzech wariantów uczenia, ale tylko nieznacznie:** +0,13 / +0,14 / +0,10 pp accuracy. Różnica jest powtarzalna, ale mała. W wariancie najlepszym przy ziarnie 42 oba modele uzyskały identyczny wynik.
- **Za tę poprawę płaci się 3,9× więcej parametrów i 20–37% dłuższym treningiem.** Dla MNIST to słaby stosunek zysku do kosztu.
- DNN ma **mniejszy rozrzut między ziarnami** (0,01–0,04 wobec 0,08–0,09) i niższą stratę testową, czyli jest stabilniejszy i lepiej skalibrowany. To zasługa BN i dropoutu.
- DNN poprawia przede wszystkim **najtrudniejsze klasy** (8: +0,36 pp, 9: +0,23 pp F1). Na łatwych klasach (0, 1, 5) oba modele są równe.
- **Strategia uczenia ważyła więcej niż architektura.** Przejście MLP → DNN to +0,13 pp. Augmentacja + harmonogram lr na tym samym MLP to +0,82 pp, czyli **6× więcej**. Najlepszy MLP (98,88%) jest wyraźnie lepszy od DNN uczonego bez augmentacji i ze stałym lr (98,19%).

## 5. Wnioski końcowe: efektywność obu podejść

1. **Najlepszy wynik:** DNN (6 × [Linear-BN-ReLU-Dropout 0,2]) + augmentacja afiniczna + cosine annealing osiąga **98,98 ± 0,04% accuracy i 98,97% macro-F1**. To ok. 102 błędy na 10 000 obrazów, o **53% mniej** niż bazowy MLP z zadania 4 (97,85%, 215 błędów).
2. **Skąd się wziął ten zysk** (wkład kolejnych kroków w accuracy):

   | Krok | Accuracy | Zmiana |
   |---|---|---|
   | MLP z zad. 4 (batch 64, 15 epok) | 97,85 | |
   | → batch 128, 20 epok | 98,06 | +0,21 |
   | → augmentacja affine | 98,43 | +0,37 |
   | → harmonogram lr cosine | 98,88 | +0,45 |
   | → głęboka architektura z BN + dropout | 98,98 | +0,10 |

   Zmiany w danych i strategii uczenia dały ~90% poprawy. Sama głęboka architektura dała ~10%.
3. **Głębokość pomaga tylko z elementami wspomagającymi.** Bez BN i dropoutu 6 warstw = 2 warstwy. BN i dropout działają synergicznie, a za silny dropout (0,5) psuje uczenie. Optymalna głębokość to ok. 4 warstwy. Sieć 6-warstwowa nie daje dalszej poprawy.
4. **W głębokiej sieci wybór aktywacji ma znaczenie** (rozpiętość 1 pp, w płytkim MLP 0,3 pp). Aktywacje nienasycające się (ReLU/GELU/SiLU) wyraźnie wygrywają z sigmoidą i tanh, co zgadza się z teorią zanikającego gradientu.
5. **Efektywność.** Dla MNIST dobrze uczony płytki MLP jest **najbardziej efektywny**: 98,9% przy 4× mniejszej liczbie parametrów i krótszym treningu. DNN daje dodatkowe ~0,1 pp, większą stabilność i lepszą kalibrację, ale to mały zysk.
6. **Granica modeli w pełni połączonych.** Oba modele mylą te same pary cyfr (4↔9, 3↔5, 2↔7). Wynika to z ograniczenia, które jest wspólne dla MLP i DNN: obraz jest spłaszczany do wektora, więc sieć nie wykorzystuje lokalnej struktury przestrzennej. Dalszy istotny postęp (do ~99,5%) wymagałby sieci konwolucyjnej (CNN), a nie głębszego MLP.

### Ograniczenia badania

- 3 powtórzenia na wariant: różnice poniżej ~0,2 pp (np. ReLU vs GELU, cosine vs plateau) nie są rozstrzygnięte.
- 20 epok: część wariantów (dropout 0,5, sigmoid, wszystkie z augmentacją) była jeszcze w fazie wzrostu. Dłuższy trening mógłby nieco zmienić ich pozycję.
- Hiperparametry badano po jednym naraz. Nie przeszukiwano ich kombinacji (np. 4 warstwy + cosine + affine, inny poziom dropoutu z BN).
- Zestaw `final` zbudowano po analizie pozostałych wyników. Wybór potwierdza zbiór walidacyjny, ale formalnie najczystsze byłoby jeszcze niezależne powtórzenie.
