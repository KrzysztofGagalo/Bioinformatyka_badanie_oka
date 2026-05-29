# Segmentacja naczyń dna oka — notatka

Projekt: dla każdego piksela zdjęcia dna oka (fundus) decydujemy **naczynie / nie-naczynie**
(binarna segmentacja). Porównujemy 3 metody na bazie **CHASE_DB1**.

---

## OGÓLNE

### O co chodzi

- **Baza CHASE_DB1**: 28 zdjęć siatkówki (14 dzieci × oko lewe/prawe, `L`/`R`).
  Do każdego jest maska ekspercka (*ground truth*, GT) — `masks_1st/` (1. ekspert,
  tej używamy) i `masks_2nd/` (2. ekspert).
- **Podział danych**: `Image_01..10` → trening (20 obrazów), `Image_11..14` → test (8).
  Modele uczą się na treningu, oceniane są na teście.
- **Wynik**: maska binarna naczyń, którą porównujemy z GT.

### Funkcje wspólne dla wszystkich metod

- `wczytaj(img_id)` — ładuje zdjęcie `.jpg` i maskę GT (próg `>127` → wartości logiczne).
- `maska_fov(img_rgb, prog=20)` — **FOV (Field of View)** = okrągłe pole widzenia kamery.
  Tworzy maskę samego oka (`średnia RGB > 20`) i eroduje krawędź (`disk(5)`).
  Po co: liczymy i oceniamy **tylko wewnątrz oka**, czarne tło pomijamy.
- `preprocessing(img_rgb)` — wzmacnia naczynia, krok po kroku:
  1. **kanał zielony** (`[...,1]`) — naczynia mają w nim najlepszy kontrast,
  2. **inwersja** (`1 - g`) — żeby naczynia stały się *jasne*,
  3. **`gaussian(sigma=1.5)`** — rozmycie/odszumianie,
  4. **CLAHE** (`equalize_adapthist`, `clip_limit=0.015`) — adaptacyjne wyrównanie
     histogramu, podbija lokalny kontrast cienkich naczyń.
- `ocen(pred, gt, fov)` — liczy metryki **tylko w FOV**, na bazie macierzy pomyłek
  (`confusion_matrix` → `tn, fp, fn, tp`).
- `nakladka(...)` — wizualizacja błędów: TP zielony, FP czerwony, FN niebieski.

### Metryki

Najpierw 4 liczby z macierzy pomyłek:

- **TP** — naczynie poprawnie wykryte,
- **TN** — tło poprawnie uznane za tło,
- **FP** — tło błędnie zaznaczone jako naczynie (za dużo),
- **FN** — naczynie pominięte (zgubione).

Z nich liczymy:

- **accuracy** = `(TP+TN) / wszystko` : odsetek poprawnych pikseli.
  Myląca, bo naczynia to mały % obrazu - model malujący samo tło i tak ma wysoką accuracy.
- **sensitivity** (czułość / recall) = `TP / (TP+FN)` : ile *faktycznych* naczyń wykryto.
  Mówi, czy **nie gubimy** naczyń.
- **specificity** (swoistość) = `TN / (TN+FP)` : ile tła poprawnie odrzucono.
  Mówi, czy **nie zaznaczamy za dużo**.
- **g_mean** = `√(sens·spec)` — średnia geometryczna; jedna słaba metryka mocno ją obniża
  (karze nierównowagę między czułością a swoistością).
- **balanced_acc** = `(sens+spec)/2` — uczciwa miara przy **niezbalansowanych klasach**
  (mało naczyń, dużo tła).

> Dlaczego nie sama accuracy: klasy są niezbalansowane, więc sens / spec / g_mean /
> balanced_acc dają prawdziwy obraz jakości.

---

## METODA 1 — Frangi (klasyczna, bez uczenia)

### O co chodzi

Filtr **Frangiego** (*vesselness*) wykrywa struktury **rurkowate/liniowe** na podstawie
wartości własnych hesjanu (drugich pochodnych jasności). Wysoka odpowiedź tam, gdzie obraz
wygląda jak cienka linia = naczynie. **Brak treningu!**

### Elementy processingu i funkcje

- `preprocessing(...)`: zielony → inwersja → gaussian → CLAHE
- `frangi(prep, sigmas=range(1,6), black_ridges=False)`: filtr w skalach 1..5
  (różne **grubości** naczyń); `black_ridges=False`, bo po inwersji naczynia są jasne.
- `apply_hysteresis_threshold(vess, low, high)`: **próg z histerezą** (percentyle 85 i 96
  w FOV): piksele `> high` to pewne naczynia, te między `low` a `high` dołączane **tylko gdy
  łączą się** z pewnymi. Efekt: ciągłe naczynia, mniej szumu.
- `binary_closing(disk(2))`: domyka drobne przerwy w naczyniach.
- `remove_small_objects(min_size=100)`: kasuje małe plamki (szum).
- `& fov`: przycięcie do pola widzenia.
- Całość spina **`segment_vessels(img_rgb)`** → zwraca `(maska, fov, vess)`.

---

## METODA 2 — Random Forest (klasyczny ML, cechy ręczne)

### O co chodzi

Dla każdego piksela liczymy zestaw **ręcznie zaprojektowanych cech** z jego otoczenia 5×5
i klasyfikujemy **lasem losowym** (100 drzew, głębokość 20). 

### Cechy (13 sztuk, `licz_cechy`)

- statystyki patcha 5×5: `mean, std, min, max, range`,
- **momenty** `mu20, mu02, mu11, mu30, mu03` — opisują rozkład jasności (kształt/orientację
  naczynia w okienku),
- **niezmienniki Hu** `H1, H2` — kombinacje znormalizowanych momentów, odporne na pewne
  przekształcenia,
- **vesselness** — odpowiedź Frangiego w tym pikselu (Metoda 1 wpięta jako cecha).

### Funkcje i do czego

- `probki_rf(prep, vess, gt, fov, n, rng)` — losuje dane uczące: `n` pikseli naczyń + `n`
  tła z FOV (**balans klas**), buduje patche 5×5 i liczy cechy. `rng` (seed 42) =
  powtarzalność.
- `licz_cechy(patches, vess_vals)` — wektorowo liczy 13 cech dla wielu patchy naraz.
- `predykcja_rf(clf, prep, vess, fov)` — predykcja dla **całego** obrazu:
  `view_as_windows` robi patch 5×5 dla każdego piksela → cechy → `clf.predict` →
  `reshape(H,W)` → `& fov`.
- trening: `RandomForestClassifier(n_estimators=100, max_depth=20)` + `fit(X_train, y_train)`.

### Warte uwagi

- **`view_as_windows`** — trik na wszystkie okienka 5×5 **bez kopiowania** (widok „strided"),
  bardzo szybkie wyciąganie patchy z całego obrazu.
- **`pickle`** — serializacja wytrenowanego lasu do `rf_model.pkl` (zapis obiektu Pythona do
  pliku binarnego), żeby **nie trenować od nowa**. W aplikacji `pickle.load(...)` wczytuje
  gotowy model. To źródło dużego rozmiaru pliku (~56 MB — 100 drzew).
- `clf.feature_importances_` — pokazuje, które cechy są najważniejsze.

---

## METODA 3 — CNN (deep learning)

### O co chodzi

**Konwolucyjna sieć neuronowa** sama uczy się cech z surowych wycinków **32×32** wokół
piksela i klasyfikuje jego środek jako naczynie/tło. Nie projektujemy cech ręcznie —
sieć wyciąga je sama z danych.

### Architektura (`VesselCNN`)

- 3 bloki konwolucyjne `Conv2d + BatchNorm + ReLU` (kanały **1→32→64→128**), `MaxPool`
  po pierwszych dwóch, na końcu `AdaptiveAvgPool2d(1)`.
- klasyfikator: `Linear(128→64) + ReLU + Dropout(0.4) + Linear(64→1)`.
- wyjście: 1 logit (sigmoidę nakładamy dopiero przy predykcji).

### Funkcje i do czego

- `probki_cnn(prep, gt, fov, n, rng)` — losuje po `n=500` pikseli naczyń/tła na obraz
  i buduje wycinki 32×32 w formacie PyTorch `(N, 1, 32, 32)`.
- `trenuj_cnn(...)` — pętla treningu: `DataLoader`, optymalizator **Adam** (`lr=1e-3`),
  strata **`BCEWithLogitsLoss`** (binarna entropia krzyżowa licząca sigmoid stabilnie),
  20 epok, 10% danych na walidację; zapisuje historię loss/accuracy.
- `predykcja_cnn(model, prep, fov)` — dla każdego piksela w FOV bierze wycinek 32×32,
  przepuszcza **batchami (4096)** przez sieć, `sigmoid` → prawdopodobieństwo, próg `0.5`.
  (Zoptymalizowane `view_as_windows` zamiast pętli — wycinki identyczne, szybciej.)

### Warte uwagi

- **`torch.save(model.state_dict())`** → `cnn_model.pt` — zapisuje **same wagi**, nie cały
  obiekt. Wczytanie: stworzyć `VesselCNN()` i `load_state_dict(...)`.
  Różnica vs `pickle`: pickle zrzuca cały obiekt, `state_dict` tylko parametry —
  lżejsze i przenośniejsze, ale **wymaga definicji klasy w kodzie**.
- Przed predykcją trzeba **`model.eval()`** — wyłącza `Dropout` i ustala statystyki
  `BatchNorm` (inaczej wyniki byłyby losowe/niestabilne).
- `device` = CPU/GPU (`cuda` jeśli dostępne) — tu liczone na CPU.

---

## Szybkie porównanie (charakter wyników)

- **Frangi** — wysoka *swoistość*, niższa *czułość* (ostrożny, gubi cieńsze naczynia).
- **Random Forest** — najbardziej **zbalansowany** (czułość ≈ swoistość).
- **CNN** — wysoka *czułość*, niższa *swoistość* (wykrywa dużo naczyń, ale i więcej tła).
