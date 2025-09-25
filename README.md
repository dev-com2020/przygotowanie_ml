# 🏥 Kompletny Przewodnik: Przygotowanie Danych do Uczenia Maszynowego - Przykład Pacjentów z Cukrzycą

Ten projekt zawiera kompletny, krok po kroku przewodnik przygotowania danych do uczenia maszynowego na przykładzie danych o pacjentach chorych na cukrzycę. Przewodnik obejmuje wszystkie etapy od pozyskania danych po gotowe do użycia zbiory treningowe i testowe.

## 📋 Spis Treści

1. [Wymagania](#wymagania)
2. [Instalacja](#instalacja)
3. [Struktura Projektu](#struktura-projektu)
4. [Przewodnik Krok po Kroku](#przewodnik-krok-po-kroku)
5. [Opis Plików](#opis-plików)
6. [Wyniki](#wyniki)
7. [Wskazówki](#wskazówki)

## 🔧 Wymagania

- Python 3.8+
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Plotly
- Jupyter Notebook (opcjonalnie)

## 📦 Instalacja

1. **Sklonuj lub pobierz projekt**
```bash
git clone <repository-url>
cd przygotowanie_ml
```

2. **Utwórz środowisko wirtualne (zalecane)**
```bash
python -m venv venv
# Windows
venv\\Scripts\\activate
# Linux/Mac
source venv/bin/activate
```

3. **Zainstaluj wymagane pakiety**
```bash
pip install -r requirements.txt
```

## 📁 Struktura Projektu

```
przygotowanie_ml/
├── README.md                          # Ten plik
├── requirements.txt                   # Lista wymaganych pakietów
├── data_generation.py                 # Generator przykładowych danych
├── 01_data_exploration.py            # Krok 1: Eksploracja danych
├── 02_data_cleaning.py               # Krok 2: Czyszczenie danych
├── 03_feature_engineering.py         # Krok 3: Feature Engineering
├── 04_data_splitting.py              # Krok 4: Podział danych
├── diabetes_dataset.csv               # Wygenerowane dane (po uruchomieniu)
├── diabetes_cleaned.csv              # Oczyszczone dane
├── diabetes_engineered.csv           # Dane po feature engineering
├── X_train.csv, X_val.csv, X_test.csv # Podzielone cechy
├── y_train.csv, y_val.csv, y_test.csv # Podzielone zmienne docelowe
├── scaler.pkl                        # Obiekt skalowania
└── reports/                          # Raporty i wykresy
    ├── data_exploration_report.txt
    ├── data_cleaning_report.txt
    ├── feature_engineering_report.txt
    ├── data_splitting_report.txt
    └── *.png (wykresy)
```

## 🚀 Przewodnik Krok po Kroku

### Krok 0: Przygotowanie Środowiska

```bash
# Upewnij się, że masz aktywne środowisko wirtualne
pip install -r requirements.txt
```

### Krok 1: Pozyskiwanie i Eksploracja Danych

```bash
python 01_data_exploration.py
```

**Co się dzieje:**
- Generowanie realistycznych danych medycznych o pacjentach
- Analiza podstawowych informacji o zbiorze danych
- Eksploracja rozkładów zmiennych
- Wykrywanie brakujących wartości i outlierów
- Analiza korelacji między zmiennymi
- Generowanie raportów i wizualizacji

**Wyniki:**
- `diabetes_dataset.csv` - wygenerowane dane
- `correlation_matrix.png` - macierz korelacji
- `variable_distributions.png` - rozkłady zmiennych
- `outliers_boxplot.png` - wykrywanie outlierów
- `data_exploration_report.txt` - raport tekstowy

### Krok 2: Czyszczenie i Przetwarzanie Danych

```bash
python 02_data_cleaning.py
```

**Co się dzieje:**
- Analiza brakujących danych
- Imputacja brakujących wartości (KNN)
- Wykrywanie i obsługa outlierów
- Usuwanie duplikatów
- Walidacja typów danych
- Tworzenie raportu jakości danych

**Wyniki:**
- `diabetes_cleaned.csv` - oczyszczone dane
- `missing_data_analysis.png` - analiza brakujących danych
- `outliers_detection.png` - wykrywanie outlierów
- `data_cleaning_report.txt` - raport czyszczenia

### Krok 3: Feature Engineering

```bash
python 03_feature_engineering.py
```

**Co się dzieje:**
- Tworzenie podstawowych cech pochodnych (kategorie wiekowe, BMI, glukoza)
- Tworzenie zaawansowanych cech (transformacje, wskaźniki)
- Kodowanie cech kategorycznych (One-Hot, Label Encoding)
- Skalowanie cech numerycznych
- Selekcja najlepszych cech
- Analiza ważności cech

**Wyniki:**
- `diabetes_engineered.csv` - dane po feature engineering
- `feature_importance.png` - ważność cech
- `feature_engineering_report.txt` - raport feature engineering

### Krok 4: Podział Danych na Zbiory Treningowe i Testowe

```bash
python 04_data_splitting.py
```

**Co się dzieje:**
- Podział danych na zbiór treningowy (60%), walidacyjny (20%), testowy (20%)
- Stratyfikowany podział (zachowanie proporcji klas)
- Skalowanie danych (StandardScaler)
- Walidacja jakości podziału
- Szybki test modeli
- Wizualizacja podziału danych

**Wyniki:**
- `X_train.csv`, `X_val.csv`, `X_test.csv` - cechy
- `y_train.csv`, `y_val.csv`, `y_test.csv` - zmienne docelowe
- `X_train_scaled.csv`, `X_val_scaled.csv`, `X_test_scaled.csv` - cechy przeskalowane
- `scaler.pkl` - obiekt skalowania
- `data_split_visualization.png` - wizualizacja podziału
- `data_split_pie_charts.png` - wykresy kołowe
- `data_splitting_report.txt` - raport podziału

## 📊 Opis Plików

### Pliki Główne

- **`data_generation.py`** - Generator realistycznych danych medycznych o pacjentach z cukrzycą
- **`01_data_exploration.py`** - Kompleksowa eksploracja i analiza danych
- **`02_data_cleaning.py`** - Czyszczenie i przetwarzanie danych
- **`03_feature_engineering.py`** - Tworzenie i selekcja cech
- **`04_data_splitting.py`** - Podział danych na zbiory treningowe/testowe

### Pliki Danych

- **`diabetes_dataset.csv`** - Oryginalne wygenerowane dane (1000 pacjentów)
- **`diabetes_cleaned.csv`** - Dane po czyszczeniu
- **`diabetes_engineered.csv`** - Dane po feature engineering
- **`X_train.csv`**, **`X_val.csv`**, **`X_test.csv`** - Cechy podzielone na zbiory
- **`y_train.csv`**, **`y_val.csv`**, **`y_test.csv`** - Zmienne docelowe podzielone na zbiory

### Pliki Pomocnicze

- **`scaler.pkl`** - Obiekt do skalowania danych (StandardScaler)
- **`requirements.txt`** - Lista wymaganych pakietów Python

### Raporty i Wizualizacje

- **`*_report.txt`** - Raporty tekstowe z każdego kroku
- **`*.png`** - Wykresy i wizualizacje (korelacje, rozkłady, ważność cech, etc.)

## 📈 Przykładowe Wyniki

### Statystyki Zbioru Danych
- **Liczba pacjentów:** 1000
- **Cechy początkowe:** 21
- **Cechy po feature engineering:** ~30-40
- **Cechy po selekcji:** 20
- **Rozkład klas:** ~70% zdrowi, ~30% chorzy na cukrzycę

### Metryki Jakości
- **Brakujące wartości:** < 5%
- **Duplikaty:** 0
- **Outliery:** Ograniczone do percentyli 5-95
- **Jakość podziału:** Różnice w rozkładach klas < 5%

## 💡 Wskazówki

### 1. Uruchamianie Sekwencyjne
Zawsze uruchamiaj skrypty w kolejności:
```bash
python 01_data_exploration.py
python 02_data_cleaning.py
python 03_feature_engineering.py
python 04_data_splitting.py
```

### 2. Dostosowywanie Parametrów
Możesz dostosować parametry w każdym skrypcie:
- Liczbę próbek w `data_generation.py`
- Metody imputacji w `02_data_cleaning.py`
- Liczbę cech do selekcji w `03_feature_engineering.py`
- Proporcje podziału w `04_data_splitting.py`

### 3. Analiza Wyników
- Sprawdzaj raporty tekstowe w folderze `reports/`
- Analizuj wykresy PNG dla wizualizacji
- Porównuj metryki przed i po każdym kroku

### 4. Rozszerzanie Projektu
- Dodaj nowe cechy w `03_feature_engineering.py`
- Implementuj nowe metody czyszczenia w `02_data_cleaning.py`
- Dodaj nowe wizualizacje w `01_data_exploration.py`

## 🚀 Aplikacja do Przewidywania Cukrzycy

Po wytrenowaniu modeli możesz uruchomić aplikację do przewidywania ryzyka cukrzycy:

### Uruchomienie Aplikacji:
```bash
python run_predictor.py
```

### Dostępne Wersje:
1. **Wersja graficzna (tkinter)** - przyjazny interfejs z formularzem
2. **Wersja konsolowa** - dla użytkowników preferujących terminal

### Funkcje Aplikacji:
- **Formularz medyczny** z wszystkimi ważnymi danymi
- **Walidacja danych** wejściowych
- **Predykcja ryzyka** używając wytrenowanego modelu
- **Szczegółowe wyniki** z interpretacją
- **Eksport wyników** do pliku
- **Informacje medyczne** i zalecenia

## 🎯 Następne Kroki

Po zakończeniu tego przewodnika będziesz mieć:
1. **Czyste, przygotowane dane** gotowe do modelowania
2. **Wytrenowane modele ML** (7 różnych algorytmów)
3. **Gotową aplikację** do przewidywania ryzyka cukrzycy
4. **Kompletne raporty** i dokumentację procesu
5. **Praktyczne narzędzie** do użytku medycznego

Możesz teraz:
- Używać aplikacji do analizy pacjentów
- Rozwijać aplikację o nowe funkcje
- Integrować z systemami medycznymi
- Szkolić personel medyczny

## 📞 Wsparcie

Jeśli masz pytania lub problemy:
1. Sprawdź raporty tekstowe - zawierają szczegółowe informacje
2. Przeanalizuj wykresy - mogą wskazać na problemy
3. Sprawdź logi w konsoli podczas uruchamiania skryptów

## 📄 Licencja

Ten projekt jest przeznaczony do celów edukacyjnych. Możesz go swobodnie używać i modyfikować.

---

**Powodzenia w nauce uczenia maszynowego! 🚀**
