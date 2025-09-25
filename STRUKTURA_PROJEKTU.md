# Struktura Projektu - Przewodnik ML dla Cukrzycy

## 📁 Pliki Główne (do uruchomienia przez użytkownika)

### 🚀 Skrypty Uruchamiające
- `run_all_simple.py` - Uruchamia cały proces ML (kroki 1-5)
- `run_predictor.py` - Uruchamia aplikację do przewidywania cukrzycy

### 📊 Skrypty Kroków ML
- `data_generation.py` - Generator przykładowych danych medycznych
- `01_data_exploration_simple.py` - Krok 1: Eksploracja danych
- `02_data_cleaning_simple.py` - Krok 2: Czyszczenie danych
- `03_feature_engineering_simple.py` - Krok 3: Feature Engineering
- `04_data_splitting_simple.py` - Krok 4: Podział danych
- `05_model_training_simple.py` - Krok 5: Trenowanie modeli

### 🖥️ Aplikacje
- `diabetes_predictor_app.py` - Aplikacja GUI (tkinter)
- `diabetes_predictor_console.py` - Aplikacja konsolowa

### ⚙️ Konfiguracja
- `requirements.txt` - Lista wymaganych pakietów Python
- `README.md` - Kompletny przewodnik użytkownika

## 📊 Wygenerowane Dane (po uruchomieniu)

### 🗃️ Dane
- `diabetes_dataset.csv` - Oryginalne wygenerowane dane
- `diabetes_cleaned.csv` - Dane po czyszczeniu
- `diabetes_engineered.csv` - Dane po feature engineering
- `X_train.csv`, `X_val.csv`, `X_test.csv` - Cechy podzielone
- `y_train.csv`, `y_val.csv`, `y_test.csv` - Zmienne docelowe
- `X_train_scaled.csv`, `X_val_scaled.csv`, `X_test_scaled.csv` - Cechy przeskalowane

### 🤖 Modele ML
- `best_model.pkl` - Najlepszy wytrenowany model
- `model_*.pkl` - Wszystkie wytrenowane modele (7 algorytmów)
- `scaler.pkl` - Obiekt skalowania danych

### 📈 Wizualizacje
- `correlation_matrix.png` - Macierz korelacji
- `feature_importance.png` - Ważność cech
- `data_split_visualization.png` - Wizualizacja podziału danych
- `data_split_pie_charts.png` - Wykresy kołowe podziału
- `model_comparison.png` - Porównanie modeli
- `roc_curve.png` - Krzywa ROC

### 📋 Raporty
- `data_exploration_report.txt` - Raport eksploracji
- `data_cleaning_report.txt` - Raport czyszczenia
- `feature_engineering_report.txt` - Raport feature engineering
- `data_splitting_report.txt` - Raport podziału danych
- `model_training_report.txt` - Raport trenowania modeli

## 🚀 Instrukcje Uruchomienia

### 1. Przygotowanie Środowiska
```bash
pip install -r requirements.txt
```

### 2. Uruchomienie Całego Procesu ML
```bash
python run_all_simple.py
```

### 3. Uruchomienie Aplikacji
```bash
python run_predictor.py
```

## 📝 Opis Kroków

1. **Generowanie danych** - Tworzy realistyczne dane medyczne
2. **Eksploracja** - Analizuje dane i ich rozkłady
3. **Czyszczenie** - Usuwa błędy i brakujące wartości
4. **Feature Engineering** - Tworzy nowe cechy i koduje dane
5. **Podział danych** - Dzieli na zbiory treningowe/testowe
6. **Trenowanie** - Uczy 7 różnych modeli ML
7. **Aplikacja** - Gotowy interfejs do przewidywania

## 🎯 Rezultat

Kompletny system ML do przewidywania ryzyka cukrzycy z:
- Przygotowanymi danymi
- Wytrenowanymi modelami
- Gotową aplikacją
- Pełną dokumentacją
