"""
Główny skrypt do uruchomienia całego procesu przygotowania danych ML - wersja bez emoji
Uruchamia wszystkie kroki sekwencyjnie
"""

import sys
import subprocess
import time
from datetime import datetime

def run_script(script_name, description):
    """Uruchamia skrypt Python i wyświetla wyniki"""
    print(f"\n{'='*80}")
    print(f"URUCHAMIANIE: {description}")
    print(f"Skrypt: {script_name}")
    print(f"Czas: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*80}")
    
    try:
        start_time = time.time()
        
        # Uruchom skrypt
        result = subprocess.run([sys.executable, script_name], 
                              capture_output=True, 
                              text=True, 
                              encoding='utf-8',
                              errors='ignore')
        
        end_time = time.time()
        duration = end_time - start_time
        
        if result.returncode == 0:
            print(f"SUKCES: {description}")
            print(f"Czas wykonania: {duration:.2f} sekund")
            
            # Wyświetl ostatnie linie outputu
            output_lines = result.stdout.strip().split('\n')
            if len(output_lines) > 5:
                print("\nOstatnie linie outputu:")
                for line in output_lines[-5:]:
                    print(f"   {line}")
            
        else:
            print(f"BLAD: {description}")
            print(f"Kod błędu: {result.returncode}")
            print(f"Stderr: {result.stderr}")
            return False
            
    except Exception as e:
        print(f"Blad podczas uruchamiania {script_name}: {str(e)}")
        return False
    
    return True

def main():
    """Główna funkcja uruchamiająca cały proces"""
    print("KOMPLETNY PROCES PRZYGOTOWANIA DANYCH ML")
    print("Przykład: Pacjenci z cukrzycą")
    print("="*80)
    
    start_total_time = time.time()
    
    # Lista skryptów do uruchomienia (wersje bez emoji)
    scripts = [
        ("01_data_exploration_simple.py", "KROK 1: Pozyskiwanie i eksploracja danych"),
        ("02_data_cleaning_simple.py", "KROK 2: Czyszczenie i przetwarzanie danych"),
        ("03_feature_engineering_simple.py", "KROK 3: Feature Engineering"),
        ("04_data_splitting_simple.py", "KROK 4: Podział danych na zbiory treningowe i testowe"),
        ("05_model_training_simple.py", "KROK 5: Trenowanie modeli uczenia maszynowego")
    ]
    
    successful_steps = 0
    failed_steps = []
    
    # Uruchom każdy skrypt
    for script, description in scripts:
        success = run_script(script, description)
        
        if success:
            successful_steps += 1
        else:
            failed_steps.append((script, description))
            print(f"\nZATRZYMANO PROCES z powodu błędu w {script}")
            break
    
    end_total_time = time.time()
    total_duration = end_total_time - start_total_time
    
    # Podsumowanie
    print(f"\n{'='*80}")
    print("PODSUMOWANIE PROCESU")
    print(f"{'='*80}")
    
    print(f"Ukonczone kroki: {successful_steps}/{len(scripts)}")
    print(f"Calkowity czas: {total_duration:.2f} sekund")
    
    if successful_steps == len(scripts):
        print("\nWSZYSTKIE KROKI ZAKONCZONE POMYSLNIE!")
        print("\nWygenerowane pliki:")
        print("   Dane:")
        print("      - diabetes_dataset.csv")
        print("      - diabetes_cleaned.csv") 
        print("      - diabetes_engineered.csv")
        print("      - X_train.csv, X_val.csv, X_test.csv")
        print("      - y_train.csv, y_val.csv, y_test.csv")
        print("      - X_train_scaled.csv, X_val_scaled.csv, X_test_scaled.csv")
        print("      - scaler.pkl")
        print("   Modele:")
        print("      - model_*.pkl (wytrenowane modele)")
        print("      - best_model.pkl (najlepszy model)")
        print("   Wykresy:")
        print("      - correlation_matrix.png")
        print("      - feature_importance.png")
        print("      - data_split_visualization.png")
        print("      - data_split_pie_charts.png")
        print("      - model_comparison.png")
        print("      - roc_curve.png")
        print("   Raporty:")
        print("      - data_exploration_report.txt")
        print("      - data_cleaning_report.txt")
        print("      - feature_engineering_report.txt")
        print("      - data_splitting_report.txt")
        print("      - model_training_report.txt")
        
        print("\nPROCES ML ZAKONCZONY POMYSLNIE!")
        print("Masz teraz wytrenowane modele gotowe do predykcji!")
        
    else:
        print(f"\nPROCES ZAKONCZONY Z BLEDAMI")
        print("Błędy wystąpiły w:")
        for script, description in failed_steps:
            print(f"   - {script}: {description}")
        
        print("\nWSKAZOWKI:")
        print("1. Sprawdź czy wszystkie wymagane pakiety są zainstalowane")
        print("2. Uruchom: pip install -r requirements.txt")
        print("3. Sprawdź czy masz uprawnienia do zapisu w katalogu")
        print("4. Uruchom poszczególne skrypty osobno aby zdiagnozować problem")

if __name__ == "__main__":
    main()
