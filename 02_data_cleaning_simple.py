"""
KROK 2: Czyszczenie i przetwarzanie danych - wersja bez emoji
Ten skrypt demonstruje proces czyszczenia danych przed analizą ML
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler, RobustScaler
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Konfiguracja wyświetlania
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10
sns.set_style("whitegrid")

class DataCleaner:
    """Klasa do czyszczenia i przetwarzania danych"""
    
    def __init__(self, data_path='diabetes_dataset.csv'):
        """
        Inicjalizacja czyszczącego danych
        
        Args:
            data_path (str): Ścieżka do pliku CSV z danymi
        """
        self.df = pd.read_csv(data_path)
        self.df_cleaned = self.df.copy()
        self.cleaning_log = []
        
        print(f"Dane wczytane z pliku: {data_path}")
        print(f"Wymiary przed czyszczeniem: {self.df.shape}")
    
    def log_cleaning_step(self, step, description, before_shape=None, after_shape=None):
        """Loguje kroki czyszczenia danych"""
        if before_shape is None:
            before_shape = self.df_cleaned.shape
        if after_shape is None:
            after_shape = self.df_cleaned.shape
            
        log_entry = {
            'step': step,
            'description': description,
            'before': before_shape,
            'after': after_shape,
            'rows_removed': before_shape[0] - after_shape[0],
            'cols_removed': before_shape[1] - after_shape[1]
        }
        
        self.cleaning_log.append(log_entry)
        print(f"{step}: {description}")
        if log_entry['rows_removed'] > 0 or log_entry['cols_removed'] > 0:
            print(f"   Usunięto: {log_entry['rows_removed']} wierszy, {log_entry['cols_removed']} kolumn")
    
    def analyze_missing_data(self):
        """Analiza brakujących danych"""
        print("\n" + "="*60)
        print("ANALIZA BRAKUJĄCYCH DANYCH")
        print("="*60)
        
        missing_data = self.df_cleaned.isnull().sum()
        missing_percent = (missing_data / len(self.df_cleaned)) * 100
        
        missing_df = pd.DataFrame({
            'Brakujące wartości': missing_data,
            'Procent': missing_percent.round(2)
        })
        missing_df = missing_df[missing_df['Brakujące wartości'] > 0]
        
        if len(missing_df) > 0:
            print("\nKolumny z brakującymi wartościami:")
            print(missing_df)
        else:
            print("Brak brakujących wartości!")
        
        return missing_df
    
    def handle_missing_values(self, strategy='knn'):
        """
        Obsługa brakujących wartości
        
        Args:
            strategy (str): Strategia imputacji ('mean', 'median', 'mode', 'knn', 'drop')
        """
        print(f"\nOBSŁUGA BRAKUJĄCYCH WARTOŚCI (strategia: {strategy})")
        print("="*60)
        
        before_shape = self.df_cleaned.shape
        
        # Sprawdź które kolumny mają brakujące wartości
        missing_cols = self.df_cleaned.columns[self.df_cleaned.isnull().any()].tolist()
        
        if not missing_cols:
            print("Brak brakujących wartości do obsłużenia")
            return
        
        print(f"Kolumny z brakującymi wartościami: {missing_cols}")
        
        if strategy == 'knn':
            # KNN Imputation
            numeric_cols = self.df_cleaned.select_dtypes(include=[np.number]).columns
            numeric_missing = [col for col in missing_cols if col in numeric_cols]
            
            if numeric_missing:
                # Użyj KNN tylko dla zmiennych numerycznych
                knn_imputer = KNNImputer(n_neighbors=5)
                self.df_cleaned[numeric_missing] = knn_imputer.fit_transform(
                    self.df_cleaned[numeric_missing]
                )
                print(f"   KNN imputacja dla: {numeric_missing}")
            
            # Dla zmiennych kategorycznych - moda
            categorical_cols = self.df_cleaned.select_dtypes(include=['object']).columns
            categorical_missing = [col for col in missing_cols if col in categorical_cols]
            
            for col in categorical_missing:
                mode_value = self.df_cleaned[col].mode()[0]
                self.df_cleaned[col].fillna(mode_value, inplace=True)
                print(f"   {col}: zastąpiono modą = {mode_value}")
            
            self.log_cleaning_step(
                "KNN Imputacja", 
                f"Zastąpiono brakujące wartości w {len(missing_cols)} kolumnach",
                before_shape
            )
    
    def handle_duplicates(self):
        """Obsługa duplikatów"""
        print("\nOBSŁUGA DUPLIKATÓW")
        print("="*60)
        
        before_shape = self.df_cleaned.shape
        
        # Sprawdź duplikaty
        duplicates = self.df_cleaned.duplicated().sum()
        print(f"Znaleziono {duplicates} duplikatów")
        
        if duplicates > 0:
            # Usuń duplikaty
            self.df_cleaned = self.df_cleaned.drop_duplicates()
            
            self.log_cleaning_step(
                "Usuwanie duplikatów", 
                f"Usunieto {duplicates} duplikatów",
                before_shape
            )
        else:
            print("Brak duplikatów do usunięcia")
    
    def validate_data_types(self):
        """Walidacja typów danych"""
        print("\nWALIDACJA TYPÓW DANYCH")
        print("="*60)
        
        # Sprawdź czy zmienne numeryczne rzeczywiście są numeryczne
        numeric_cols = ['age', 'bmi', 'glucose', 'blood_pressure_systolic', 
                       'blood_pressure_diastolic', 'skin_thickness', 'insulin']
        
        for col in numeric_cols:
            if col in self.df_cleaned.columns:
                # Sprawdź czy można przekonwertować na numeryczne
                try:
                    pd.to_numeric(self.df_cleaned[col], errors='raise')
                    print(f"{col}: typ danych OK")
                except:
                    print(f"{col}: problem z typem danych")
                    # Spróbuj naprawić
                    self.df_cleaned[col] = pd.to_numeric(self.df_cleaned[col], errors='coerce')
    
    def create_data_quality_report(self):
        """Tworzy raport jakości danych"""
        print("\nRAPORT JAKOŚCI DANYCH")
        print("="*60)
        
        print("\nPodsumowanie czyszczenia:")
        for log_entry in self.cleaning_log:
            print(f"   {log_entry['step']}: {log_entry['description']}")
        
        print(f"\nWymiary po czyszczeniu: {self.df_cleaned.shape}")
        
        # Sprawdź brakujące wartości
        missing_after = self.df_cleaned.isnull().sum().sum()
        print(f"Brakujące wartości po czyszczeniu: {missing_after}")
        
        # Sprawdź duplikaty
        duplicates_after = self.df_cleaned.duplicated().sum()
        print(f"Duplikaty po czyszczeniu: {duplicates_after}")
        
        # Sprawdź rozkład zmiennej docelowej
        target_dist = self.df_cleaned['has_diabetes'].value_counts(normalize=True) * 100
        print(f"\nRozkład zmiennej docelowej po czyszczeniu:")
        for label, percent in target_dist.items():
            status = "Zdrowy" if label == 0 else "Chory na cukrzycę"
            print(f"   {status}: {percent:.1f}%")
        
        return {
            'final_shape': self.df_cleaned.shape,
            'missing_values': missing_after,
            'duplicates': duplicates_after,
            'target_distribution': target_dist,
            'cleaning_log': self.cleaning_log
        }
    
    def save_cleaned_data(self, filename='diabetes_cleaned.csv'):
        """Zapisuje oczyszczone dane"""
        self.df_cleaned.to_csv(filename, index=False)
        print(f"\nOczyszczone dane zapisane jako: {filename}")
        
        # Zapisz raport czyszczenia
        with open('data_cleaning_report.txt', 'w', encoding='utf-8') as f:
            f.write("RAPORT CZYSZCZENIA DANYCH\n")
            f.write("="*40 + "\n\n")
            
            f.write(f"Wymiary przed czyszczeniem: {self.df.shape}\n")
            f.write(f"Wymiary po czyszczeniu: {self.df_cleaned.shape}\n\n")
            
            f.write("Kroki czyszczenia:\n")
            for log_entry in self.cleaning_log:
                f.write(f"- {log_entry['step']}: {log_entry['description']}\n")
            
            f.write(f"\nBrakujące wartości po czyszczeniu: {self.df_cleaned.isnull().sum().sum()}\n")
            f.write(f"Duplikaty po czyszczeniu: {self.df_cleaned.duplicated().sum()}\n")
        
        print(f"Raport czyszczenia zapisany jako: data_cleaning_report.txt")
    
    def clean_data(self):
        """Wykonuje kompletny proces czyszczenia danych"""
        print("ROZPOCZYNAM PROCES CZYSZCZENIA DANYCH")
        print("="*60)
        
        # 1. Analiza brakujących danych
        missing_analysis = self.analyze_missing_data()
        
        # 2. Obsługa brakujących wartości
        self.handle_missing_values(strategy='knn')
        
        # 3. Obsługa duplikatów
        self.handle_duplicates()
        
        # 4. Walidacja typów danych
        self.validate_data_types()
        
        # 5. Raport jakości
        quality_report = self.create_data_quality_report()
        
        # 6. Zapisanie oczyszczonych danych
        self.save_cleaned_data()
        
        return quality_report

def main():
    """Główna funkcja do uruchomienia czyszczenia danych"""
    print("KROK 2: CZYSZCZENIE I PRZETWARZANIE DANYCH")
    print("="*60)
    
    # Utwórz czyszczący danych
    cleaner = DataCleaner()
    
    # Wykonaj czyszczenie
    quality_report = cleaner.clean_data()
    
    print("\nCzyszczenie danych zakończone!")
    print("Wygenerowane pliki:")
    print("   - diabetes_cleaned.csv (oczyszczone dane)")
    print("   - data_cleaning_report.txt (raport czyszczenia)")
    
    return cleaner, quality_report

if __name__ == "__main__":
    cleaner, quality_report = main()
