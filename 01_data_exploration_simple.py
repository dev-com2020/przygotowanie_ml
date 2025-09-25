"""
KROK 1: Pozyskiwanie i eksploracja danych - wersja bez emoji
Ten skrypt demonstruje pierwszy etap procesu ML - zrozumienie danych
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from data_generation import generate_diabetes_dataset
import warnings
warnings.filterwarnings('ignore')

# Konfiguracja wyświetlania
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10
sns.set_style("whitegrid")

class DataExplorer:
    """Klasa do eksploracji i analizy danych"""
    
    def __init__(self, data_path=None):
        """
        Inicjalizacja eksploratora danych
        
        Args:
            data_path (str): Ścieżka do pliku CSV z danymi
        """
        if data_path:
            self.df = pd.read_csv(data_path)
            print(f"Dane wczytane z pliku: {data_path}")
        else:
            print("Generowanie nowych danych...")
            self.df = generate_diabetes_dataset(1000)
            self.df.to_csv('diabetes_dataset.csv', index=False)
            print("Dane wygenerowane i zapisane")
        
        self._basic_info()
    
    def _basic_info(self):
        """Wyświetla podstawowe informacje o zbiorze danych"""
        print("\n" + "="*60)
        print("PODSTAWOWE INFORMACJE O ZBIORZE DANYCH")
        print("="*60)
        
        print(f"Wymiary zbioru: {self.df.shape[0]} wierszy x {self.df.shape[1]} kolumn")
        print(f"Zmienna docelowa: 'has_diabetes' (0=zdrowy, 1=chory)")
        print(f"Rozkład klasy docelowej:")
        
        target_counts = self.df['has_diabetes'].value_counts()
        for label, count in target_counts.items():
            percentage = count / len(self.df) * 100
            status = "Zdrowy" if label == 0 else "Chory na cukrzycę"
            print(f"   {status}: {count} ({percentage:.1f}%)")
    
    def data_overview(self):
        """Przegląd danych - pierwsze wiersze, typy danych, brakujące wartości"""
        print("\n" + "="*60)
        print("PRZEGLĄD DANYCH")
        print("="*60)
        
        # Pierwsze 5 wierszy
        print("\nPierwsze 5 wierszy:")
        print(self.df.head())
        
        # Informacje o typach danych
        print("\nTypy danych:")
        print(self.df.dtypes)
        
        # Brakujące wartości
        print("\nBrakujące wartości:")
        missing_data = self.df.isnull().sum()
        missing_percent = (missing_data / len(self.df)) * 100
        
        missing_df = pd.DataFrame({
            'Brakujace_wartosci': missing_data,
            'Procent': missing_percent.round(2)
        })
        missing_df = missing_df[missing_df['Brakujace_wartosci'] > 0]
        
        # Zwróć Series missing_data dla dalszego użycia
        missing_data_filtered = missing_data[missing_data > 0]
        
        if len(missing_df) > 0:
            print(missing_df)
        else:
            print("   Brak brakujących wartości!")
        
        # Duplikaty
        duplicates = self.df.duplicated().sum()
        print(f"\nDuplikaty: {duplicates}")
        
        return missing_data_filtered
    
    def descriptive_statistics(self):
        """Statystyki opisowe dla zmiennych numerycznych"""
        print("\n" + "="*60)
        print("STATYSTYKI OPISOWE")
        print("="*60)
        
        # Wybierz tylko zmienne numeryczne
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        
        print("\nPodsumowanie statystyczne:")
        stats = self.df[numeric_cols].describe()
        print(stats.round(2))
        
        return stats
    
    def target_analysis(self):
        """Analiza zmiennej docelowej"""
        print("\n" + "="*60)
        print("ANALIZA ZMIENNEJ DOCELOWEJ")
        print("="*60)
        
        target = 'has_diabetes'
        
        # Rozkład
        target_counts = self.df[target].value_counts()
        target_percent = self.df[target].value_counts(normalize=True) * 100
        
        print(f"\nRozkład zmiennej docelowej '{target}':")
        for label, (count, percent) in enumerate(zip(target_counts, target_percent)):
            status = "Zdrowy" if label == 0 else "Chory na cukrzycę"
            print(f"   {status}: {count} ({percent:.1f}%)")
        
        # Analiza dla każdej klasy
        print(f"\nAnaliza dla każdej klasy:")
        
        for label in [0, 1]:
            status = "Zdrowi" if label == 0 else "Chorzy"
            subset = self.df[self.df[target] == label]
            
            print(f"\n{status} pacjenci (n={len(subset)}):")
            
            # Średni wiek
            avg_age = subset['age'].mean()
            print(f"   Średni wiek: {avg_age:.1f} lat")
            
            # Średni BMI
            avg_bmi = subset['bmi'].mean()
            print(f"   Średni BMI: {avg_bmi:.1f}")
            
            # Średni poziom glukozy
            avg_glucose = subset['glucose'].mean()
            print(f"   Średni poziom glukozy: {avg_glucose:.1f} mg/dL")
            
            # Rozkład płci
            gender_dist = subset['gender'].value_counts(normalize=True) * 100
            print(f"   Rozkład płci: M={gender_dist.get('M', 0):.1f}%, F={gender_dist.get('F', 0):.1f}%")
    
    def correlation_analysis(self):
        """Analiza korelacji między zmiennymi"""
        print("\n" + "="*60)
        print("ANALIZA KORELACJI")
        print("="*60)
        
        # Wybierz zmienne numeryczne
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        
        # Macierz korelacji
        correlation_matrix = self.df[numeric_cols].corr()
        
        print("\nMacierz korelacji (najważniejsze korelacje z 'has_diabetes'):")
        target_corr = correlation_matrix['has_diabetes'].abs().sort_values(ascending=False)
        print(target_corr.round(3))
        
        # Wizualizacja korelacji
        plt.figure(figsize=(12, 10))
        mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
        sns.heatmap(correlation_matrix, 
                   mask=mask,
                   annot=True, 
                   cmap='RdYlBu_r', 
                   center=0,
                   square=True,
                   fmt='.2f',
                   cbar_kws={"shrink": .8})
        plt.title('Macierz korelacji między zmiennymi', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig('correlation_matrix.png', dpi=300, bbox_inches='tight')
        plt.close()  # Zamknij wykres zamiast plt.show()
        
        return correlation_matrix
    
    def generate_report(self):
        """Generuje kompletny raport eksploracji danych"""
        print("\n" + "="*80)
        print("GENEROWANIE RAPORTU EKSPLORACJI DANYCH")
        print("="*80)
        
        # Wykonaj wszystkie analizy
        missing_data = self.data_overview()
        stats = self.descriptive_statistics()
        self.target_analysis()
        correlation_matrix = self.correlation_analysis()
        
        # Zapisz raport do pliku
        with open('data_exploration_report.txt', 'w', encoding='utf-8') as f:
            f.write("RAPORT EKSPLORACJI DANYCH - PACJENCI Z CUKRZYCĄ\n")
            f.write("="*60 + "\n\n")
            
            f.write(f"Wymiary zbioru: {self.df.shape[0]} wierszy x {self.df.shape[1]} kolumn\n")
            f.write(f"Rozkład klasy docelowej:\n")
            target_counts = self.df['has_diabetes'].value_counts()
            for label, count in target_counts.items():
                percentage = count / len(self.df) * 100
                status = "Zdrowy" if label == 0 else "Chory na cukrzycę"
                f.write(f"   {status}: {count} ({percentage:.1f}%)\n")
            
            f.write(f"\nBrakujące wartości:\n")
            if len(missing_data) > 0:
                for col in missing_data.index:
                    missing_count = missing_data[col]
                    missing_percent = (missing_count / len(self.df)) * 100
                    f.write(f"   {col}: {missing_count} ({missing_percent:.1f}%)\n")
            else:
                f.write("   Brak brakujących wartości\n")
            
            f.write(f"\nNajważniejsze korelacje z has_diabetes:\n")
            target_corr = correlation_matrix['has_diabetes'].abs().sort_values(ascending=False)
            for var, corr in target_corr.head(10).items():
                f.write(f"   {var}: {corr:.3f}\n")
        
        print("Raport zapisany jako 'data_exploration_report.txt'")
        
        return {
            'missing_data': missing_data,
            'stats': stats,
            'correlation_matrix': correlation_matrix
        }

def main():
    """Główna funkcja do uruchomienia eksploracji danych"""
    print("KROK 1: POZYSKIWANIE I EKSPLORACJA DANYCH")
    print("="*60)
    
    # Utwórz eksplorator danych
    explorer = DataExplorer()
    
    # Wygeneruj kompletny raport
    report = explorer.generate_report()
    
    print("\nEksploracja danych zakończona!")
    print("Wygenerowane pliki:")
    print("   - diabetes_dataset.csv (dane)")
    print("   - correlation_matrix.png (wykres korelacji)")
    print("   - data_exploration_report.txt (raport tekstowy)")
    
    return explorer, report

if __name__ == "__main__":
    explorer, report = main()
