"""
KROK 4: Podział danych na zbiory treningowe, walidacyjne i testowe - wersja bez emoji
Ten skrypt demonstruje właściwy podział danych przed trenowaniem modeli ML
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import warnings
warnings.filterwarnings('ignore')

# Konfiguracja wyświetlania
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10
sns.set_style("whitegrid")

class DataSplitter:
    """Klasa do podziału danych na zbiory treningowe, walidacyjne i testowe"""
    
    def __init__(self, data_path='diabetes_engineered.csv'):
        """
        Inicjalizacja splittera danych
        
        Args:
            data_path (str): Ścieżka do pliku CSV z danymi po feature engineering
        """
        self.df = pd.read_csv(data_path)
        self.splitting_log = []
        
        print(f"Dane po feature engineering wczytane z pliku: {data_path}")
        print(f"Wymiary danych: {self.df.shape}")
        
        # Sprawdź rozkład zmiennej docelowej
        target_dist = self.df['has_diabetes'].value_counts(normalize=True) * 100
        print(f"\nRozkład zmiennej docelowej:")
        for label, percent in target_dist.items():
            status = "Zdrowy" if label == 0 else "Chory na cukrzycę"
            print(f"   {status}: {percent:.1f}%")
    
    def log_splitting_step(self, step, description, train_shape=None, val_shape=None, test_shape=None):
        """Loguje kroki podziału danych"""
        log_entry = {
            'step': step,
            'description': description,
            'train_shape': train_shape,
            'val_shape': val_shape,
            'test_shape': test_shape
        }
        
        self.splitting_log.append(log_entry)
        print(f"{step}: {description}")
        if train_shape:
            print(f"   Zbiór treningowy: {train_shape}")
        if val_shape:
            print(f"   Zbiór walidacyjny: {val_shape}")
        if test_shape:
            print(f"   Zbiór testowy: {test_shape}")
    
    def prepare_data(self):
        """Przygotowanie danych do podziału"""
        print("\nPRZYGOTOWANIE DANYCH DO PODZIAŁU")
        print("="*60)
        
        # Oddziel cechy od zmiennej docelowej
        X = self.df.drop(columns=['has_diabetes', 'patient_id'], errors='ignore')
        y = self.df['has_diabetes']
        
        # Usuń cechy z NaN (jeśli jakieś zostały)
        X = X.select_dtypes(include=[np.number])
        
        print(f"Cechy (X): {X.shape}")
        print(f"Zmienna docelowa (y): {y.shape}")
        print(f"Rozkład klas w y: {y.value_counts().to_dict()}")
        
        return X, y
    
    def train_validation_test_split(self, X, y, test_size=0.2, val_size=0.2, random_state=42):
        """Podział na zbiór treningowy, walidacyjny i testowy"""
        print(f"\nTRÓJPODZIAŁ DANYCH")
        print("="*60)
        
        # Pierwszy podział: trening+walidacja vs test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, 
            test_size=test_size, 
            random_state=random_state,
            stratify=y
        )
        
        # Drugi podział: trening vs walidacja
        val_size_adjusted = val_size / (1 - test_size)  # Dostosuj rozmiar dla pozostałych danych
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp,
            test_size=val_size_adjusted,
            random_state=random_state,
            stratify=y_temp
        )
        
        self.log_splitting_step(
            "Trójpodział danych",
            f"Trening: {100-test_size*100-val_size*100:.0f}%, Walidacja: {val_size*100:.0f}%, Test: {test_size*100:.0f}%",
            X_train.shape,
            X_val.shape,
            X_test.shape
        )
        
        # Sprawdź rozkład klas w każdym zbiorze
        for name, X_set, y_set in [("treningowy", X_train, y_train), 
                                  ("walidacyjny", X_val, y_val), 
                                  ("testowy", X_test, y_test)]:
            print(f"\nRozkład klas w zbiorze {name}:")
            dist = y_set.value_counts(normalize=True) * 100
            for label, percent in dist.items():
                status = "Zdrowy" if label == 0 else "Chory"
                print(f"   {status}: {percent:.1f}%")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def scale_data(self, X_train, X_val, X_test):
        """Skalowanie danych"""
        print(f"\nSKALOWANIE DANYCH")
        print("="*60)
        
        scaler = StandardScaler()
        
        # Dopasuj scaler tylko do danych treningowych
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        X_test_scaled = scaler.transform(X_test)
        
        print("Dane przeskalowane (StandardScaler)")
        print(f"   Średnia treningowa: {X_train_scaled.mean():.6f}")
        print(f"   Odchylenie standardowe treningowe: {X_train_scaled.std():.6f}")
        print(f"   Średnia walidacyjna: {X_val_scaled.mean():.6f}")
        print(f"   Średnia testowa: {X_test_scaled.mean():.6f}")
        
        return X_train_scaled, X_val_scaled, X_test_scaled, scaler
    
    def validate_split_quality(self, X_train, X_val, X_test, y_train, y_val, y_test):
        """Walidacja jakości podziału danych"""
        print(f"\nWALIDACJA JAKOŚCI PODZIAŁU")
        print("="*60)
        
        # Sprawdź czy rozkłady są podobne
        train_dist = y_train.value_counts(normalize=True)
        val_dist = y_val.value_counts(normalize=True)
        test_dist = y_test.value_counts(normalize=True)
        
        print("Porównanie rozkładów klas:")
        print(f"   Trening:  Klasa 0={train_dist.get(0, 0)*100:.1f}%, Klasa 1={train_dist.get(1, 0)*100:.1f}%")
        print(f"   Walidacja: Klasa 0={val_dist.get(0, 0)*100:.1f}%, Klasa 1={val_dist.get(1, 0)*100:.1f}%")
        print(f"   Test:      Klasa 0={test_dist.get(0, 0)*100:.1f}%, Klasa 1={test_dist.get(1, 0)*100:.1f}%")
        
        # Sprawdź różnice w rozkładach
        max_diff_train_val = max(abs(train_dist.get(0, 0) - val_dist.get(0, 0)),
                                abs(train_dist.get(1, 0) - val_dist.get(1, 0)))
        max_diff_train_test = max(abs(train_dist.get(0, 0) - test_dist.get(0, 0)),
                                 abs(train_dist.get(1, 0) - test_dist.get(1, 0)))
        
        print(f"\nMaksymalna różnica w rozkładach:")
        print(f"   Trening vs Walidacja: {max_diff_train_val*100:.2f}%")
        print(f"   Trening vs Test: {max_diff_train_test*100:.2f}%")
        
        # Ocena jakości podziału
        if max_diff_train_val < 0.05 and max_diff_train_test < 0.05:
            print("Podział danych jest wysokiej jakości (różnice < 5%)")
        elif max_diff_train_val < 0.1 and max_diff_train_test < 0.1:
            print("Podział danych jest średniej jakości (różnice < 10%)")
        else:
            print("Podział danych wymaga poprawy (różnice > 10%)")
    
    def quick_model_test(self, X_train, X_val, X_test, y_train, y_val, y_test):
        """Szybki test modeli na podzielonych danych"""
        print(f"\nSZYBKI TEST MODELI")
        print("="*60)
        
        models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)
        }
        
        results = {}
        
        for name, model in models.items():
            print(f"\nTestowanie {name}:")
            
            # Trenuj model
            model.fit(X_train, y_train)
            
            # Predykcje
            y_val_pred = model.predict(X_val)
            y_test_pred = model.predict(X_test)
            
            # Metryki
            val_accuracy = model.score(X_val, y_val)
            test_accuracy = model.score(X_test, y_test)
            
            try:
                val_auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
                test_auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
            except:
                val_auc = 0
                test_auc = 0
            
            results[name] = {
                'val_accuracy': val_accuracy,
                'test_accuracy': test_accuracy,
                'val_auc': val_auc,
                'test_auc': test_auc
            }
            
            print(f"   Dokładność walidacyjna: {val_accuracy:.3f}")
            print(f"   Dokładność testowa: {test_accuracy:.3f}")
            print(f"   AUC walidacyjne: {val_auc:.3f}")
            print(f"   AUC testowe: {test_auc:.3f}")
        
        return results
    
    def visualize_data_split(self, y_train, y_val, y_test):
        """Wizualizacja podziału danych"""
        print(f"\nWIZUALIZACJA PODZIAŁU DANYCH")
        print("="*60)
        
        # Przygotuj dane do wizualizacji
        split_data = {
            'Trening': y_train.value_counts(),
            'Walidacja': y_val.value_counts(),
            'Test': y_test.value_counts()
        }
        
        # Wykres słupkowy
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Wykres 1: Liczby bezwzględne
        split_df = pd.DataFrame(split_data).fillna(0)
        split_df.plot(kind='bar', ax=ax1, color=['skyblue', 'lightcoral', 'lightgreen'])
        ax1.set_title('Rozkład klas w zbiorach (liczby bezwzględne)', fontweight='bold')
        ax1.set_xlabel('Klasa (0=Zdrowy, 1=Chory)')
        ax1.set_ylabel('Liczba próbek')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Wykres 2: Procenty
        split_percent = pd.DataFrame({
            name: counts / counts.sum() * 100 
            for name, counts in split_data.items()
        }).fillna(0)
        
        split_percent.plot(kind='bar', ax=ax2, color=['skyblue', 'lightcoral', 'lightgreen'])
        ax2.set_title('Rozkład klas w zbiorach (procenty)', fontweight='bold')
        ax2.set_xlabel('Klasa (0=Zdrowy, 1=Chory)')
        ax2.set_ylabel('Procent')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('data_split_visualization.png', dpi=300, bbox_inches='tight')
        plt.close()  # Zamknij wykres
        
        # Wykres kołowy dla każdego zbioru
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        for i, (name, y_data) in enumerate([('Trening', y_train), ('Walidacja', y_val), ('Test', y_test)]):
            counts = y_data.value_counts()
            labels = ['Zdrowy', 'Chory']
            colors = ['lightblue', 'lightcoral']
            
            axes[i].pie(counts.values, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
            axes[i].set_title(f'Rozkład klas - {name}', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('data_split_pie_charts.png', dpi=300, bbox_inches='tight')
        plt.close()  # Zamknij wykres
    
    def save_split_data(self, X_train, X_val, X_test, y_train, y_val, y_test, 
                       X_train_scaled, X_val_scaled, X_test_scaled, scaler):
        """Zapisuje podzielone dane"""
        print(f"\nZAPISYWANIE PODZIELONYCH DANYCH")
        print("="*60)
        
        # Zapisz dane surowe
        pd.DataFrame(X_train, columns=X_train.columns).to_csv('X_train.csv', index=False)
        pd.DataFrame(X_val, columns=X_val.columns).to_csv('X_val.csv', index=False)
        pd.DataFrame(X_test, columns=X_test.columns).to_csv('X_test.csv', index=False)
        y_train.to_csv('y_train.csv', index=False)
        y_val.to_csv('y_val.csv', index=False)
        y_test.to_csv('y_test.csv', index=False)
        
        # Zapisz dane przeskalowane
        pd.DataFrame(X_train_scaled, columns=X_train.columns).to_csv('X_train_scaled.csv', index=False)
        pd.DataFrame(X_val_scaled, columns=X_val.columns).to_csv('X_val_scaled.csv', index=False)
        pd.DataFrame(X_test_scaled, columns=X_test.columns).to_csv('X_test_scaled.csv', index=False)
        
        # Zapisz scaler
        import joblib
        joblib.dump(scaler, 'scaler.pkl')
        
        print("Podzielone dane zapisane:")
        print("   - X_train.csv, X_val.csv, X_test.csv (cechy)")
        print("   - y_train.csv, y_val.csv, y_test.csv (zmienne docelowe)")
        print("   - X_train_scaled.csv, X_val_scaled.csv, X_test_scaled.csv (cechy przeskalowane)")
        print("   - scaler.pkl (obiekt skalowania)")
    
    def create_splitting_report(self, results):
        """Tworzy raport podziału danych"""
        print(f"\nRAPORT PODZIAŁU DANYCH")
        print("="*60)
        
        # Zapisz raport
        with open('data_splitting_report.txt', 'w', encoding='utf-8') as f:
            f.write("RAPORT PODZIAŁU DANYCH\n")
            f.write("="*40 + "\n\n")
            
            f.write("Kroki podziału danych:\n")
            for log_entry in self.splitting_log:
                f.write(f"- {log_entry['step']}: {log_entry['description']}\n")
            
            f.write(f"\nWyniki szybkiego testu modeli:\n")
            for model_name, metrics in results.items():
                f.write(f"{model_name}:\n")
                f.write(f"  Dokładność walidacyjna: {metrics['val_accuracy']:.3f}\n")
                f.write(f"  Dokładność testowa: {metrics['test_accuracy']:.3f}\n")
                f.write(f"  AUC walidacyjne: {metrics['val_auc']:.3f}\n")
                f.write(f"  AUC testowe: {metrics['test_auc']:.3f}\n\n")
        
        print("Raport zapisany jako: data_splitting_report.txt")
    
    def split_data(self):
        """Wykonuje kompletny proces podziału danych"""
        print("ROZPOCZYNAM PROCES PODZIAŁU DANYCH")
        print("="*60)
        
        # 1. Przygotowanie danych
        X, y = self.prepare_data()
        
        # 2. Trójpodział danych
        X_train, X_val, X_test, y_train, y_val, y_test = self.train_validation_test_split(
            X, y, test_size=0.2, val_size=0.2
        )
        
        # 3. Skalowanie danych
        X_train_scaled, X_val_scaled, X_test_scaled, scaler = self.scale_data(
            X_train, X_val, X_test
        )
        
        # 4. Walidacja jakości podziału
        self.validate_split_quality(X_train, X_val, X_test, y_train, y_val, y_test)
        
        # 5. Szybki test modeli
        results = self.quick_model_test(X_train, X_val, X_test, y_train, y_val, y_test)
        
        # 6. Wizualizacja podziału
        self.visualize_data_split(y_train, y_val, y_test)
        
        # 7. Zapisanie danych
        self.save_split_data(X_train, X_val, X_test, y_train, y_val, y_test,
                           X_train_scaled, X_val_scaled, X_test_scaled, scaler)
        
        # 8. Raport
        self.create_splitting_report(results)
        
        return {
            'X_train': X_train, 'X_val': X_val, 'X_test': X_test,
            'y_train': y_train, 'y_val': y_val, 'y_test': y_test,
            'X_train_scaled': X_train_scaled, 'X_val_scaled': X_val_scaled, 'X_test_scaled': X_test_scaled,
            'scaler': scaler, 'results': results
        }

def main():
    """Główna funkcja do uruchomienia podziału danych"""
    print("KROK 4: PODZIAŁ DANYCH NA ZBIORY TRENINGOWE I TESTOWE")
    print("="*60)
    
    # Utwórz splitter danych
    splitter = DataSplitter()
    
    # Wykonaj podział danych
    results = splitter.split_data()
    
    print("\nPodział danych zakończony!")
    print("Wygenerowane pliki:")
    print("   - X_train.csv, X_val.csv, X_test.csv (cechy)")
    print("   - y_train.csv, y_val.csv, y_test.csv (zmienne docelowe)")
    print("   - X_train_scaled.csv, X_val_scaled.csv, X_test_scaled.csv (cechy przeskalowane)")
    print("   - scaler.pkl (obiekt skalowania)")
    print("   - data_split_visualization.png (wykresy słupkowe)")
    print("   - data_split_pie_charts.png (wykresy kołowe)")
    print("   - data_splitting_report.txt (raport)")
    
    return splitter, results

if __name__ == "__main__":
    splitter, results = main()
