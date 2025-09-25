"""
KROK 3: Feature Engineering - wersja bez emoji
Ten skrypt demonstruje tworzenie i selekcję cech dla modeli ML
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder, OneHotEncoder
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif, RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import warnings
warnings.filterwarnings('ignore')

# Konfiguracja wyświetlania
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10
sns.set_style("whitegrid")

class FeatureEngineer:
    """Klasa do tworzenia i selekcji cech"""
    
    def __init__(self, data_path='diabetes_cleaned.csv'):
        """
        Inicjalizacja inżyniera cech
        
        Args:
            data_path (str): Ścieżka do pliku CSV z oczyszczonymi danymi
        """
        self.df = pd.read_csv(data_path)
        self.df_engineered = self.df.copy()
        self.feature_engineering_log = []
        
        print(f"Oczyszczone dane wczytane z pliku: {data_path}")
        print(f"Wymiary przed feature engineering: {self.df.shape}")
    
    def log_feature_step(self, step, description, features_added=None, features_removed=None):
        """Loguje kroki feature engineering"""
        log_entry = {
            'step': step,
            'description': description,
            'features_added': features_added or [],
            'features_removed': features_removed or [],
            'final_features': self.df_engineered.shape[1]
        }
        
        self.feature_engineering_log.append(log_entry)
        print(f"{step}: {description}")
        if features_added:
            print(f"   Dodano cechy: {features_added}")
        if features_removed:
            print(f"   Usunięto cechy: {features_removed}")
    
    def create_basic_features(self):
        """Tworzenie podstawowych cech pochodnych"""
        print("\nTWORZENIE PODSTAWOWYCH CECH")
        print("="*60)
        
        features_added = []
        
        # 1. Kategorie wiekowe
        self.df_engineered['age_group'] = pd.cut(
            self.df_engineered['age'], 
            bins=[0, 30, 45, 60, 100], 
            labels=['mlody', 'sredni', 'starszy', 'senior']
        )
        features_added.append('age_group')
        
        # 2. Kategorie BMI
        self.df_engineered['bmi_category'] = pd.cut(
            self.df_engineered['bmi'],
            bins=[0, 18.5, 25, 30, 100],
            labels=['niedowaga', 'normalne', 'nadwaga', 'otylosc']
        )
        features_added.append('bmi_category')
        
        # 3. Kategorie poziomu glukozy
        self.df_engineered['glucose_level'] = pd.cut(
            self.df_engineered['glucose'],
            bins=[0, 100, 125, 200, 300],
            labels=['normalny', 'podwyzszony', 'wysoki', 'bardzo_wysoki']
        )
        features_added.append('glucose_level')
        
        # 4. Stosunek ciśnienia skurczowego do rozkurczowego
        self.df_engineered['bp_ratio'] = (
            self.df_engineered['blood_pressure_systolic'] / 
            self.df_engineered['blood_pressure_diastolic']
        )
        features_added.append('bp_ratio')
        
        # 5. BMI * Wiek (interakcja)
        self.df_engineered['bmi_age_interaction'] = (
            self.df_engineered['bmi'] * self.df_engineered['age']
        )
        features_added.append('bmi_age_interaction')
        
        # 6. Poziom ryzyka na podstawie BMI i glukozy
        risk_score = 0
        risk_score += np.where(self.df_engineered['bmi'] > 30, 2, 0)  # Otyłość
        risk_score += np.where(self.df_engineered['bmi'] > 25, 1, 0)  # Nadwaga
        risk_score += np.where(self.df_engineered['glucose'] > 125, 2, 0)  # Wysoka glukoza
        risk_score += np.where(self.df_engineered['glucose'] > 100, 1, 0)  # Podwyższona glukoza
        risk_score += np.where(self.df_engineered['blood_pressure_systolic'] > 140, 1, 0)  # Wysokie ciśnienie
        
        self.df_engineered['risk_score'] = risk_score
        features_added.append('risk_score')
        
        # 7. Cukrzyca w rodzinie * BMI
        self.df_engineered['family_bmi_interaction'] = (
            self.df_engineered['family_history_diabetes'] * self.df_engineered['bmi']
        )
        features_added.append('family_bmi_interaction')
        
        self.log_feature_step(
            "Tworzenie podstawowych cech",
            "Utworzono 7 nowych cech kategorycznych i numerycznych",
            features_added
        )
    
    def encode_categorical_features(self):
        """Kodowanie cech kategorycznych"""
        print("\nKODOWANIE CECH KATEGORYCZNYCH")
        print("="*60)
        
        features_added = []
        features_removed = []
        
        # Identyfikuj cechy kategoryczne
        categorical_features = self.df_engineered.select_dtypes(include=['object', 'category']).columns.tolist()
        print(f"Cechy kategoryczne do zakodowania: {categorical_features}")
        
        for feature in categorical_features:
            if feature == 'patient_id':  # Pomiń ID pacjenta
                continue
            
            # One-Hot Encoding dla cech z niewielką liczbą kategorii
            if self.df_engineered[feature].nunique() <= 10:
                # One-Hot Encoding
                dummies = pd.get_dummies(self.df_engineered[feature], prefix=feature)
                self.df_engineered = pd.concat([self.df_engineered, dummies], axis=1)
                features_added.extend(dummies.columns.tolist())
                features_removed.append(feature)
                
                print(f"   {feature}: One-Hot Encoding -> {len(dummies.columns)} cech")
            
            else:
                # Label Encoding dla cech z wieloma kategoriami
                le = LabelEncoder()
                self.df_engineered[f'{feature}_encoded'] = le.fit_transform(
                    self.df_engineered[feature].astype(str)
                )
                features_added.append(f'{feature}_encoded')
                features_removed.append(feature)
                
                print(f"   {feature}: Label Encoding")
        
        # Usuń oryginalne cechy kategoryczne
        self.df_engineered = self.df_engineered.drop(columns=features_removed)
        
        self.log_feature_step(
            "Kodowanie cech kategorycznych",
            f"Zakodowano {len(categorical_features)} cech kategorycznych",
            features_added,
            features_removed
        )
    
    def scale_features(self, method='standard'):
        """
        Skalowanie cech numerycznych
        
        Args:
            method (str): Metoda skalowania ('standard', 'minmax', 'robust')
        """
        print(f"\nSKALOWANIE CECH (metoda: {method})")
        print("="*60)
        
        # Wybierz cechy numeryczne (pomiń zmienną docelową i ID)
        numeric_features = self.df_engineered.select_dtypes(include=[np.number]).columns.tolist()
        numeric_features = [col for col in numeric_features 
                          if col not in ['has_diabetes', 'patient_id']]
        
        print(f"Cechy do skalowania: {len(numeric_features)}")
        
        # Wybierz metodę skalowania
        if method == 'standard':
            scaler = StandardScaler()
        elif method == 'minmax':
            scaler = MinMaxScaler()
        elif method == 'robust':
            scaler = RobustScaler()
        
        # Skaluj cechy
        self.df_engineered[numeric_features] = scaler.fit_transform(
            self.df_engineered[numeric_features]
        )
        
        self.log_feature_step(
            f"Skalowanie cech ({method})",
            f"Przeskalowano {len(numeric_features)} cech numerycznych"
        )
        
        return scaler
    
    def feature_selection(self, target_col='has_diabetes', method='correlation', k=15):
        """
        Selekcja cech
        
        Args:
            target_col (str): Nazwa zmiennej docelowej
            method (str): Metoda selekcji ('correlation', 'mutual_info', 'rfe')
            k (int): Liczba cech do wyboru
        """
        print(f"\nSELEKCJA CECH (metoda: {method}, k={k})")
        print("="*60)
        
        # Przygotuj dane
        X = self.df_engineered.drop(columns=[target_col, 'patient_id'], errors='ignore')
        y = self.df_engineered[target_col]
        
        # Usuń cechy z NaN
        X = X.select_dtypes(include=[np.number])
        
        print(f"Dostępne cechy: {X.shape[1]}")
        
        if method == 'correlation':
            # Selekcja na podstawie korelacji
            correlations = X.corrwith(y).abs().sort_values(ascending=False)
            selected_features = correlations.head(k).index.tolist()
            
            print(f"Najlepsze cechy według korelacji:")
            for i, (feature, corr) in enumerate(correlations.head(k).items()):
                print(f"   {i+1:2d}. {feature}: {corr:.3f}")
        
        # Zachowaj tylko wybrane cechy + zmienną docelową
        features_to_keep = selected_features + [target_col]
        if 'patient_id' in self.df_engineered.columns:
            features_to_keep.append('patient_id')
            
        features_to_remove = [col for col in self.df_engineered.columns if col not in features_to_keep]
        
        self.df_engineered = self.df_engineered[features_to_keep]
        
        self.log_feature_step(
            f"Selekcja cech ({method})",
            f"Wybrano {len(selected_features)} najlepszych cech z {X.shape[1]} dostępnych",
            selected_features,
            features_to_remove
        )
        
        return selected_features
    
    def analyze_feature_importance(self, target_col='has_diabetes'):
        """Analiza ważności cech"""
        print("\nANALIZA WAŻNOŚCI CECH")
        print("="*60)
        
        # Przygotuj dane
        X = self.df_engineered.drop(columns=[target_col, 'patient_id'], errors='ignore')
        y = self.df_engineered[target_col]
        
        # Usuń cechy z NaN
        X = X.select_dtypes(include=[np.number])
        
        # Wytrenuj Random Forest
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X, y)
        
        # Ważność cech
        feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': rf.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("Ważność cech (Random Forest):")
        for i, (_, row) in enumerate(feature_importance.head(10).iterrows()):
            print(f"   {i+1:2d}. {row['feature']}: {row['importance']:.3f}")
        
        # Wizualizacja ważności cech
        plt.figure(figsize=(10, 8))
        top_features = feature_importance.head(10)
        plt.barh(range(len(top_features)), top_features['importance'])
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('Ważność cechy')
        plt.title('Top 10 najważniejszych cech (Random Forest)', fontweight='bold')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
        plt.close()  # Zamknij wykres
        
        return feature_importance
    
    def create_feature_engineering_report(self):
        """Tworzy raport feature engineering"""
        print("\nRAPORT FEATURE ENGINEERING")
        print("="*60)
        
        print(f"Wymiary po feature engineering: {self.df_engineered.shape}")
        print(f"Liczba cech: {self.df_engineered.shape[1] - 2}")  # -2 dla target i patient_id
        
        print("\nPodsumowanie kroków:")
        for log_entry in self.feature_engineering_log:
            print(f"   {log_entry['step']}: {log_entry['description']}")
        
        # Sprawdź rozkład zmiennej docelowej
        target_dist = self.df_engineered['has_diabetes'].value_counts(normalize=True) * 100
        print(f"\nRozkład zmiennej docelowej:")
        for label, percent in target_dist.items():
            status = "Zdrowy" if label == 0 else "Chory na cukrzycę"
            print(f"   {status}: {percent:.1f}%")
        
        # Zapisz raport
        with open('feature_engineering_report.txt', 'w', encoding='utf-8') as f:
            f.write("RAPORT FEATURE ENGINEERING\n")
            f.write("="*40 + "\n\n")
            
            f.write(f"Wymiary po feature engineering: {self.df_engineered.shape}\n")
            f.write(f"Liczba cech: {self.df_engineered.shape[1] - 2}\n\n")
            
            f.write("Kroki feature engineering:\n")
            for log_entry in self.feature_engineering_log:
                f.write(f"- {log_entry['step']}: {log_entry['description']}\n")
                if log_entry['features_added']:
                    f.write(f"  Dodano: {log_entry['features_added']}\n")
                if log_entry['features_removed']:
                    f.write(f"  Usunięto: {log_entry['features_removed']}\n")
        
        print("Raport zapisany jako: feature_engineering_report.txt")
    
    def save_engineered_data(self, filename='diabetes_engineered.csv'):
        """Zapisuje dane po feature engineering"""
        self.df_engineered.to_csv(filename, index=False)
        print(f"\nDane po feature engineering zapisane jako: {filename}")
    
    def engineer_features(self):
        """Wykonuje kompletny proces feature engineering"""
        print("ROZPOCZYNAM PROCES FEATURE ENGINEERING")
        print("="*60)
        
        # 1. Tworzenie podstawowych cech
        self.create_basic_features()
        
        # 2. Kodowanie cech kategorycznych
        self.encode_categorical_features()
        
        # 3. Skalowanie cech
        scaler = self.scale_features(method='standard')
        
        # 4. Selekcja cech
        selected_features = self.feature_selection(method='correlation', k=15)
        
        # 5. Analiza ważności cech
        feature_importance = self.analyze_feature_importance()
        
        # 6. Raport
        self.create_feature_engineering_report()
        
        # 7. Zapisanie danych
        self.save_engineered_data()
        
        return {
            'scaler': scaler,
            'selected_features': selected_features,
            'feature_importance': feature_importance,
            'final_data': self.df_engineered
        }

def main():
    """Główna funkcja do uruchomienia feature engineering"""
    print("KROK 3: FEATURE ENGINEERING")
    print("="*60)
    
    # Utwórz inżyniera cech
    engineer = FeatureEngineer()
    
    # Wykonaj feature engineering
    results = engineer.engineer_features()
    
    print("\nFeature engineering zakończony!")
    print("Wygenerowane pliki:")
    print("   - diabetes_engineered.csv (dane po feature engineering)")
    print("   - feature_importance.png (wykres ważności cech)")
    print("   - feature_engineering_report.txt (raport)")
    
    return engineer, results

if __name__ == "__main__":
    engineer, results = main()
