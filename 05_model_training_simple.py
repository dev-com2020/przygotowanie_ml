"""
KROK 5: Trenowanie modeli uczenia maszynowego - uproszczona wersja
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score, 
                           roc_curve, accuracy_score, precision_score, recall_score, f1_score)
import joblib
import warnings
warnings.filterwarnings('ignore')

# Konfiguracja wyświetlania
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10
sns.set_style("whitegrid")

class SimpleMLTrainer:
    """Uproszczona klasa do trenowania modeli"""
    
    def __init__(self):
        """Inicjalizacja trenera"""
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_score = 0
        
        print("Inicjalizacja trenera modeli ML")
        print("="*60)
    
    def load_data(self):
        """Wczytuje dane"""
        print("\nWczytywanie danych...")
        
        self.X_train = pd.read_csv('X_train_scaled.csv')
        self.X_val = pd.read_csv('X_val_scaled.csv')
        self.X_test = pd.read_csv('X_test_scaled.csv')
        self.y_train = pd.read_csv('y_train.csv').values.ravel()
        self.y_val = pd.read_csv('y_val.csv').values.ravel()
        self.y_test = pd.read_csv('y_test.csv').values.ravel()
        
        print(f"Zbiór treningowy: {self.X_train.shape}")
        print(f"Zbiór walidacyjny: {self.X_val.shape}")
        print(f"Zbiór testowy: {self.X_test.shape}")
    
    def define_models(self):
        """Definiuje modele"""
        print("\nDefiniowanie modeli...")
        
        self.models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingClassifier(random_state=42),
            'SVM': SVC(random_state=42, probability=True),
            'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
            'Naive Bayes': GaussianNB(),
            'Decision Tree': DecisionTreeClassifier(random_state=42)
        }
        
        print(f"Zdefiniowano {len(self.models)} modeli")
    
    def train_models(self):
        """Trenuje modele"""
        print("\nTrenowanie modeli...")
        
        for name, model in self.models.items():
            print(f"  Trenowanie: {name}")
            
            # Trenuj model
            model.fit(self.X_train, self.y_train)
            
            # Predykcje
            y_val_pred = model.predict(self.X_val)
            y_test_pred = model.predict(self.X_test)
            
            # Prawdopodobieństwa
            try:
                y_val_proba = model.predict_proba(self.X_val)[:, 1]
                y_test_proba = model.predict_proba(self.X_test)[:, 1]
            except:
                y_val_proba = None
                y_test_proba = None
            
            # Metryki
            val_accuracy = accuracy_score(self.y_val, y_val_pred)
            test_accuracy = accuracy_score(self.y_test, y_test_pred)
            val_f1 = f1_score(self.y_val, y_val_pred)
            test_f1 = f1_score(self.y_test, y_test_pred)
            
            val_auc = roc_auc_score(self.y_val, y_val_proba) if y_val_proba is not None else 0
            test_auc = roc_auc_score(self.y_test, y_test_proba) if y_test_proba is not None else 0
            
            # Zapisz wyniki
            self.results[name] = {
                'model': model,
                'val_accuracy': val_accuracy,
                'test_accuracy': test_accuracy,
                'val_f1': val_f1,
                'test_f1': test_f1,
                'val_auc': val_auc,
                'test_auc': test_auc,
                'y_val_pred': y_val_pred,
                'y_test_pred': y_test_pred,
                'y_val_proba': y_val_proba,
                'y_test_proba': y_test_proba
            }
            
            print(f"    Dokładność walidacyjna: {val_accuracy:.3f}")
            print(f"    F1-score walidacyjny: {val_f1:.3f}")
    
    def find_best_model(self):
        """Znajduje najlepszy model"""
        print("\nSzukanie najlepszego modelu...")
        
        best_model_name = None
        best_f1_score = 0
        
        for name, results in self.results.items():
            if results['val_f1'] > best_f1_score:
                best_f1_score = results['val_f1']
                best_model_name = name
        
        self.best_model = best_model_name
        self.best_score = best_f1_score
        
        print(f"Najlepszy model: {best_model_name} (F1-score: {best_f1_score:.3f})")
    
    def evaluate_best_model(self):
        """Ocenia najlepszy model"""
        if not self.best_model:
            return
            
        print(f"\nSzczegółowa ocena najlepszego modelu ({self.best_model}):")
        
        best_results = self.results[self.best_model]
        
        print(f"  Dokładność testowa: {best_results['test_accuracy']:.3f}")
        print(f"  F1-score testowy: {best_results['test_f1']:.3f}")
        print(f"  AUC testowe: {best_results['test_auc']:.3f}")
        
        # Raport klasyfikacji
        print("\nRaport klasyfikacji:")
        print(classification_report(self.y_test, best_results['y_test_pred']))
    
    def create_visualizations(self):
        """Tworzy wizualizacje"""
        print("\nTworzenie wizualizacji...")
        
        # Porównanie modeli
        model_names = list(self.results.keys())
        val_accuracies = [self.results[name]['val_accuracy'] for name in model_names]
        test_accuracies = [self.results[name]['test_accuracy'] for name in model_names]
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        x = np.arange(len(model_names))
        width = 0.35
        
        # Dokładność
        axes[0].bar(x - width/2, val_accuracies, width, label='Walidacja', alpha=0.8)
        axes[0].bar(x + width/2, test_accuracies, width, label='Test', alpha=0.8)
        axes[0].set_xlabel('Modele')
        axes[0].set_ylabel('Dokładność')
        axes[0].set_title('Porównanie dokładności modeli')
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(model_names, rotation=45, ha='right')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Macierz pomyłek najlepszego modelu
        if self.best_model:
            best_results = self.results[self.best_model]
            cm = confusion_matrix(self.y_test, best_results['y_test_pred'])
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1])
            axes[1].set_xlabel('Predykcja')
            axes[1].set_ylabel('Rzeczywistość')
            axes[1].set_title(f'Macierz pomyłek - {self.best_model}')
        
        plt.tight_layout()
        plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Krzywa ROC dla najlepszego modelu
        if self.best_model and self.results[self.best_model]['y_test_proba'] is not None:
            plt.figure(figsize=(8, 6))
            
            fpr, tpr, _ = roc_curve(self.y_test, self.results[self.best_model]['y_test_proba'])
            auc_score = self.results[self.best_model]['test_auc']
            
            plt.plot(fpr, tpr, color='darkorange', lw=2, 
                    label=f'ROC curve (AUC = {auc_score:.3f})')
            plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', alpha=0.5)
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title(f'Krzywa ROC - {self.best_model}')
            plt.legend(loc="lower right")
            plt.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig('roc_curve.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        print("  Wizualizacje zapisane: model_comparison.png, roc_curve.png")
    
    def save_models(self):
        """Zapisuje modele"""
        print("\nZapisywanie modeli...")
        
        for name, results in self.results.items():
            model_filename = f'model_{name.lower().replace(" ", "_").replace("-", "_")}.pkl'
            joblib.dump(results['model'], model_filename)
            print(f"  {name}: {model_filename}")
        
        # Zapisz najlepszy model
        if self.best_model:
            joblib.dump(self.results[self.best_model]['model'], 'best_model.pkl')
            print(f"  Najlepszy model: best_model.pkl")
    
    def create_report(self):
        """Tworzy raport"""
        print("\nTworzenie raportu...")
        
        with open('model_training_report.txt', 'w', encoding='utf-8') as f:
            f.write("RAPORT TRENOWANIA MODELI ML\n")
            f.write("="*50 + "\n\n")
            
            f.write(f"Liczba wytrenowanych modeli: {len(self.models)}\n")
            f.write(f"Najlepszy model: {self.best_model}\n")
            f.write(f"Najlepszy F1-score: {self.best_score:.3f}\n\n")
            
            f.write("Wyniki wszystkich modeli:\n")
            f.write("-" * 80 + "\n")
            f.write(f"{'Model':<25} {'Val Acc':<8} {'Test Acc':<8} {'Val F1':<8} {'Test F1':<8} {'Test AUC':<8}\n")
            f.write("-" * 80 + "\n")
            
            for name, results in self.results.items():
                f.write(f"{name:<25} {results['val_accuracy']:<8.3f} {results['test_accuracy']:<8.3f} "
                       f"{results['val_f1']:<8.3f} {results['test_f1']:<8.3f} {results['test_auc']:<8.3f}\n")
        
        print("  Raport zapisany: model_training_report.txt")
    
    def train_all(self):
        """Wykonuje kompletny proces"""
        print("ROZPOCZYNAM PROCES TRENOWANIA MODELI ML")
        print("="*60)
        
        self.load_data()
        self.define_models()
        self.train_models()
        self.find_best_model()
        self.evaluate_best_model()
        self.create_visualizations()
        self.save_models()
        self.create_report()
        
        return self.results

def main():
    """Główna funkcja"""
    print("KROK 5: TRENOWANIE MODELI UCZENIA MASZYNOWEGO")
    print("="*60)
    
    trainer = SimpleMLTrainer()
    results = trainer.train_all()
    
    print("\nTrenowanie modeli zakończone!")
    print("Wygenerowane pliki:")
    print("   - model_*.pkl (wytrenowane modele)")
    print("   - best_model.pkl (najlepszy model)")
    print("   - model_comparison.png (porównanie modeli)")
    print("   - roc_curve.png (krzywa ROC)")
    print("   - model_training_report.txt (raport)")
    
    return trainer, results

if __name__ == "__main__":
    trainer, results = main()
