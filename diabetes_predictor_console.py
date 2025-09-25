"""
Konsolowa aplikacja do przewidywania ryzyka cukrzycy
Prosta wersja bez GUI dla użytkowników preferujących interfejs tekstowy
"""

import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

class ConsoleDiabetesPredictor:
    """Konsolowa aplikacja do przewidywania cukrzycy"""
    
    def __init__(self):
        """Inicjalizacja aplikacji"""
        self.model = None
        self.scaler = None
        self.load_model()
        
    def load_model(self):
        """Wczytuje model i scaler"""
        try:
            self.model = joblib.load('best_model.pkl')
            self.scaler = joblib.load('scaler.pkl')
            print("✓ Model i scaler wczytane pomyślnie")
        except Exception as e:
            print(f"✗ Błąd wczytywania modelu: {str(e)}")
            return False
        return True
    
    def get_input(self, prompt, input_type=float, required=True):
        """Pobiera dane od użytkownika z walidacją"""
        while True:
            try:
                value = input(f"{prompt}: ").strip()
                
                if not value and not required:
                    return None
                
                if not value and required:
                    print("To pole jest wymagane!")
                    continue
                
                if input_type == float:
                    return float(value)
                elif input_type == int:
                    return int(value)
                else:
                    return value
                    
            except ValueError:
                print("Nieprawidłowa wartość! Spróbuj ponownie.")
            except KeyboardInterrupt:
                print("\nAnulowano przez użytkownika.")
                return None
    
    def collect_patient_data(self):
        """Zbiera dane pacjenta"""
        print("\n" + "="*60)
        print("SYSTEM PRZEWIDYWANIA RYZYKA CUKRZYCY")
        print("="*60)
        print("Wprowadź dane pacjenta (naciśnij Enter aby pominąć opcjonalne pola):")
        print()
        
        data = {}
        
        # Wymagane pola
        data['age'] = self.get_input("Wiek (lata)")
        data['glucose'] = self.get_input("Poziom glukozy (mg/dL)")
        data['blood_pressure_systolic'] = self.get_input("Ciśnienie skurczowe (mmHg)")
        data['blood_pressure_diastolic'] = self.get_input("Ciśnienie rozkurczowe (mmHg)")
        data['bmi'] = self.get_input("BMI (kg/m²)")
        
        # Opcjonalne pola
        print("\nPola opcjonalne:")
        data['gender'] = self.get_input("Płeć (M/F)", str, False) or "M"
        data['pregnancies'] = self.get_input("Ciąże (liczba)", int, False) or 0
        data['skin_thickness'] = self.get_input("Grubość fałdu skórnego (mm)", float, False) or 0
        data['insulin'] = self.get_input("Poziom insuliny (μU/mL)", float, False) or 0
        data['diabetes_pedigree_function'] = self.get_input("Funkcja pedigree cukrzycy", float, False) or 0
        data['family_history_diabetes'] = self.get_input("Historia cukrzycy w rodzinie (0/1)", int, False) or 0
        data['physical_activity_hours'] = self.get_input("Aktywność fizyczna (godz./tydz.)", float, False) or 0
        data['stress_level'] = self.get_input("Poziom stresu (1-10)", int, False) or 5
        data['smoking'] = self.get_input("Palenie papierosów (0/1)", int, False) or 0
        data['alcohol_consumption'] = self.get_input("Spożycie alkoholu (porcje/tydz.)", float, False) or 0
        data['height_cm'] = self.get_input("Wzrost (cm)", float, False) or 170
        data['weight_kg'] = self.get_input("Waga (kg)", float, False) or 70
        
        return data
    
    def prepare_data(self, data):
        """Przygotowuje dane do predykcji"""
        
        # Utwórz DataFrame
        df = pd.DataFrame([data])
        
        # Feature Engineering
        df['bp_ratio'] = df['blood_pressure_systolic'] / df['blood_pressure_diastolic']
        df['bmi_age_interaction'] = df['bmi'] * df['age']
        
        # Poziom ryzyka
        risk_score = 0
        risk_score += np.where(df['bmi'] > 30, 2, 0)
        risk_score += np.where(df['bmi'] > 25, 1, 0)
        risk_score += np.where(df['glucose'] > 125, 2, 0)
        risk_score += np.where(df['glucose'] > 100, 1, 0)
        risk_score += np.where(df['blood_pressure_systolic'] > 140, 1, 0)
        
        df['risk_score'] = risk_score
        df['family_bmi_interaction'] = df['family_history_diabetes'] * df['bmi']
        
        # Kodowanie kategoryczne
        if 'gender' in df.columns:
            df['gender_M'] = (df['gender'] == 'M').astype(int)
            df['gender_F'] = (df['gender'] == 'F').astype(int)
            df = df.drop('gender', axis=1)
        
        # Wybierz tylko cechy używane w modelu
        feature_columns = [
            'age', 'pregnancies', 'glucose', 'blood_pressure_systolic',
            'blood_pressure_diastolic', 'skin_thickness', 'insulin', 'bmi',
            'diabetes_pedigree_function', 'family_history_diabetes',
            'physical_activity_hours', 'stress_level', 'smoking',
            'alcohol_consumption', 'height_cm', 'weight_kg', 'bp_ratio',
            'bmi_age_interaction', 'risk_score', 'family_bmi_interaction',
            'gender_M', 'gender_F'
        ]
        
        # Upewnij się, że wszystkie cechy są dostępne
        for col in feature_columns:
            if col not in df.columns:
                df[col] = 0
        
        # Wybierz tylko potrzebne cechy
        X = df[feature_columns]
        
        return X
    
    def predict_diabetes(self, data):
        """Wykonuje predykcję"""
        
        if self.model is None:
            print("✗ Model nie został wczytany")
            return None
        
        try:
            # Przygotuj dane
            X = self.prepare_data(data)
            
            # Skaluj dane
            if self.scaler is not None:
                X_scaled = self.scaler.transform(X)
            else:
                X_scaled = X.values
            
            # Predykcja
            prediction = self.model.predict(X_scaled)[0]
            probability = self.model.predict_proba(X_scaled)[0]
            
            return prediction, probability
            
        except Exception as e:
            print(f"✗ Błąd podczas predykcji: {str(e)}")
            return None
    
    def display_result(self, data, prediction, probability):
        """Wyświetla wynik"""
        
        print("\n" + "="*60)
        print("WYNIK ANALIZY RYZYKA CUKRZYCY")
        print("="*60)
        
        print(f"\nDANE PACJENTA:")
        print(f"• Wiek: {data['age']} lat")
        print(f"• Płeć: {data['gender']}")
        print(f"• BMI: {data['bmi']} kg/m²")
        print(f"• Poziom glukozy: {data['glucose']} mg/dL")
        print(f"• Ciśnienie: {data['blood_pressure_systolic']}/{data['blood_pressure_diastolic']} mmHg")
        print(f"• Historia cukrzycy w rodzinie: {'Tak' if data['family_history_diabetes'] else 'Nie'}")
        print(f"• Palenie: {'Tak' if data['smoking'] else 'Nie'}")
        
        print(f"\n=== WYNIK PREDYKCJI ===")
        print(f"PRZEWIDYWANE RYZYKO: {'WYSOKIE' if prediction == 1 else 'NISKIE'}")
        print(f"PRAWDOPODOBIEŃSTWO RYZYKA: {probability[1]*100:.1f}%")
        print(f"PRAWDOPODOBIEŃSTWO BRAKU RYZYKA: {probability[0]*100:.1f}%")
        
        print(f"\n=== INTERPRETACJA ===")
        if prediction == 1:
            print("⚠️  WYSOKIE RYZYKO CUKRZYCY")
            print("\nZalecenia:")
            print("• Skonsultuj się z lekarzem w trybie pilnym")
            print("• Rozważ badanie poziomu glukozy we krwi")
            print("• Zmień styl życia (dieta, ćwiczenia)")
            print("• Regularnie monitoruj stan zdrowia")
        else:
            print("✅ NISKIE RYZYKO CUKRZYCY")
            print("\nZalecenia:")
            print("• Kontynuuj zdrowy styl życia")
            print("• Regularnie badaj się (raz w roku)")
            print("• Utrzymuj prawidłową wagę")
            print("• Uprawiaj regularną aktywność fizyczną")
        
        print(f"\n=== INFORMACJE TECHNICZNE ===")
        print("• Model: Random Forest")
        print("• Dokładność modelu: ~83%")
        print(f"• Data analizy: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        print(f"\n=== UWAGA ===")
        print("Ten wynik ma charakter informacyjny i nie zastępuje konsultacji lekarskiej.")
        print("W przypadku wątpliwości skonsultuj się z lekarzem.")
    
    def run(self):
        """Uruchamia aplikację"""
        
        if not self.load_model():
            return
        
        while True:
            try:
                # Zbierz dane
                data = self.collect_patient_data()
                
                if data is None:
                    break
                
                # Wykonaj predykcję
                result = self.predict_diabetes(data)
                
                if result is None:
                    continue
                
                prediction, probability = result
                
                # Wyświetl wynik
                self.display_result(data, prediction, probability)
                
                # Zapytaj czy kontynuować
                print("\n" + "="*60)
                choice = input("Czy chcesz przeanalizować kolejnego pacjenta? (t/n): ").strip().lower()
                
                if choice not in ['t', 'tak', 'y', 'yes']:
                    break
                    
            except KeyboardInterrupt:
                print("\n\nAnulowano przez użytkownika.")
                break
            except Exception as e:
                print(f"\n✗ Wystąpił błąd: {str(e)}")
                choice = input("Czy chcesz spróbować ponownie? (t/n): ").strip().lower()
                if choice not in ['t', 'tak', 'y', 'yes']:
                    break
        
        print("\nDziękujemy za korzystanie z systemu!")

def main():
    """Główna funkcja"""
    app = ConsoleDiabetesPredictor()
    app.run()

if __name__ == "__main__":
    main()
