"""
Generator przykładowych danych o pacjentach z cukrzycą
Ten skrypt tworzy realistyczne dane medyczne do demonstracji procesu ML
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

def generate_diabetes_dataset(n_samples=1000):
    """
    Generuje przykładowy zbiór danych o pacjentach z cukrzycą
    
    Args:
        n_samples (int): Liczba próbek do wygenerowania
    
    Returns:
        pd.DataFrame: DataFrame z danymi o pacjentach
    """
    
    np.random.seed(42)
    random.seed(42)
    
    data = []
    
    for i in range(n_samples):
        # Podstawowe informacje demograficzne
        age = np.random.normal(50, 15)
        age = max(18, min(80, age))  # Ograniczenie wieku
        
        gender = np.random.choice(['M', 'F'])
        
        # BMI z rozkładem normalnym
        bmi = np.random.normal(28, 6)
        bmi = max(15, min(50, bmi))
        
        # Cukier na czczo (glukoza) - wyższe wartości dla chorych na cukrzycę
        has_diabetes = np.random.choice([0, 1], p=[0.7, 0.3])
        
        if has_diabetes:
            glucose = np.random.normal(140, 30)  # Wyższe dla chorych
        else:
            glucose = np.random.normal(95, 15)   # Niższe dla zdrowych
            
        glucose = max(70, min(300, glucose))
        
        # Ciśnienie krwi
        systolic_bp = np.random.normal(130, 20)
        diastolic_bp = systolic_bp - np.random.normal(40, 10)
        
        # Skóra (grubość fałdu skórnego)
        skin_thickness = np.random.normal(25, 10)
        skin_thickness = max(5, min(50, skin_thickness))
        
        # Insulina
        insulin = np.random.exponential(50)
        insulin = max(0, min(300, insulin))
        
        # Funkcja beta (wrażliwość na insulinę)
        diabetes_pedigree = np.random.exponential(0.5)
        diabetes_pedigree = min(2.5, diabetes_pedigree)
        
        # Ciąża (tylko dla kobiet)
        pregnancies = 0
        if gender == 'F' and age >= 18:
            max_pregnancies = max(0, int((age - 18) / 3))
            pregnancies = np.random.poisson(max_pregnancies * 0.3)
            pregnancies = min(10, pregnancies)
        
        # Dodanie szumu do danych
        noise_factor = 0.05
        
        # Wiek z szumem
        age_noisy = age + np.random.normal(0, age * noise_factor)
        
        # BMI z szumem
        bmi_noisy = bmi + np.random.normal(0, bmi * noise_factor)
        
        # Cukier z szumem
        glucose_noisy = glucose + np.random.normal(0, glucose * noise_factor)
        
        # Ciśnienie z szumem
        systolic_bp_noisy = systolic_bp + np.random.normal(0, systolic_bp * noise_factor)
        diastolic_bp_noisy = diastolic_bp + np.random.normal(0, diastolic_bp * noise_factor)
        
        # Skóra z szumem
        skin_thickness_noisy = skin_thickness + np.random.normal(0, skin_thickness * noise_factor)
        
        # Insulina z szumem
        insulin_noisy = insulin + np.random.normal(0, insulin * noise_factor)
        
        # Diabetes pedigree z szumem
        diabetes_pedigree_noisy = diabetes_pedigree + np.random.normal(0, diabetes_pedigree * noise_factor)
        
        # Data badania
        exam_date = datetime.now() - timedelta(days=np.random.randint(0, 365))
        
        # Historia rodzinna cukrzycy
        family_history = np.random.choice([0, 1], p=[0.6, 0.4])
        
        # Aktywność fizyczna (godziny tygodniowo)
        physical_activity = np.random.exponential(3)
        physical_activity = min(20, physical_activity)
        
        # Stres (skala 1-10)
        stress_level = np.random.randint(1, 11)
        
        # Palenie
        smoking = np.random.choice([0, 1], p=[0.8, 0.2])
        
        # Alkohol (porcje tygodniowo)
        alcohol_consumption = np.random.exponential(2)
        alcohol_consumption = min(20, alcohol_consumption)
        
        # Wzrost i waga (do obliczenia BMI)
        height = np.random.normal(170, 10) if gender == 'M' else np.random.normal(160, 8)
        weight = bmi_noisy * (height/100)**2
        
        # Dodanie niektórych brakujących wartości (MCAR - Missing Completely At Random)
        missing_prob = 0.05
        
        skin_thickness_noisy = None if np.random.random() < missing_prob else skin_thickness_noisy
        insulin_noisy = None if np.random.random() < missing_prob else insulin_noisy
        blood_pressure_measurement = None if np.random.random() < missing_prob else 1
        
        # Outliery (5% przypadków)
        outlier = np.random.random() < 0.05
        if outlier:
            # Losowo wybierz które dane będą outlierami
            if np.random.random() < 0.5:
                glucose_noisy *= np.random.uniform(1.5, 3.0)  # Bardzo wysoki cukier
            else:
                bmi_noisy *= np.random.uniform(1.5, 2.5)  # Bardzo wysokie BMI
        
        patient_data = {
            'patient_id': f'P{i+1:04d}',
            'age': round(age_noisy, 1),
            'gender': gender,
            'pregnancies': pregnancies,
            'glucose': round(glucose_noisy, 1),
            'blood_pressure_systolic': round(systolic_bp_noisy, 1),
            'blood_pressure_diastolic': round(diastolic_bp_noisy, 1),
            'skin_thickness': round(skin_thickness_noisy, 1) if skin_thickness_noisy is not None else None,
            'insulin': round(insulin_noisy, 1) if insulin_noisy is not None else None,
            'bmi': round(bmi_noisy, 2),
            'diabetes_pedigree_function': round(diabetes_pedigree_noisy, 3),
            'family_history_diabetes': family_history,
            'physical_activity_hours': round(physical_activity, 1),
            'stress_level': stress_level,
            'smoking': smoking,
            'alcohol_consumption': round(alcohol_consumption, 1),
            'height_cm': round(height, 1),
            'weight_kg': round(weight, 1),
            'exam_date': exam_date.strftime('%Y-%m-%d'),
            'has_diabetes': has_diabetes,
            'blood_pressure_measurement': blood_pressure_measurement
        }
        
        data.append(patient_data)
    
    return pd.DataFrame(data)

def save_dataset():
    """Generuje i zapisuje zbiór danych"""
    print("Generowanie zbioru danych o pacjentach z cukrzycą...")
    
    # Generuj dane
    df = generate_diabetes_dataset(1000)
    
    # Zapisz do CSV
    df.to_csv('diabetes_dataset.csv', index=False)
    
    print(f"Zbiór danych zapisany jako 'diabetes_dataset.csv'")
    print(f"Liczba pacjentów: {len(df)}")
    print(f"Liczba chorych na cukrzycę: {df['has_diabetes'].sum()}")
    print(f"Procent chorych: {df['has_diabetes'].mean()*100:.1f}%")
    
    # Podstawowe statystyki
    print("\nPodstawowe statystyki:")
    print(df.describe())
    
    return df

if __name__ == "__main__":
    df = save_dataset()
