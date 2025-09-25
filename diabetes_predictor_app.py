"""
Aplikacja GUI do przewidywania ryzyka cukrzycy
Używa wytrenowanych modeli ML do oceny ryzyka cukrzycy u pacjentów
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

class DiabetesPredictorApp:
    """Główna klasa aplikacji do przewidywania cukrzycy"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("Przewidywanie Ryzyka Cukrzycy")
        self.root.geometry("800x900")
        self.root.configure(bg='#f0f0f0')
        
        # Wczytaj model i scaler
        self.model = None
        self.scaler = None
        self.load_model()
        
        # Zmienne do przechowywania danych
        self.variables = {}
        
        # Utwórz interfejs
        self.create_widgets()
        
    def load_model(self):
        """Wczytuje wytrenowany model i scaler"""
        try:
            self.model = joblib.load('best_model.pkl')
            self.scaler = joblib.load('scaler.pkl')
            print("Model i scaler wczytane pomyślnie")
        except Exception as e:
            messagebox.showerror("Błąd", f"Nie można wczytać modelu: {str(e)}")
    
    def create_widgets(self):
        """Tworzy interfejs użytkownika"""
        
        # Tytuł
        title_label = tk.Label(self.root, text="System Przewidywania Ryzyka Cukrzycy", 
                              font=("Arial", 16, "bold"), bg='#f0f0f0')
        title_label.pack(pady=10)
        
        # Ramka główna
        main_frame = tk.Frame(self.root, bg='#f0f0f0')
        main_frame.pack(padx=20, pady=10, fill='both', expand=True)
        
        # Utwórz notebook z zakładkami
        notebook = ttk.Notebook(main_frame)
        notebook.pack(fill='both', expand=True)
        
        # Zakładka: Dane Pacjenta
        self.patient_frame = tk.Frame(notebook, bg='#f0f0f0')
        notebook.add(self.patient_frame, text="Dane Pacjenta")
        
        # Zakładka: Wynik
        self.result_frame = tk.Frame(notebook, bg='#f0f0f0')
        notebook.add(self.result_frame, text="Wynik")
        
        # Zakładka: Informacje
        self.info_frame = tk.Frame(notebook, bg='#f0f0f0')
        notebook.add(self.info_frame, text="Informacje")
        
        self.create_patient_form()
        self.create_result_display()
        self.create_info_display()
    
    def create_patient_form(self):
        """Tworzy formularz danych pacjenta"""
        
        # Ramka z przewijaniem
        canvas = tk.Canvas(self.patient_frame, bg='#f0f0f0')
        scrollbar = ttk.Scrollbar(self.patient_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = tk.Frame(canvas, bg='#f0f0f0')
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        # Pola formularza
        fields = [
            ("Wiek (lata)", "age", "entry"),
            ("Płeć", "gender", "combo"),
            ("Ciąże (liczba)", "pregnancies", "entry"),
            ("Poziom glukozy (mg/dL)", "glucose", "entry"),
            ("Ciśnienie skurczowe (mmHg)", "blood_pressure_systolic", "entry"),
            ("Ciśnienie rozkurczowe (mmHg)", "blood_pressure_diastolic", "entry"),
            ("Grubość fałdu skórnego (mm)", "skin_thickness", "entry"),
            ("Poziom insuliny (μU/mL)", "insulin", "entry"),
            ("BMI (kg/m²)", "bmi", "entry"),
            ("Funkcja pedigree cukrzycy", "diabetes_pedigree_function", "entry"),
            ("Historia cukrzycy w rodzinie", "family_history_diabetes", "combo"),
            ("Aktywność fizyczna (godz./tydz.)", "physical_activity_hours", "entry"),
            ("Poziom stresu (1-10)", "stress_level", "entry"),
            ("Palenie papierosów", "smoking", "combo"),
            ("Spożycie alkoholu (porcje/tydz.)", "alcohol_consumption", "entry"),
            ("Wzrost (cm)", "height_cm", "entry"),
            ("Waga (kg)", "weight_kg", "entry")
        ]
        
        # Utwórz pola formularza
        row = 0
        for label_text, var_name, field_type in fields:
            
            # Etykieta
            label = tk.Label(scrollable_frame, text=label_text, 
                           font=("Arial", 10), bg='#f0f0f0')
            label.grid(row=row, column=0, sticky='w', padx=10, pady=5)
            
            # Pole wejściowe
            if field_type == "entry":
                self.variables[var_name] = tk.StringVar()
                entry = tk.Entry(scrollable_frame, textvariable=self.variables[var_name], 
                               width=20, font=("Arial", 10))
                entry.grid(row=row, column=1, padx=10, pady=5, sticky='w')
                
            elif field_type == "combo":
                self.variables[var_name] = tk.StringVar()
                if var_name == "gender":
                    combo = ttk.Combobox(scrollable_frame, textvariable=self.variables[var_name],
                                       values=["M", "F"], width=17, state="readonly")
                elif var_name == "family_history_diabetes":
                    combo = ttk.Combobox(scrollable_frame, textvariable=self.variables[var_name],
                                       values=["0", "1"], width=17, state="readonly")
                elif var_name == "smoking":
                    combo = ttk.Combobox(scrollable_frame, textvariable=self.variables[var_name],
                                       values=["0", "1"], width=17, state="readonly")
                combo.grid(row=row, column=1, padx=10, pady=5, sticky='w')
            
            row += 1
        
        # Przyciski
        button_frame = tk.Frame(scrollable_frame, bg='#f0f0f0')
        button_frame.grid(row=row, column=0, columnspan=2, pady=20)
        
        predict_button = tk.Button(button_frame, text="Przewidź Ryzyko", 
                                 command=self.predict_diabetes,
                                 bg='#4CAF50', fg='white', font=("Arial", 12, "bold"),
                                 width=15, height=2)
        predict_button.pack(side='left', padx=10)
        
        clear_button = tk.Button(button_frame, text="Wyczyść Formularz", 
                               command=self.clear_form,
                               bg='#f44336', fg='white', font=("Arial", 12, "bold"),
                               width=15, height=2)
        clear_button.pack(side='left', padx=10)
        
        # Konfiguruj przewijanie
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
    
    def create_result_display(self):
        """Tworzy wyświetlacz wyników"""
        
        # Tytuł
        result_title = tk.Label(self.result_frame, text="Wynik Analizy", 
                               font=("Arial", 14, "bold"), bg='#f0f0f0')
        result_title.pack(pady=10)
        
        # Ramka wyników
        self.result_text = tk.Text(self.result_frame, height=20, width=80, 
                                  font=("Arial", 10), wrap='word')
        self.result_text.pack(padx=20, pady=10, fill='both', expand=True)
        
        # Scrollbar dla tekstu
        result_scrollbar = ttk.Scrollbar(self.result_frame, orient="vertical", 
                                       command=self.result_text.yview)
        self.result_text.configure(yscrollcommand=result_scrollbar.set)
        
        # Przycisk eksportu
        export_button = tk.Button(self.result_frame, text="Eksportuj Wynik", 
                                 command=self.export_result,
                                 bg='#2196F3', fg='white', font=("Arial", 10, "bold"))
        export_button.pack(pady=10)
    
    def create_info_display(self):
        """Tworzy wyświetlacz informacji"""
        
        info_text = """
SYSTEM PRZEWIDYWANIA RYZYKA CUKRZYCY

INFORMACJE O APLIKACJI:
• Aplikacja wykorzystuje modele uczenia maszynowego do oceny ryzyka cukrzycy
• Bazuje na danych medycznych i analizie statystycznej
• Wyniki mają charakter informacyjny i nie zastępują konsultacji lekarskiej

JAK UŻYWAĆ:
1. Wypełnij formularz w zakładce "Dane Pacjenta"
2. Kliknij "Przewidź Ryzyko"
3. Sprawdź wynik w zakładce "Wynik"
4. Możesz wyeksportować wynik do pliku

ZALECENIA:
• Wypełnij wszystkie dostępne pola dla najlepszej dokładności
• Jeśli nie znasz wartości, pozostaw pole puste
• Wyniki są wyłącznie informacyjne

MODEL:
• Używa algorytmu Random Forest
• Dokładność: ~83%
• F1-score: ~69%

UWAGA:
Ta aplikacja służy wyłącznie celom edukacyjnym i informacyjnym.
W przypadku problemów zdrowotnych skonsultuj się z lekarzem.
        """
        
        info_display = tk.Text(self.info_frame, height=25, width=80, 
                              font=("Arial", 10), wrap='word', bg='#f8f8f8')
        info_display.pack(padx=20, pady=10, fill='both', expand=True)
        info_display.insert('1.0', info_text)
        info_display.config(state='disabled')
    
    def validate_input(self):
        """Waliduje dane wejściowe"""
        try:
            # Sprawdź wymagane pola
            required_fields = ['age', 'glucose', 'blood_pressure_systolic', 
                             'blood_pressure_diastolic', 'bmi']
            
            for field in required_fields:
                if not self.variables[field].get().strip():
                    messagebox.showerror("Błąd", f"Pole '{field}' jest wymagane")
                    return False
            
            # Sprawdź zakresy wartości
            age = float(self.variables['age'].get())
            if age < 0 or age > 120:
                messagebox.showerror("Błąd", "Wiek musi być między 0 a 120 lat")
                return False
            
            glucose = float(self.variables['glucose'].get())
            if glucose < 50 or glucose > 500:
                messagebox.showerror("Błąd", "Poziom glukozy musi być między 50 a 500 mg/dL")
                return False
            
            bmi = float(self.variables['bmi'].get())
            if bmi < 10 or bmi > 80:
                messagebox.showerror("Błąd", "BMI musi być między 10 a 80 kg/m²")
                return False
            
            return True
            
        except ValueError:
            messagebox.showerror("Błąd", "Nieprawidłowe wartości numeryczne")
            return False
    
    def prepare_data(self):
        """Przygotowuje dane do predykcji"""
        
        # Utwórz słownik z danymi
        data = {}
        
        # Mapowanie pól
        field_mapping = {
            'age': 'age',
            'gender': 'gender',
            'pregnancies': 'pregnancies',
            'glucose': 'glucose',
            'blood_pressure_systolic': 'blood_pressure_systolic',
            'blood_pressure_diastolic': 'blood_pressure_diastolic',
            'skin_thickness': 'skin_thickness',
            'insulin': 'insulin',
            'bmi': 'bmi',
            'diabetes_pedigree_function': 'diabetes_pedigree_function',
            'family_history_diabetes': 'family_history_diabetes',
            'physical_activity_hours': 'physical_activity_hours',
            'stress_level': 'stress_level',
            'smoking': 'smoking',
            'alcohol_consumption': 'alcohol_consumption',
            'height_cm': 'height_cm',
            'weight_kg': 'weight_kg'
        }
        
        for var_name, field_name in field_mapping.items():
            value = self.variables[var_name].get().strip()
            
            if value:
                try:
                    # Konwersja na odpowiedni typ
                    if var_name in ['gender']:
                        data[field_name] = value
                    elif var_name in ['family_history_diabetes', 'smoking']:
                        data[field_name] = int(value)
                    else:
                        data[field_name] = float(value)
                except ValueError:
                    data[field_name] = 0
            else:
                # Wartości domyślne
                if var_name == 'gender':
                    data[field_name] = 'M'
                elif var_name in ['family_history_diabetes', 'smoking']:
                    data[field_name] = 0
                else:
                    data[field_name] = 0
        
        return data
    
    def predict_diabetes(self):
        """Wykonuje predykcję ryzyka cukrzycy"""
        
        if not self.validate_input():
            return
        
        if self.model is None:
            messagebox.showerror("Błąd", "Model nie został wczytany")
            return
        
        try:
            # Przygotuj dane
            data = self.prepare_data()
            
            # Utwórz DataFrame
            df = pd.DataFrame([data])
            
            # Feature Engineering (podobnie jak w trenowaniu)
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
            
            # Skaluj dane (jeśli scaler jest dostępny)
            if self.scaler is not None:
                X_scaled = self.scaler.transform(X)
            else:
                X_scaled = X.values
            
            # Predykcja
            prediction = self.model.predict(X_scaled)[0]
            probability = self.model.predict_proba(X_scaled)[0]
            
            # Wyświetl wynik
            self.display_result(prediction, probability, data)
            
        except Exception as e:
            messagebox.showerror("Błąd", f"Błąd podczas predykcji: {str(e)}")
    
    def display_result(self, prediction, probability, data):
        """Wyświetla wynik predykcji"""
        
        result_text = f"""
=== WYNIK ANALIZY RYZYKA CUKRZYCY ===

DANE PACJENTA:
• Wiek: {data.get('age', 'N/A')} lat
• Płeć: {data.get('gender', 'N/A')}
• BMI: {data.get('bmi', 'N/A')} kg/m²
• Poziom glukozy: {data.get('glucose', 'N/A')} mg/dL
• Ciśnienie: {data.get('blood_pressure_systolic', 'N/A')}/{data.get('blood_pressure_diastolic', 'N/A')} mmHg
• Historia cukrzycy w rodzinie: {'Tak' if data.get('family_history_diabetes', 0) else 'Nie'}
• Palenie: {'Tak' if data.get('smoking', 0) else 'Nie'}

=== WYNIK PREDYKCJI ===

PRZEWIDYWANE RYZYKO: {'WYSOKIE' if prediction == 1 else 'NISKIE'}

PRAWDOPODOBIEŃSTWA:
• Ryzyko cukrzycy: {probability[1]*100:.1f}%
• Brak ryzyka: {probability[0]*100:.1f}%

=== INTERPRETACJA ===
"""
        
        if prediction == 1:
            result_text += """
⚠️  WYSOKIE RYZYKO CUKRZYCY

Zalecenia:
• Skonsultuj się z lekarzem w trybie pilnym
• Rozważ badanie poziomu glukozy we krwi
• Zmień styl życia (dieta, ćwiczenia)
• Regularnie monitoruj stan zdrowia
• Rozważ konsultację z diabetologiem
"""
        else:
            result_text += """
✅ NISKIE RYZYKO CUKRZYCY

Zalecenia:
• Kontynuuj zdrowy styl życia
• Regularnie badaj się (raz w roku)
• Utrzymuj prawidłową wagę
• Uprawiaj regularną aktywność fizyczną
• Zdrowa dieta bogata w warzywa i owoce
"""
        
        result_text += f"""

=== INFORMACJE TECHNICZNE ===
• Model: Random Forest
• Dokładność modelu: ~83%
• Data analizy: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

=== UWAGA ===
Ten wynik ma charakter informacyjny i nie zastępuje konsultacji lekarskiej.
W przypadku wątpliwości skonsultuj się z lekarzem.
"""
        
        # Wyczyść i wyświetl wynik
        self.result_text.delete('1.0', tk.END)
        self.result_text.insert('1.0', result_text)
        
        # Przejdź do zakładki z wynikiem
        notebook = self.root.winfo_children()[1]  # Dostęp do notebook
        notebook.select(1)  # Wybierz zakładkę "Wynik"
    
    def clear_form(self):
        """Czyści formularz"""
        for var in self.variables.values():
            var.set("")
        
        messagebox.showinfo("Informacja", "Formularz został wyczyszczony")
    
    def export_result(self):
        """Eksportuje wynik do pliku"""
        result_content = self.result_text.get('1.0', tk.END)
        
        if not result_content.strip():
            messagebox.showwarning("Ostrzeżenie", "Brak wyników do eksportu")
            return
        
        file_path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Pliki tekstowe", "*.txt"), ("Wszystkie pliki", "*.*")],
            title="Zapisz wynik"
        )
        
        if file_path:
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(result_content)
                messagebox.showinfo("Sukces", f"Wynik zapisany do: {file_path}")
            except Exception as e:
                messagebox.showerror("Błąd", f"Nie można zapisać pliku: {str(e)}")

def main():
    """Główna funkcja aplikacji"""
    root = tk.Tk()
    app = DiabetesPredictorApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()
