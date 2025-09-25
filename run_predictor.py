"""
Skrypt uruchamiający aplikację do przewidywania cukrzycy
Pozwala wybrać między wersją GUI (tkinter) a konsolową
"""

import sys
import os

def check_requirements():
    """Sprawdza czy wymagane pliki istnieją"""
    required_files = ['best_model.pkl', 'scaler.pkl']
    missing_files = []
    
    for file in required_files:
        if not os.path.exists(file):
            missing_files.append(file)
    
    if missing_files:
        print("BŁĄD: Brakuje wymaganych plików:")
        for file in missing_files:
            print(f"  - {file}")
        print("\nUruchom najpierw proces trenowania modeli:")
        print("  python run_all_simple.py")
        return False
    
    return True

def main():
    """Główna funkcja"""
    print("SYSTEM PRZEWIDYWANIA RYZYKA CUKRZYCY")
    print("="*50)
    
    # Sprawdź wymagania
    if not check_requirements():
        input("\nNaciśnij Enter aby zakończyć...")
        return
    
    print("\nWybierz wersję aplikacji:")
    print("1. Wersja graficzna (tkinter) - polecana")
    print("2. Wersja konsolowa (tekstowa)")
    print("3. Wyjście")
    
    while True:
        try:
            choice = input("\nTwój wybór (1-3): ").strip()
            
            if choice == '1':
                print("\nUruchamianie wersji graficznej...")
                try:
                    import diabetes_predictor_app
                    diabetes_predictor_app.main()
                except ImportError as e:
                    print(f"Błąd importu: {e}")
                    print("Sprawdź czy tkinter jest zainstalowany")
                except Exception as e:
                    print(f"Błąd aplikacji: {e}")
                break
                
            elif choice == '2':
                print("\nUruchamianie wersji konsolowej...")
                try:
                    import diabetes_predictor_console
                    diabetes_predictor_console.main()
                except Exception as e:
                    print(f"Błąd aplikacji: {e}")
                break
                
            elif choice == '3':
                print("Dziękujemy za korzystanie z systemu!")
                break
                
            else:
                print("Nieprawidłowy wybór. Wybierz 1, 2 lub 3.")
                
        except KeyboardInterrupt:
            print("\n\nAnulowano przez użytkownika.")
            break
        except Exception as e:
            print(f"Wystąpił błąd: {e}")
            break

if __name__ == "__main__":
    main()
