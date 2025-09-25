# Instrukcje Wrzucenia Projektu na GitHub

## 🔍 Diagnoza Problemów

### ✅ Co już działa:
- Git jest zainstalowany (wersja 2.49.0)
- Repozytorium jest zainicjalizowane
- Pliki są już śledzone przez git
- Jest już jeden commit: "Add initial implementation of diabetes prediction project"

### ❌ Co może być problemem:
- Brak skonfigurowanego remote repository
- Brak połączenia z GitHub

## 🚀 Rozwiązanie - Krok po Kroku

### Krok 1: Stwórz repozytorium na GitHub
1. Idź na https://github.com
2. Kliknij "New repository" (zielony przycisk)
3. Nazwij repozytorium np. "diabetes-ml-predictor"
4. Opcjonalnie dodaj opis: "System przewidywania ryzyka cukrzycy z wykorzystaniem ML"
5. **NIE** zaznaczaj "Initialize with README" (bo już masz pliki)
6. Kliknij "Create repository"

### Krok 2: Skonfiguruj remote repository
```bash
# Dodaj remote repository (zastąp USERNAME swoją nazwą użytkownika)
git remote add origin https://github.com/USERNAME/diabetes-ml-predictor.git

# Sprawdź czy zostało dodane
git remote -v
```

### Krok 3: Wypchnij kod na GitHub
```bash
# Wypchnij kod na GitHub (pierwszy raz)
git push -u origin main

# W przyszłości możesz używać tylko:
git push
```

## 🔧 Alternatywne Rozwiązania

### Jeśli masz problemy z HTTPS:
```bash
# Użyj SSH (jeśli masz skonfigurowane klucze SSH)
git remote add origin git@github.com:USERNAME/diabetes-ml-predictor.git
```

### Jeśli chcesz zmienić nazwę branch:
```bash
# Zmień nazwę z main na master (jeśli potrzebujesz)
git branch -M master
git push -u origin master
```

## 📋 Sprawdzenie Statusu

### Sprawdź czy wszystko działa:
```bash
# Sprawdź status
git status

# Sprawdź remote
git remote -v

# Sprawdź branch
git branch -a

# Sprawdź log
git log --oneline -3
```

## 🛠️ Rozwiązywanie Problemów

### Problem: "remote origin already exists"
```bash
# Usuń istniejący remote
git remote remove origin

# Dodaj ponownie
git remote add origin https://github.com/USERNAME/diabetes-ml-predictor.git
```

### Problem: "Authentication failed"
1. Użyj Personal Access Token zamiast hasła
2. Lub skonfiguruj SSH keys

### Problem: "Repository not found"
1. Sprawdź czy repozytorium istnieje na GitHub
2. Sprawdź czy nazwa użytkownika jest poprawna
3. Sprawdź czy masz uprawnienia do repozytorium

## 📁 Co zostanie wrzucone na GitHub

### ✅ Pliki które zostaną wrzucone:
- Wszystkie pliki .py (skrypty)
- README.md
- requirements.txt
- .gitignore
- Dokumentacja (.md)

### ❌ Pliki które NIE zostaną wrzucone (dzięki .gitignore):
- Pliki wygenerowane (.csv, .pkl, .png)
- __pycache__/
- Pliki tymczasowe

## 🎯 Po Wrzuceniu na GitHub

Użytkownicy będą mogli:
1. Sklonować repozytorium: `git clone https://github.com/USERNAME/diabetes-ml-predictor.git`
2. Zainstalować zależności: `pip install -r requirements.txt`
3. Uruchomić proces: `python run_all_simple.py`
4. Uruchomić aplikację: `python run_predictor.py`

## 💡 Wskazówki

- Zawsze sprawdzaj `git status` przed commitowaniem
- Używaj opisowych komunikatów commit: `git commit -m "Dodaj funkcję X"`
- Regularnie rób `git push` aby zsynchronizować z GitHub
- Używaj branchy do eksperymentów: `git checkout -b feature/new-feature`
