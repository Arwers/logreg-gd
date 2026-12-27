# Wymóg 2.1 — adapter wejścia CSV (O2)

## Zakres

Dodać opcjonalny adapter CSV, który zwraca dokładnie wspólny typ danych z req1_1. Przyjąć jeden prosty, udokumentowany schemat liczbowych cech i binarnej etykiety oraz deterministyczny split/preprocessing wspólny z generatorem.

## Granice

Nie zmieniać kontraktu danych, implementować algorytmu uczenia ani alternatywnego preprocessingu. Schemat i walidacja wejścia muszą zostać zamrożone przed wdrożeniem adapterów O2; nie obsługiwać ogólnych formatów tabelarycznych poza ustalonym schematem.

## Kryteria akceptacji

- Poprawny plik daje te same wartości i split dla tego samego seed.
- Błędne wymiary, brakujące/nienumeryczne wartości, etykiety spoza {0,1} i niejednoznaczne nagłówki są zgłaszane z kontekstem wiersza/kolumny.
- Dane CSV po preprocessingu można przekazać bezpośrednio do sekwencyjnego, OpenMP, MPI i CUDA.

## Sign-off — testy

Dodać fixture poprawny, pusty, uszkodzony, etykietę błędną, wymiar nierówny i NaN/Inf; test zgodności wynikowego kontraktu oraz deterministycznego preprocessingu.

## Raport

Po implementacji uzupełnić `docs/report/req2_1.md` opisem schematu, źródła danych i udziału własnego.
