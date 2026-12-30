# Wymóg 2.1 — adapter wejścia CSV (O2)

## Zakres

Dodać opcjonalny adapter CSV, który zwraca dokładnie wspólny typ danych z req1_1. Przyjąć jeden prosty, udokumentowany schemat liczbowych cech i binarnej etykiety oraz deterministyczny split/preprocessing wspólny z generatorem.

## Granice

Nie zmieniać kontraktu danych, implementować algorytmu uczenia ani alternatywnego preprocessingu. Schemat i walidacja wejścia muszą zostać zamrożone przed wdrożeniem adapterów O2; nie obsługiwać ogólnych formatów tabelarycznych poza ustalonym schematem.

## Zamrożony schemat i wybór źródła

- Nagłówek `x1,x2,...,xN,label` jest obowiązkowy. Kolejność jest stała, a liczba cech wynika z nagłówka. Obsługiwane są LF i CRLF oraz spacje i tabulatory wokół pól.
- Pola są rozdzielone przecinkiem, bez cytowania i pustych wierszy. Cechy to skończone liczby dziesiętne z kropką, także w notacji wykładniczej. Etykieta ma literalną wartość `0` lub `1`. Błędy składni wskazują ścieżkę, wiersz i kolumnę pola, liczone od 1.
- `--data-csv FILE` lub pole JSON `data_csv` wybiera plik; puste lub nieobecne pole JSON wybiera generator. Wymiary CSV są odczytywane z pliku. Każde źródło korzysta z istniejącego `prepare_splits`.

## Kryteria akceptacji

- Poprawny plik daje te same wartości i split dla tego samego seed.
- Błędne wymiary, brakujące/nienumeryczne wartości, etykiety spoza {0,1} i niejednoznaczne nagłówki są zgłaszane z kontekstem wiersza/kolumny.
- Dane CSV po preprocessingu można przekazać bezpośrednio do sekwencyjnego, OpenMP, MPI i CUDA.

## Sign-off — testy

Dodać fixture poprawny, pusty, uszkodzony, etykietę błędną, wymiar nierówny i NaN/Inf; test zgodności wynikowego kontraktu oraz deterministycznego preprocessingu.

## Raport

Po implementacji uzupełnić `docs/report/req2_1.md` opisem schematu, źródła danych i udziału własnego.
