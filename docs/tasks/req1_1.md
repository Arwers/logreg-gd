# Wymóg 1.1 — kontrakt danych i przygotowanie zbioru (O1)

## Zakres

Zdefiniować wspólny typ danych do treningu binarnej regresji i zamrozić jego interfejs dla pozostałych zadań. Dodać generator syntetyczny z parametrami `n_samples`, `n_features`, `seed`; cechy z ustalonego rozkładu normalnego, ukryte wagi deterministycznie z tego samego seed streamu, etykiety Bernoulliego o prawdopodobieństwie `sigmoid(X*w_true)`. Podzielić deterministycznie i stratyfikowanie dane 70/15/15. Dopasować z-score wyłącznie na train, zastosować do validation/test. Udostępnić także bias przez osobne pole modelu, nie przez modyfikację macierzy wejściowej.

## Granice

Nie implementować loadera CSV, funkcji straty, uczenia ani backendów. Udokumentować kontrakt: typ numeryczny, układ cech, etykiety, ownership/lifetime, split, skalowanie, seed i obsługę cechy o zerowym odchyleniu. Nie zmieniać danych wejściowych po przekazaniu adapterowi.

## Zamrożony interfejs

- Nagłówek: `include/logreg/data.hpp`.
- `Dataset`: rozmiary `n_samples`, `n_features`; `features` jako owned `std::vector<double>` w row-major; `labels` jako owned `std::vector<std::uint8_t>` z wartościami 0/1; bias nie jest kolumną cech.
- `generate_dataset(n_samples, n_features, seed)` tworzy cechy `N(0,1)`, ukryte wagi i etykiety Bernoulliego z niezależnych strumieni RNG wyprowadzonych z seedu.
- `prepare_splits(dataset, seed)` zwraca `PreparedSplits { train, validation, test, standardizer }`. Każda klasa musi zawierać co najmniej trzy rekordy, aby wystąpić w każdym splicie.
- Skalowanie używa populacyjnego odchylenia standardowego obliczonego na train. Gdy odchylenie wynosi zero, skala wynosi 1, więc transformowana stała cecha ma wartość zero.
- Dane są własnością struktur wynikowych; backendy powinny traktować je jako read-only po przygotowaniu.

## Kryteria akceptacji

- Ten sam seed i parametry odtwarzają ten sam zbiór, split i statystyki.
- Splity są rozłączne, mają oczekiwane proporcje z możliwym zaokrągleniem i zachowują udział klas.
- Średnie/odchylenia po skalowaniu liczone na train są zgodne z 0/1 w tolerancji; validation/test nie uczestniczą w dopasowaniu.
- Wymiar, etykiety i rozkład pamięci mają jawny kontrakt w nagłówku współdzielonym z O2.
- Wyjątki: `std::invalid_argument` dla błędnych wymiarów/danych lub zbyt małej klasy; `std::length_error` przy przepełnieniu rozmiaru macierzy.

## Sign-off — testy

Dodać testy deterministyczności, rozłączności i proporcji splitów, train-only skalowania (w tym wykrywanie przecieku), zerowego odchylenia, rozmiarów brzegowych oraz zakresu wartości etykiet. Test kontraktu musi być dostępny dla adapterów MPI/CUDA.

## Raport

Po implementacji uzupełnić `docs/report/req1_1.md` rzeczywistym opisem generatora, splitu i skalowania.
