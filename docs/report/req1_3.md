# Req 1.3 — OpenMP

## Własna implementacja

Adapter znajduje się w `include/logreg/openmp.hpp` i `src/OpenMP/openmp.cpp`. OpenMP dzieli pozycje bieżącego batcha statycznie. Każdy worker akumuluje lokalną stratę, gradient wag i gradient biasu; po regionie partiale są łączone, a gradient dzielony przez globalną liczbę przykładów. Współdzielone wagi nie są modyfikowane wewnątrz regionu. `train_batch_openmp` wykonuje jedną aktualizację po redukcji.

Liczbę wątków podaje wywołujący. Wartość musi być dodatnia; liczba faktycznie żądana do regionu nie przekracza rozmiaru batcha. Rozmiary batcha niepodzielne przez liczbę wątków są obsługiwane przez pętlę `omp for schedule(static)`. Walidacja indeksów i etykiet odbywa się przed regionem; błąd wartości niefinitywnej jest przekazywany przez flagę workera i zgłaszany po regionie.

## Weryfikacja

Testy porównują stratę i gradient z referencją sekwencyjną dla 1, 2 i 8 żądanych wątków, dla batcha mniejszego od liczby wątków oraz niepodzielnego przez 2. Sprawdzają gradient zerowy, identyczne powtórne uruchomienia, aktualizację wag i biasu dokładnie raz oraz odrzucenie niepoprawnej liczby wątków i niefinitywnej cechy. Ręczny fixture pochodzi ze wspólnego `tests/fixtures/sgd_reference.hpp`.

Uruchomienie:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build
ctest --test-dir build --output-on-failure
```

Wynik: 3/3 testy CTest przechodzą na GCC 11.4.0, CMake 3.22.1, OpenMP 4.5. Pomiarów wydajności nie dodano do sign-off req1.3; task 2.4 obejmuje eksperymenty i surowe pomiary.
