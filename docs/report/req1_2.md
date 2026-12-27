# Req 1.2 — stabilny krok SGD i referencja

## Własna implementacja

Interfejs i implementacja referencyjna znajdują się w `include/logreg/model.hpp` oraz `src/model.cpp`. `Model` przechowuje wagi i bias oddzielnie. `compute_batch_gradient` liczy predykcje, średnią BCE i średni gradient bez mutowania wag; `apply_sgd` wykonuje jedną aktualizację po całej redukcji. Nie ma regularyzacji L2.

Logit to `z = w·x + b`. Sigmoida używa postaci zależnej od znaku logitu, aby uniknąć przepełnienia `exp`. BCE jest liczona jako `softplus(z)` dla etykiety 0 i `softplus(-z)` dla etykiety 1, również w postaci zależnej od znaku. Gradient dla każdego przykładu to `(sigmoid(z)-y)x` oraz `(sigmoid(z)-y)` dla biasu; wynik dzielony jest przez faktyczną liczbę indeksów batcha.

Predykcja klasy używa progu 0.5; dokładne `p=0.5` oznacza klasę 1. Błędne wymiary, pusty batch, etykieta niebinarna, indeks spoza zbioru i niedodatni learning rate są odrzucane.

## Weryfikacja

Testy sprawdzają BCE i sigmoidę przy logitach `-1000` i `1000`, centralne różnice skończone dla każdego gradientu oraz biasu, ręczne obliczenie batcha, batch jednoelementowy, pojedynczą aktualizację wspólnych parametrów, brak członu L2 i próg predykcji. Fixture `tests/fixtures/sgd_reference.hpp` zawiera mały ręcznie policzony przykład do porównania OpenMP, MPI i CUDA.

Komendy:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build
ctest --test-dir build --output-on-failure
```

Wynik w środowisku roboczym: 2/2 testy CTest przechodzą (req1.1 i req1.2), GCC 11.4, CMake 3.22.1. Test finite-difference porównuje centralny iloraz różnic dla kroku `1e-6` z gradientem analitycznym, tolerancja `2e-8`.
