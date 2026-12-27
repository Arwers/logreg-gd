# Wymóg 1.3 — adapter OpenMP (O1)

## Zakres

Równolegle obliczać lokalne sumy gradientu dla rozłącznych zakresów przykładów batcha, zredukować je do jednego gradientu i wykonać dokładnie jedną wspólną aktualizację wag/biasu. Udostępnić ustawienie liczby wątków.

## Granice

Nie zmieniać semantyki kroku ani danych. Nie używać atomowych, niesynchronizowanych aktualizacji wag. Bez implementacji MPI/CUDA i bez zmiany przebiegu treningu.

## Zamrożony interfejs

- Nagłówek `include/logreg/openmp.hpp`, implementacja `src/OpenMP/openmp.cpp`.
- `compute_batch_gradient_openmp(dataset, indices, model, num_threads)` zwraca gradient i stratę bez mutowania modelu.
- `train_batch_openmp(model, dataset, indices, learning_rate, num_threads)` redukuje gradient, po czym wywołuje jedną wspólną aktualizację SGD.
- `num_threads` musi być dodatnie; liczba użytych wątków jest ograniczana do liczby przykładów batcha.
- Wymagany backend CMake to `OpenMP::OpenMP_CXX`; test OpenMP jest osobnym celem CTest.

## Kryteria akceptacji

- Dla ustalonego batcha gradient i nowy model zgadzają się z referencją sekwencyjną w jawnej tolerancji.
- Różne liczby wątków nie gubią ani nie dublują przykładów.
- Pomiary backendu mogą oddzielić rdzeń redukcji od pełnego czasu.

## Sign-off — testy

Testy zgodności z referencją dla 1 i wielu wątków, batchy mniejszych/niepodzielnych przez liczbę wątków, biasu, gradientu zerowego i powtarzalnego uruchomienia. Test regresyjny wykrywa wielokrotną aktualizację wag w obrębie batcha. Błędne wejście jest odrzucane przed wejściem do regionu lub po bezpiecznym zebraniu statusów wątków.

## Raport

Po implementacji uzupełnić `docs/report/req1_3.md` o podział pracy, redukcję, synchronizację i pomiary.
