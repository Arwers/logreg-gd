# Wymóg 1.3 — adapter OpenMP (O1)

## Zakres

Równolegle obliczać lokalne sumy gradientu dla rozłącznych zakresów przykładów batcha, zredukować je do jednego gradientu i wykonać dokładnie jedną wspólną aktualizację wag/biasu. Udostępnić ustawienie liczby wątków.

## Granice

Nie zmieniać semantyki kroku ani danych. Nie używać atomowych, niesynchronizowanych aktualizacji wag. Bez implementacji MPI/CUDA i bez zmiany przebiegu treningu.

## Kryteria akceptacji

- Dla ustalonego batcha gradient i nowy model zgadzają się z referencją sekwencyjną w jawnej tolerancji.
- Różne liczby wątków nie gubią ani nie dublują przykładów.
- Pomiary backendu mogą oddzielić rdzeń redukcji od pełnego czasu.

## Sign-off — testy

Dodać testy zgodności z referencją dla 1 i wielu wątków, batchy mniejszych/niepodzielnych przez liczbę wątków, biasu, gradientu zerowego i powtarzalnego uruchomienia. Dodać test regresyjny, który wykryje wielokrotną aktualizację wag w obrębie batcha.

## Raport

Po implementacji uzupełnić `docs/report/req1_3.md` o podział pracy, redukcję, synchronizację i pomiary.
