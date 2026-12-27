# Wymóg 2.2 — adapter MPI (O2)

## Zakres

Rozdzielić train/validation rekordy pomiędzy procesy MPI. Każdy proces oblicza lokalną sumę gradientu dla tych pozycji bieżącego globalnego batcha, które należą do jego partycji. `MPI_Allreduce` łączy gradient wag, biasu i wymagane sumy metryk; skalowanie gradientu używa globalnej liczby przykładów batcha. Wszyscy procesy wykonują zgodną aktualizację parametrów.

## Granice

Trzymać się zamrożonego kontraktu req1_1/req1_2. Nie replikować całego zbioru treningowego na każdym ranku. Nie zmieniać permutacji ani rozmiaru globalnego batcha; nie implementować schedulerów zadań.

## Kryteria akceptacji

- Przy tym samym seedzie globalne batch’e odpowiadają pozostałym backendom; lokalne partycje są rozłączne i kompletne.
- Po każdym kroku wszystkie ranki mają ten sam model; wynik zgadza się z referencją w tolerancji.
- Obsłużone są `N < liczba ranków`, nierówny podział, ostatni mniejszy batch i proces bez przykładu w danym batchu.
- Czas MPI jest oznaczony lokalny dla pojedynczej maszyny; komunikacja jest uwzględniona w pełnym czasie.

## Sign-off — testy

Dodać testy porównania z referencją dla 1/2/wielu ranków, nierównych shardów, pustego lokalnego udziału, niepełnego batcha, identyczności wag między rankami, globalnych metryk oraz odtwarzalnego podziału.

## Raport

Po implementacji uzupełnić `docs/report/req2_2.md` o podział danych, Allreduce, synchronizację, lokalny charakter MPI i wyniki.
