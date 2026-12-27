# Wymóg 1.2 — stabilny krok SGD i referencja sekwencyjna (O1)

## Zakres

Zaimplementować stabilną sigmoidę, binarną cross-entropy i sekwencyjny krok mini-batch SGD dla wag oraz trenowalnego biasu, bez L2. Gradient ma być średnią po przykładach aktualnego batcha. Referencja służy za oracle dla OpenMP/MPI/CUDA.

## Granice

Korzystać z zamrożonego kontraktu req1_1. Nie implementować argumentów CLI, loadera ani innych backendów. Jedna aktualizacja wag następuje po zsumowaniu gradientów całego batcha.

## Kryteria akceptacji

- Sigmoida i BCE zachowują wartości skończone dla dużych dodatnich/ujemnych logitów.
- Gradient wag i biasu zgadza się z centralnymi różnicami skończonymi na małym zbiorze.
- Wynik batcha równy ręcznemu obliczeniu; niepełny batch jest uśredniany przez własny rozmiar.
- Model zapisuje predykcję prawdopodobieństwa i klasę według ustalonego progu 0.5; trening nie używa testu.

## Sign-off — testy

Dodać testy sigmoidy/BCE w skrajnych zakresach, finite-difference gradientu, ręcznego batcha, biasu, batcha jednoelementowego i niepełnego oraz brak L2. Udostępnić mały fixture jako wspólny przypadek odniesienia backendów.

## Raport

Po implementacji uzupełnić `docs/report/req1_2.md` opisem wzorów, stabilizacji i wyniku kontroli gradientu.
