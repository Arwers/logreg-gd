# Temat 38 — Regresja logistyczna z redukcją gradientów

Opracowano na podstawie karty 38 (identyfikator D09) z materiału kursowego PRIR 2026/2027.

## Cel i zakres

Zaimplementować uczenie binarnej regresji logistycznej metodą mini-batch SGD. Dla każdej partii należy obliczać predykcje, stratę i gradient, połączyć gradienty przykładów, a następnie zaktualizować wagi. Równoległość obejmuje obliczenia na przykładach; aktualizacja wag jest wspólna dla danej partii. Celem eksperymentalnym jest ocena czasu osiągnięcia określonej jakości modelu.

Program wczytuje cechy i etykiety, przyjmuje współczynnik uczenia, rozmiar partii, liczbę epok i ziarno oraz zapisuje model i historię straty. Sigmoida i strata muszą być liczone stabilnie numerycznie. Skalowanie cech dopasowuje się wyłącznie na danych treningowych.

## Wymagane warianty

- **Referencyjny sekwencyjny:** punkt odniesienia dla poprawności i pomiarów.
- **OpenMP:** liczyć lokalne gradienty dla części przykładów, zredukować je przed jedną wspólną aktualizacją wag. Bez niesynchronizowanych równoległych modyfikacji parametrów.
- **MPI:** podzielić przykłady globalnej partii między procesy; `Allreduce` łączy gradienty, po czym wszystkie procesy wykonują tę samą aktualizację.
- **CUDA lub OpenCL:** zaimplementować obliczanie predykcji, gradientu i aktualizacji. Ograniczyć transfery, pozostawiając parametry i w miarę możliwości dane na urządzeniu.

Wersje używają tego samego celu i danych. Dla pomiaru skalowania należy zachować globalny rozmiar partii albo jawnie wyjaśnić zmianę.

## Sprawdzenie i wyniki

- Sprawdzić gradient na małym przykładzie, np. metodą różnic skończonych.
- Raportować stratę, accuracy, czas epoki i czas do uzyskania zadanego progu jakości.
- Opisać tolerancje numeryczne, podział danych i różnice algorytmiczne.

## Zakres dwóch osób

Poza podstawowym SGD zespół realizuje analizę wielkości partii **lub** rzadziej synchronizowany wariant z kontrolą zmiany zbieżności. Wariant asynchroniczny nie może ukrywać wpływu opóźnionych wag: trzeba zdefiniować częstotliwość synchronizacji i porównać jakość oraz czas do jakości z wariantem synchronicznym.

Pytanie badawcze (opcjonalne): jak wielkość partii i częstotliwość synchronizacji wpływają na czas do jakości?
