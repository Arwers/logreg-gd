# Req 2.2 — MPI

Rank 0 przygotowuje podział i rozsyła ciągłe, rozłączne fragmenty train i validation przez `MPI_Scatterv`. Fragmenty różnią się wielkością najwyżej o jeden rekord. Rank 0 przechowuje źródłowe dane, pozostałe ranki dostają tylko własne rekordy. Każdy rank odtwarza tę samą globalną permutację epoki, wybiera indeksy ze swojego zakresu i sumuje ich wkłady. Rank bez przykładów wnosi zera.

`MPI_Allreduce` sumuje wagową część gradientu, gradient biasu i stratę partii. Dopiero po redukcji każdy rank dzieli przez rzeczywisty globalny rozmiar batcha i wykonuje jedną aktualizację. Walidacja redukuje sumę strat i liczbę poprawnych predykcji, po czym dzieli przez globalny rozmiar validation. Kolejność sumowania `double` może różnić się od referencji sekwencyjnej.

Czas rdzenia obejmuje obliczenie lokalne i redukcję gradientu, a czas epoki dodatkowo obejmuje tasowanie, aktualizacje, komunikację walidacyjną i checkpointy. Na końcu epoki raportowane jest maksimum czasu ranków dla każdej miary. Wstępne przygotowanie i rozesłanie danych jest poza czasem epoki. Testy wykonano lokalnie na Windows z Microsoft MPI 10.1.1 i MSVC 19.41 na AMD Ryzen 5 7600, 6 rdzeni, 12 wątków sprzętowych. Współdzielenie tej maszyny potwierdza etykieta `mpi-local`.

CTest na 1, 2 i 4 rankach sprawdził rozłączne i powtarzalne partycje, nierówne fragmenty, przypadek mniejszej liczby rekordów niż ranków, niepełny batch, ranki bez danych w bieżącym batchu i zgodność modelu po każdym kroku. Wagi i bias są identyczne pomiędzy rankami. Porównanie gradientu, straty, modelu i metryk z referencją przeszło przy bezwzględnej tolerancji `1e-12`. Osobne uruchomienie na czterech rankach potwierdziło ścieżkę CLI od wejścia CSV po artefakty ranku 0. Pomiary skalowania należą do [req 2.4](req2_4.md).
