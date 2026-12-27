# Req 1.1 — dane, generator i preprocessing

## Implementacja

Wspólny kontrakt znajduje się w `include/logreg/data.hpp`. `Dataset` przechowuje cechy jako `double` w jednym wektorze row-major oraz etykiety 0/1 w osobnym wektorze. Bias pozostaje parametrem modelu, a nie cechą syntetyczną.

Generator tworzy `N(0,1)` cechy i ukryte wagi, po czym losuje każdą etykietę z rozkładu Bernoulliego o prawdopodobieństwie `sigmoid(X·w_true)`. Cechy, wagi i etykiety używają niezależnych strumieni `mt19937_64`, deterministycznie wyprowadzonych z seedu. Powtórzenie parametrów i seedu w tym samym środowisku odtwarza dane.

`prepare_splits` tasuje indeksy osobno dla obu klas, przydziela rekordy w proporcji 70/15/15 metodą największej reszty i tasuje wynikowe splity. Żaden rekord nie jest kopiowany do więcej niż jednego splitu. Każda klasa wymaga co najmniej trzech rekordów, aby zachować jej obecność w train, validation i test.

Średnią i populacyjne odchylenie cech dopasowuje się wyłącznie na train. Te same parametry transformują validation i test. Dla cechy stałej odchylenie wynosi zero, więc używana jest skala 1, a wynik transformacji tej cechy pozostaje zerowy.

## Weryfikacja

Test `req1_1_data_contract` sprawdza powtarzalność generatora i splitu, różne seedy, kształt i row-major danych, binarne etykiety, dokładne proporcje na zbalansowanym przykładzie, rozłączność i kompletność splitów, train-only skalowanie, cechę stałą, zbyt małą klasę oraz błędne wymiary, etykiety i wartości niefinitywne.

Uruchomienie:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build
ctest --test-dir build --output-on-failure
```

Wynik: `1/1` test przechodzi na GCC 11.4 i CMake 3.22.1. Test nie wymaga zewnętrznych bibliotek.

## Ograniczenia

Reprodukowalność generatora jest gwarantowana dla tego samego środowiska biblioteki standardowej; standard C++ nie wymaga identycznych sekwencji rozkładów między różnymi implementacjami biblioteki. Przy porównaniu backendów należy wygenerować/przygotować dane raz i przekazać te same bufory każdemu backendowi.
