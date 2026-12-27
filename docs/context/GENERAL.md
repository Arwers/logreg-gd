# Wymagania ogólne projektu

Opracowano na podstawie sekcji „Wymagania wspólne”, „Zakres dla jednej i dwóch osób”, „Dokumentacja projektu” i „Rozwinięcie naukowe” z materiału kursowego PRIR 2026/2027. Wymagania pomiarowe i poprawnościowe zebrano również jako wymagania metodologiczne.

## Implementacje

- Projekt zawiera implementację referencyjną oraz wersje wykorzystujące OpenMP, MPI i CUDA lub OpenCL. Dopuszczalne odpowiedniki w wybranym języku wymagają uzgodnienia z prowadzącym.
- Wszystkie wersje przetwarzają te same dane i realizują ten sam cel obliczeniowy. Różnice algorytmów i dokładności są jawnie opisane.
- Własny kod obejmuje rdzeń obliczeń wskazany w karcie tematu. Biblioteki mogą wspierać wejście/wyjście, wizualizację, operacje pomocnicze i stanowić zoptymalizowany punkt odniesienia. Użycie biblioteki w rdzeniu należy opisać i oddzielić od wkładu własnego.
- Wystarczy udokumentowany interfejs CLI; rozbudowany GUI nie jest wymagany.
- Zespół dwuosobowy wykonuje także dodatek określony w karcie. Podział prac dokumentuje odpowiedzialności, a obie osoby powinny rozumieć całość.

## Poprawność i dane

- Wyniki równoległe porównywać z referencją sekwencyjną; sprawdzić przypadki brzegowe i ustalić tolerancję numeryczną.
- W eksperymentach losowych zapisywać ziarna i zapewnić rozłączne strumienie generatorów.
- W uczeniu maszynowym rozdzielić dane treningowe, walidacyjne i testowe. Przygotowanie cech oraz dobór progów nie mogą korzystać ze zbioru testowego.

## Pomiary

- Mierzyć osobno czas rdzenia obliczeń i pełny czas przetwarzania, uwzględniający istotne transfery, komunikację i I/O.
- Wykonać rozgrzewkę i co najmniej pięć niezależnych pomiarów każdej konfiguracji. Raportować medianę i rozrzut; dla metod losowych także wyniki wielu ziaren. Synchronizować operacje GPU przed końcem pomiaru.
- Dla CPU i MPI raportować przyspieszenie `S(p)=T(1)/T(p)` i efektywność `E(p)=S(p)/p` przy stałym problemie i tej samej metodzie. Podać liczbę wątków, procesów, rdzeni i węzłów. Wyniki MPI z jednego komputera oznaczyć jako lokalne.
- Dla GPU raportować czas, przepustowość oraz wpływ rozmiaru danych i konfiguracji bloków. Nie traktować liczby wątków GPU jako liczby rdzeni CPU w formule efektywności. Przyspieszenie GPU odnosić jawnie do wskazanej referencji i porównywać równy zakres operacji oraz jakość.

## Dokumentacja i oddanie

Dołączyć kod, instrukcję budowania i uruchomienia, opis danych, testy poprawności, konfigurację sprzętu i oprogramowania, surowe wyniki oraz skrypty tworzące wykresy. Sprawozdanie wyjaśnia podział obliczeń, synchronizację, komunikację i decyzje implementacyjne. Wnioski wynikają z pomiarów, także gdy MPI lub GPU nie przyspiesza obliczeń.

Pytanie badawcze z końca karty tematu jest opcjonalnym rozwinięciem, nie obowiązkowym zakresem zaliczenia.
