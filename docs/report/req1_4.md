# Req 1.4 — przebieg treningu, konfiguracja i artefakty

## Sterownik treningu

`run_training(train, validation, config, gradient_computer)` przyjmuje wyłącznie train i validation. Inicjalizuje zerowy model, tasuje indeksy train deterministycznym RNG z seedem config, zachowuje mniejszy ostatni batch i wywołuje przekazany adapter. Gradient jest liczony przed pojedynczą aktualizacją wag/biasu. Train loss uśredniany jest z uwzględnieniem rzeczywistych rozmiarów batchy.

Po każdej epoce sterownik oblicza validation loss i accuracy. Checkpoint aktualizuje tylko przy ściśle większej accuracy; remis zostawia wcześniejszy model. Zwraca najlepszy model, ostatni model, historię epok i czas do pierwszego osiągnięcia progu validation accuracy. Opcjonalny early stopping liczy epoki bez poprawy; zatrzymuje się po liczbie równej patience. Test nie jest przekazywany do sterownika.

## Konfiguracja i formaty

`logreg_train` obsługuje backend `sequential` albo `openmp` oraz flagi wyświetlane przez `--help`. Tryb `--config FILE` wczytuje całość bez override’ów. `--save-config FILE [flags]` zapisuje pełną konfigurację JSON i kończy bez uczenia. Parser wymaga kompletnych pól, odrzuca nieznane wartości i waliduje zakresy.

Model JSON zapisuje `format_version`, wagi i bias; zapisywany jest checkpoint best oraz last. `history.csv` zawiera epokę, train/validation loss, validation accuracy, najlepszą dotąd accuracy i flagę osiągnięcia progu. `measurements.csv` zawiera backend, seed, parametry, czasy rdzenia (adapter gradientu) oraz pełne czasy epok (tasowanie, gradient, aktualizacja, walidacja). Czas do jakości jest sumą pełnych czasów epok do pierwszej epoki, która osiągnęła próg.

JSON obsługuje JsonCpp. Konfiguracja, historia i pomiary nie zapisują zbioru testowego ani nie używają go do decyzji treningowych.

## Weryfikacja

Testy pokrywają deterministyczne tasowanie, zachowanie ostatniego batcha, próg, early stopping z patience i tryb bez early stoppingu, remis checkpointów, odmienny model best/last, round-trip config/model JSON, odrzucenie niekompletnego JSON i flag override przy `--config`, oraz nagłówki i wiersze CSV.

Uruchomienie:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build
ctest --test-dir build --output-on-failure
build/logreg_train --help
```

Wynik: 4/4 testy CTest przechodzą na GCC 11.4.0, CMake 3.22.1, OpenMP 4.5 i JsonCpp 1.9.5. CLI sprawdzono przez zapis konfiguracji JSON, jej wczytanie i trening OpenMP, z wygenerowaniem obu modeli oraz CSV.
