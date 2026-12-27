# Wymóg 1.4 — wspólny przebieg, konfiguracja i artefakty (O1)

## Zakres

Zaimplementować wspólny sterownik treningu, który wywołuje wybrany adapter, tasuje train co epokę deterministycznie, zachowuje mniejszy ostatni batch, mierzy validation loss/accuracy i próg validation accuracy. Dodać opcjonalny early stopping z patience. Obsłużyć parametry CLI albo osobne wczytanie kompletnej konfiguracji JSON bez nadpisań. Zapisać najlepszy i ostatni model do JSON oraz historię i pomiary do CSV.

## Granice

Sterownik nie implementuje wewnętrznych obliczeń adapterów. Nie używa testu do skalowania, doboru progu, early stoppingu ani wyboru checkpointu. Nie implementuje loadera CSV ani badania batch size.

## Zamrożony interfejs i CLI

- Publiczny interfejs: `include/logreg/training.hpp` oraz `include/logreg/config.hpp`; implementacje: `src/training.cpp`, `src/config.cpp`, aplikacja `src/main.cpp`.
- `run_training(train, validation, config, gradient_computer)` nie przyjmuje splitu testowego. Adapter gradientu jest wstrzykiwany jako funkcja, więc przyszłe MPI/CUDA mogą użyć tego samego przebiegu.
- Obsługiwane backendy CLI: `sequential`, `openmp`. Wątki OpenMP wybiera `--threads`.
- Bezpośrednie opcje CLI: `--seed`, `--n-samples`, `--n-features`, `--learning-rate`, `--batch-size`, `--epochs`, `--validation-accuracy-threshold`, `--backend`, `--threads`, `--early-stopping`/`--no-early-stopping`, `--patience` oraz cztery ścieżki artefaktów.
- `--config FILE` jest samodzielnym trybem i nie może być łączony z nadpisaniami. `--save-config FILE [options]` zapisuje pełny JSON i kończy bez treningu.
- JSON jest kompletny i ścisły: wymagane są `seed`, `n_samples`, `n_features`, `learning_rate`, `batch_size`, `epochs`, `validation_accuracy_threshold`, `backend`, `num_threads`, `early_stopping.{enabled,patience}` i `artifacts.{best_model_json,last_model_json,history_csv,measurements_csv}`. Brak lub nieznane pole powoduje czytelny błąd.
- Konfiguracja/model używa JsonCpp; CMake wymaga pakietu `jsoncpp`.

## Kryteria akceptacji

- Dla seedów i konfiguracji wyniki sterownika są powtarzalne w ramach danego backendu.
- Zachowane są końcowy model i model o najlepszej validation accuracy; remis wybiera wcześniejszą epokę.
- `--config` wczytuje całość; błędne/niekompletne JSON i konfliktowe flagi kończą się czytelnym błędem.
- CSV zawiera parametry runu, epokę, loss, accuracy i wymagane pomiary; pomiary obliczania/redukcji gradientu (`core_seconds`) oraz całej epoki (`full_epoch_seconds`) są odróżnione.

## Sign-off — testy

Testy cyklu batch/epoka, tasowania seedem, niepełnego batcha, progu validation, patience i wyłączenia early stoppingu, wyboru checkpointu/remisu, round-trip konfiguracji/modelu JSON, schematu CSV, niekompletnego JSON i odmowy użycia testu w decyzjach treningowych (brak testu w sygnaturze sterownika).

## Raport

Po implementacji uzupełnić `docs/report/req1_4.md` opisem interfejsu, konfiguracji i artefaktów.
