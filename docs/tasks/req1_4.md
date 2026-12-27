# Wymóg 1.4 — wspólny przebieg, konfiguracja i artefakty (O1)

## Zakres

Zaimplementować wspólny sterownik treningu, który wywołuje wybrany adapter, tasuje train co epokę deterministycznie, zachowuje mniejszy ostatni batch, mierzy validation loss/accuracy i próg validation accuracy. Dodać opcjonalny early stopping z patience. Obsłużyć parametry CLI albo osobne wczytanie kompletnej konfiguracji JSON bez nadpisań. Zapisać najlepszy i ostatni model do JSON oraz historię i pomiary do CSV.

## Granice

Sterownik nie implementuje wewnętrznych obliczeń adapterów. Nie używa testu do skalowania, doboru progu, early stoppingu ani wyboru checkpointu. Nie implementuje loadera CSV ani badania batch size.

## Kryteria akceptacji

- Dla seedów i konfiguracji wyniki sterownika są powtarzalne w ramach danego backendu.
- Zachowane są końcowy model i model o najlepszej validation accuracy; remis wybiera wcześniejszą epokę.
- `--config` wczytuje całość; błędne/niekompletne JSON i konfliktowe flagi kończą się czytelnym błędem.
- CSV zawiera parametry runu, epokę, loss, accuracy i wymagane pomiary; pomiary rdzenia i pełne są odróżnione.

## Sign-off — testy

Dodać testy cyklu batch/epoka, tasowania seedem, niepełnego batcha, progu validation, patience i wyłączenia early stoppingu, wyboru checkpointu/remisu, round-trip konfiguracji/modelu JSON, schematu CSV oraz odmowy użycia testu w decyzjach treningowych.

## Raport

Po implementacji uzupełnić `docs/report/req1_4.md` opisem interfejsu, konfiguracji i artefaktów.
