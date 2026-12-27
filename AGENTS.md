# Wskazówki dla agentów projektu

Przed zmianami przeczytaj [GENERAL.md](docs/context/GENERAL.md), [TOPIC.md](docs/context/TOPIC.md) i indeks [docs/context/README.md](docs/context/README.md), następnie [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Praca nad wymaganiami

- Realizuj zakres tylko z przypisanego pliku `docs/tasks/req*.md`; wymagania muszą być atomowe, z jawnymi granicami i zależnościami.
- Nie rozszerzaj zakresu na inne wymagania. W razie konfliktu dokumentów zgłoś go i użyj karty tematu oraz wymagań ogólnych jako źródeł nadrzędnych.
- Sign-off każdego wymagania obejmuje testy poprawności/regresji, które chronią integralność implementacji.
- Treść do sprawozdania zapisuj w pasującym `docs/report/req*.md` wyłącznie wtedy, gdy opisuje bezpośrednio wykonanie wymogu z tematu.
- Aktualizuj `docs/PROGRESS.md` zgodnie z rzeczywistym stanem; nie oznaczaj pracy jako ukończonej bez spełnionego sign-off.
- Zachowuj ten sam cel obliczeniowy i porównywalne dane we wszystkich backendach. Dokumentuj tolerancje, transfery, synchronizację i różnice numeryczne.

## Układ kontekstu

Indeks i mapę dokumentów utrzymuje `docs/context/README.md`. Nie duplikuj w taskach ogólnych wymagań; odnoś się do `docs/context/GENERAL.md` i `docs/context/TOPIC.md`, a w tasku doprecyzuj konkretne kryteria danego zadania.
