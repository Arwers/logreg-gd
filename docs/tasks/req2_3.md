# Wymóg 2.3 — adapter CUDA (O2)

## Zakres

Zaimplementować CUDA kernel(e) do predykcji, stabilnej straty/gradientu i aktualizacji wag/biasu dla bieżącego batcha. Wagi pozostają na GPU; bieżące batch’e kopiowane są z CPU. Aktualizacja jest jedna na batch po redukcji wszystkich wkładów.

## Granice

Zachować semantykę req1_1/req1_2. Nie przenosić treningu na inny optymalizator i nie utrzymywać alternatywnego preprocessingu. Nie zakładać bitowej równości z CPU; tolerancję trzeba uzasadnić testem.

## Kryteria akceptacji

- Dla małych batchy gradient, strata i aktualizacja zgadzają się z referencją.
- Obsłużone są rozmiary niepodzielne przez rozmiar bloku, bias, duże logity i ostatni mniejszy batch.
- Transfer batcha jest uwzględniony w pełnym czasie; czas rdzenia oddziela transfery, a kernel GPU jest synchronizowany przed zakończeniem pomiaru.
- Alokacje i błędy CUDA są obsłużone; dane/wagi nie są kopiowane bez potrzeby przy każdym elemencie.

## Sign-off — testy

Dodać testy porównania gradientu/straty/modelu z referencją dla różnych batchy i wymiarów, przypadków brzegowych bloków, skrajnych logitów, transferu i synchronizacji. Testy CUDA mają być oznaczone jako wymagające dostępnego GPU.

## Raport

Po implementacji uzupełnić `docs/report/req2_3.md` o własne kernele, układ redukcji, transfery, synchronizację i konfigurację GPU.
