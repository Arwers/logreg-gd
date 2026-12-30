# Podział pracy i postęp

Zakres to projekt dwuosobowy: O1 — Marcin Fortuna; O2 — Karol Gacoń. Podział jest nierównoległy pod względem tematu (O1 przygotowuje kontrakt i referencję, O2 implementuje rozproszone/GPU adaptery i wejście CSV), lecz możliwie równy pod względem wysiłku. Fragmenty można rozwijać niezależnie po zamrożeniu wspólnego interfejsu danych/modelu. Obie osoby przeglądają całość przed integracją.

| Wymóg | Odpowiedzialny | Zakres atomowy | Zależność | Status |
|---|---|---|---|---|
| 1.1 | O1 — Marcin Fortuna | Wspólny kontrakt danych, generator, deterministyczny split i z-score train-only | Brak; kontrakt pierwszy | Ukończone; sign-off zaliczony |
| 1.2 | O1 — Marcin Fortuna | Stabilna matematyka BCE/sigmoida, gradient i referencyjny krok sekwencyjny | 1.1 (kontrakt danych) | Ukończone; sign-off zaliczony |
| 1.3 | O1 — Marcin Fortuna | Adapter OpenMP redukujący gradient lokalnie i wykonujący wspólną aktualizację | 1.2 (zamrożony krok) | Ukończone; sign-off zaliczony |
| 1.4 | O1 — Marcin Fortuna | Wspólny przebieg treningu/ewaluacji, w tym CLI/JSON i artefakty JSON/CSV | 1.1–1.2; nie implementuje adapterów MPI/CUDA | Ukończone; sign-off zaliczony |
| 2.1 | O2 — Karol Gacoń | Opcjonalny loader CSV do kontraktu danych | Kontrakt 1.1 | Ukończone; sign-off zaliczony |
| 2.2 | O2 — Karol Gacoń | Adapter MPI: partycje danych, lokalny gradient, Allreduce i metryki | Kontrakt 1.1–1.2 | Ukończone; sign-off zaliczony na 1, 2 i 4 rankach |
| 2.3 | O2 — Karol Gacoń | Adapter CUDA z batch transferem, wagami na GPU i synchronizacją | Kontrakt 1.1–1.2 | Ukończone; sign-off zaliczony na RTX 4070 |
| 2.4 | O2 — Karol Gacoń | Eksperyment jawnej listy batch size oraz surowe porównanie czasu/jakości | Przebieg 1.4 i adaptery 1.3/2.2/2.3 | Ukończone; sign-off zaliczony, wyniki MPI i CUDA z jednej maszyny |

## Szczegóły wymagań

Każdy wiersz wskazuje pojedynczy opis zakresu i sign-off:

| Wymóg | Specyfikacja taska | Materiał do raportu |
|---|---|---|
| 1.1 | [tasks/req1_1.md](tasks/req1_1.md) | [report/req1_1.md](report/req1_1.md) |
| 1.2 | [tasks/req1_2.md](tasks/req1_2.md) | [report/req1_2.md](report/req1_2.md) |
| 1.3 | [tasks/req1_3.md](tasks/req1_3.md) | [report/req1_3.md](report/req1_3.md) |
| 1.4 | [tasks/req1_4.md](tasks/req1_4.md) | [report/req1_4.md](report/req1_4.md) |
| 2.1 | [tasks/req2_1.md](tasks/req2_1.md) | [report/req2_1.md](report/req2_1.md) |
| 2.2 | [tasks/req2_2.md](tasks/req2_2.md) | [report/req2_2.md](report/req2_2.md) |
| 2.3 | [tasks/req2_3.md](tasks/req2_3.md) | [report/req2_3.md](report/req2_3.md) |
| 2.4 | [tasks/req2_4.md](tasks/req2_4.md) | [report/req2_4.md](report/req2_4.md) |

## Kolejność integracji

1. O1 zamraża typy i interfejs danych/modelu w 1.1; O2 może wtedy pracować na kontrakcie.
2. O1 kończy sekwencyjny krok 1.2. O2 może równolegle pisać loader CSV i adaptery za mockiem tego kontraktu.
3. O1 dostarcza OpenMP i przebieg CLI; O2 dostarcza MPI, CUDA i badanie batch size.
4. Każdy autor dostarcza testy sign-off dla swojego taska. Integracja uruchamia cały zestaw testów i porównuje backendy z referencją.
5. Po przejrzeniu całości aktualizujemy statusy i uzupełniamy raporty o rzeczywiste parametry, wyniki i ograniczenia.
