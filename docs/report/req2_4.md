# Req 2.4 — wpływ rozmiaru batcha

## Metoda

Pomiary wykonano na jednym komputerze z AMD Ryzen 5 7600 (6 rdzeni, 12 wątków sprzętowych) i NVIDIA GeForce RTX 4070 (12 282 MiB, SM 89). Użyto Windows 11 Education (kompilacja 26300.10248), MSVC 19.41 w trybie Release, OpenMP 2.0, Microsoft MPI 10.1.1, CUDA Toolkit 12.8 (`nvcc` 12.8.93, sterownik 621.47) i JsonCpp 1.9.6. Wszystkie pomiary MPI są lokalne. [Konfiguracja środowiska i każdego przebiegu](results/manifest.json).

W głównym porównaniu generator tworzył 16 384 rekordy o 32 cechach. Dla obu seedów (17 i 29) podział był stratyfikowany i deterministyczny (11 469 train, 2458 validation, 2457 test). Z-score był dopasowany na train. Każdy punkt zaczynał od zerowych wag i biasu, zachowywał deterministyczne tasowanie oraz ostatni, mniejszy batch. Ustawienia wspólne to learning rate 0,1, osiem epok, próg 85% validation accuracy i wyłączony early stopping.

| Seria | Zmienna | Stałe warunki |
|---|---|---|
| Batch | 32, 128, 512 rekordów w globalnym batchu | Sequential, OpenMP 4 wątki, MPI 4 ranki i CUDA blok 128. W obrębie serii danego backendu zmienia się wyłącznie batch. |
| Skalowanie CPU | 1, 2, 4 i 6 wątków OpenMP lub ranków MPI | Globalny batch 128, 16 384 rekordy i 32 cechy. Każde przyspieszenie ma punkt odniesienia z tego samego backendu i seeda. |
| Konfiguracja GPU | 4096, 16 384 i 65 536 rekordów oraz bloki 64, 128 i 256 | Globalny batch 128, 32 cechy, obydwa seedy. Przy ustalonym rozmiarze danych zmienia się tylko blok CUDA. |

Na każdy punkt przypadała jedna rozgrzewka i pięć niezależnych powtórzeń trenowania od początku. W badaniu batch size powtórzenia przeplatały wartości batcha. Z 42 konfiguracji zbiorczych uzyskano 58 punktów, 290 przebiegów i 2320 zmierzonych epok. Dodatkowo każdy punkt uruchomiono w pięciu osobnych procesach po jednej rozgrzewce w celu zmierzenia pełnego czasu, od startu programu i odczytu JSON po zapis modeli i CSV. Rozrzut raportujemy jako IQR, czyli Q3 − Q1, z interpolacją liniową.

Czas rdzenia to suma czasów kroków w epoce. W CPU i MPI obejmuje gradient i jego redukcję, a w CUDA trzy zsynchronizowane kernele, w tym aktualizację parametru. Pełny czas epoki obejmuje również tasowanie, transfery, walidację, komunikację i checkpointy. Czas do progu to suma pełnych czasów epok do pierwszej walidacji z accuracy co najmniej 85%. Surowe przebiegi zawierają też czas treningu wraz z przygotowaniem backendu oraz osobny pomiar przygotowania wspólnych danych. Porównania przyspieszenia między backendami opierają się na pełnym czasie epoki przy zgodnym globalnym batchu. Dla różnych batchy zmienia się liczba aktualizacji w epoce (359, 90 i 23 w głównym pomiarze).

Wybór checkpointu opiera się na najwyższej validation accuracy (remis wygrywa wcześniejsza epoka). Badanie wybiera batch według mediany tej metryki, z pierwszym batchem z listy w przypadku remisu. Dopiero po wyborze oceniono na test model z pierwszego powtórzenia zwycięskiego batcha. Strata treningowa w CSV jest średnią stratą przykładów w trakcie kroków SGD danej epoki.

## Wpływ rozmiaru batcha

Dla ustalonego seeda i batcha cztery backendy uzyskały identyczną validation accuracy. Największa różnica w medianie validation BCE przy tym samym ustawieniu wyniosła około 1 × 10⁻¹⁵. Wszystkie powtórzenia osiągnęły próg 85%.

| Batch | Seed 17 accuracy / BCE | Seed 29 accuracy / BCE |
|---:|---:|---:|
| 32 | 92,39% / 0,19592 | 89,50% / 0,24309 |
| 128 | 92,31% / 0,22605 | 89,42% / 0,27596 |
| 512 | 92,19% / 0,35836 | 89,46% / 0,34397 |

W tabeli czas pełnej epoki podano jako **mediana (IQR)**, a po ukośniku podano medianę czasu do progu. Wszystkie wartości są w milisekundach.

| Seed | Batch | Sequential | OpenMP, 4 wątki | MPI lokalne, 4 ranki | CUDA, blok 128 |
|---:|---:|---:|---:|---:|---:|
| 17 | 32 | 1,509 (0,143) / 1,394 | 1,183 (0,036) / 1,147 | 0,695 (0,158) / 0,646 | 32,240 (0,616) / 32,832 |
| 17 | 128 | 1,423 (0,060) / 1,484 | 0,848 (0,193) / 0,837 | 0,411 (0,043) / 0,384 | 8,648 (0,318) / 8,781 |
| 17 | 512 | 1,325 (0,159) / 1,297 | 0,755 (0,129) / 0,753 | 0,343 (0,054) / 0,331 | 2,451 (0,073) / 2,532 |
| 29 | 32 | 1,431 (0,023) / 1,380 | 1,138 (0,171) / 1,108 | 0,697 (0,153) / 0,705 | 31,254 (1,251) / 30,345 |
| 29 | 128 | 1,374 (0,049) / 1,281 | 0,825 (0,161) / 0,890 | 0,432 (0,030) / 0,441 | 8,582 (0,314) / 8,624 |
| 29 | 512 | 1,302 (0,013) / 1,262 | 0,606 (0,136) / 0,790 | 0,372 (0,041) / 0,363 | 2,444 (0,254) / 2,593 |

Batch 512 skrócił medianę pełnej epoki i dojścia do progu względem batcha 32 we wszystkich backendach dla obu seedów. Batch 32 dał niższą BCE i najwyższą validation accuracy, więc to jego model oceniono końcowo na test. Dla każdej implementacji test accuracy wyniosła 90,11% dla seeda 17 i 88,97% dla seeda 29. Różnice jakości między seedami były większe od zmian accuracy po zmianie batcha. [Test końcowy](results/test_metrics.csv) i [wykres porównania batchy](results/batch_comparison.png).

## Skalowanie i koszt całego uruchomienia

Dla globalnego batcha 128 przyspieszenie OpenMP przy czterech wątkach wyniosło 2,11× i 1,73× (efektywność 52,7% i 43,3% dla seedów 17 i 29). Przy sześciu wątkach było to 2,10× i 1,86×. MPI na czterech rankach osiągnęło 2,01× i 2,02× (50,2% i 50,5%), a na sześciu rankach 1,81× i 1,82×. [Skalowanie CPU i MPI](results/cpu_scaling.png) oraz [dane S(p) i E(p)](results/cpu_scaling.csv).

Dla seeda 17 i batcha 128 pełny pomiar procesu, wraz z uruchomieniem, przygotowaniem danych i zapisem artefaktów, dał 38,15 ms (IQR 1,25) dla referencji, 34,46 ms (1,15) dla OpenMP, 98,12 ms (2,49) dla MPI oraz 229,20 ms (11,02) dla CUDA. Dla ośmiu krótkich epok korzyść MPI widoczna wewnątrz epoki nie wystąpiła w pomiarze całego procesu. [Surowe czasy procesu](results/end_to_end.csv) i [mediany z IQR](results/end_to_end_summary.csv).

## CUDA

Przyspieszenie CUDA względem referencji, obliczone jako `T_sequential / T_CUDA`, mieściło się w zakresie 0,046–0,541× przy porównywalnych ustawieniach. Pełny czas CUDA obejmuje przygotowanie i transfer każdej partii, synchronizację oraz obsługę walidacji.

Przy batchu 128 i 65 536 rekordach pełne epoki trwały 33,10–35,53 ms, a czas rdzenia wynosił 7,92–8,52 ms. Przepustowość wynosiła około 5,38–5,79 mln rekordów train/s dla rdzenia i 1,29–1,39 mln/s dla pełnej epoki. Przy 4096 rekordach pełna epoka trwała 2,04–2,11 ms. Zmiana bloku między 64 a 256 miała mały wpływ na pełny czas w porównaniu ze zmianą rozmiaru danych. Wyniki opisują tę maszynę, ten układ kerneli i transfer batcha dla każdej aktualizacji. [Wykres konfiguracji GPU](results/gpu_configuration.png), [przepustowość](results/gpu_throughput.csv) i [porównanie z referencją](results/gpu_vs_sequential.csv).

## Odtworzenie i sign-off

Po skompilowaniu wersji Release z `-DLOGREG_ENABLE_MPI=ON -DLOGREG_ENABLE_CUDA=ON` uruchomić poniższe polecenia. Na Windowsie ścieżka `--trainer` wskazuje plik `logreg_train.exe`; przy generatorze wielokonfiguracyjnym znajduje się on w podkatalogu `Release`. Jeżeli `mpiexec` nie jest w PATH, przekazać jego ścieżkę przez `--mpiexec`. Do odtworzenia wykresów potrzebny jest Matplotlib (zweryfikowano z 3.10.7).

~~~sh
python scripts/run_experiments.py --trainer build/logreg_train --raw-dir build-experiment --output build-report
python scripts/plot_experiments.py build-report
~~~

Pełna konfiguracja zapisuje seedy, listy batchy, typy backendów i pozostałe ustawienia. Każdy wiersz pomiaru jest identyfikowalny przez konfigurację, seed, batch i numer powtórzenia. [Pomiary epok](results/epochs.csv), [pomiary powtórzeń](results/runs.csv), [mediany i rozrzuty](results/summary.csv) oraz [czasy całych serii](results/wall_time.csv).

Sign-off CTest obejmuje walidację listy, eksport CSV i JSON, te same ustawienia i permutacje dla różnych batchy, rozgrzewkę i powtórzenia, medianę/IQR, czas do progu, brak czasu przy nieosiągniętym progu i wybór modelu bez korzystania z testu. Przeszły także uruchomienia eksperymentu z JSON na sequential, OpenMP, MPI i CUDA.
