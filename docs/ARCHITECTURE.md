# Architektura projektu

## Cel

Zbudować porównywalną implementację binarnej regresji logistycznej mini-batch SGD: referencję sekwencyjną oraz warianty OpenMP, MPI i CUDA. Projekt bada koszt redukcji gradientu i czas dojścia do ustalonej validation accuracy. Temat naukowy o synchronizacji lub wpływie batch size pozostaje opcjonalny; dla zespołu dwuosobowego obowiązkowa jest analiza batch size.

## Wywiad i decyzje

Poniższe decyzje pochodzą z wywiadu z O1. Limit wywiadu wynosił 20 pytań.

| # | Decyzja | Ustalenie |
|---:|---|---|
| 1 | Język i technologie | C++, OpenMP, MPI, CUDA; sekwencyjna referencja C++. |
| 2 | Źródła danych | Generator obowiązkowy; wejście CSV opcjonalne. Warianty dostają te same przetworzone dane. |
| 3 | Podział danych | 70/15/15 train/validation/test, stratyfikowany i deterministyczny. |
| 4 | Skalowanie | Z-score; średnie i odchylenia dopasowane wyłącznie na train, potem zastosowane do validation/test. |
| 5 | Tasowanie | Trening tasowany co epokę z seedem, więc kolejność jest odtwarzalna. |
| 6 | Niepełny batch | Zachować mniejszy batch na końcu epoki. |
| 7 | Próg jakości | Validation accuracy; loss również raportować. Test nie służy do strojenia ani do zatrzymania treningu. |
| 8 | Zapis modelu | Zapisać model o najlepszej validation accuracy i model z ostatniej epoki. |
| 9 | Early stopping | Opcjonalny przełącznik CLI; patience konfigurowalne. |
| 10 | Dodatek dwuosobowy | Analiza wpływu rozmiaru batcha. |
| 11 | Parametry generatora | Liczba próbek, liczba cech, seed. |
| 12 | Generator etykiet | `y ~ Bernoulli(sigmoid(X·w_true))`, bez dodatkowego szumu. |
| 13 | Bias | Tak; trenowany razem z wagami. |
| 14 | Regularyzacja | Bez L2. |
| 15 | MPI | Rozdzielone partycje danych; lokalne gradienty z globalnego batcha łączy Allreduce. |
| 16 | CUDA | Przesyłać batch’e CPU→GPU; wagi pozostają na GPU. Transfer uwzględnić w pełnym czasie. |
| 17 | Badanie batch size | Jawna lista rozmiarów batcha. |
| 18 | Konfiguracja JSON | Osobny tryb wczytania pełnej konfiguracji; zapis i wczytanie konfiguracji to osobne operacje. Przy `--config` nie ma flag nadpisujących. |
| 19 | Artefakty | Model JSON; historia i pomiary CSV. |
| 20 | Sprzęt | MPI lokalnie i NVIDIA GPU na innym komputerze niż bieżący. Wyniki końcowe zostaną zebrane na tej samej maszynie pomiarowej. |

## Podział modułów

Docelowe moduły (nazwy plików są roboczym kontraktem; można je doprecyzować bez zmiany odpowiedzialności):

1. **Dane i kontrakt modelu** — macierz cech w układzie row-major, etykiety binarne, podziały train/validation/test, skalowanie, generator i opcjonalny adapter CSV. Moduł dostarcza niezmienny zbiór do backendów.
2. **Rdzeń matematyczny** — stabilna sigmoida, stabilna binarna cross-entropy, predykcja, gradient uśredniony po batchu, bias i aktualizacja SGD. To jest mały interfejs wspólny dla referencji i backendów.
3. **Adaptery obliczeniowe** — sekwencyjny, OpenMP, MPI i CUDA implementują ten sam krok batcha i zwracają porównywalny wynik. Nie aktualizują współdzielonych wag w trakcie sumowania przykładów.
4. **Przebieg treningu** — tasowanie, wycinanie batchy, walidacja, próg jakości i opcjonalny early stopping. Wspólna semantyka jest taka sama dla każdego adaptera.
5. **Konfiguracja i artefakty** — CLI lub pełny plik JSON przez JsonCpp, zapis modeli JSON, historii i pomiarów CSV.
6. **Eksperyment batch size** — uruchamia jawnie wskazane rozmiary batcha na tym samym podziale i seedzie; raportuje czas oraz jakość dla każdego wariantu.

Zamrożony interfejs danych znajduje się w `include/logreg/data.hpp`, a implementacja w `src/data.cpp`. Projekt używa C++17 i CMake; testy uruchamiają się przez CTest. `Dataset` posiada wektor `double` row-major i oddzielny wektor etykiet `uint8_t`; każdy obiekt posiada własną pamięć. Funkcje zgłaszają `std::invalid_argument` dla nieprawidłowego wejścia, `std::length_error` dla przepełnienia rozmiaru i `std::out_of_range` dla nieprawidłowego dostępu przez `feature()`.

Generator używa osobnych silników `std::mt19937_64` dla cech, ukrytych wag i etykiet; ich seedy są wyprowadzane z głównego seedu przez mieszanie bitowe. Split wykonuje osobne tasowanie indeksów każdej klasy, przydziela rekordy według 70/15/15 z największą resztą i wymusza co najmniej jeden rekord każdej klasy w każdym splicie. Wymaga więc co najmniej 3 rekordów każdej klasy; przy małych klasach proporcje mogą odchylić się od docelowych z powodu wymogu obecności obu klas. Z-score używa populacyjnego odchylenia standardowego z train; zerowe odchylenie daje skalę 1.

### Kontrakt kroku gradientowego

- Dla przykładów batcha `B`, logit `z = w·x + b`, prawdopodobieństwo `sigmoid(z)`.
- Strata BCE liczona stabilnie jako `softplus(z)` dla `y=0` oraz `softplus(-z)` dla `y=1`; `softplus(a)` przełącza postać obliczenia zależnie od znaku `a`.
- Gradient wag i biasu to średnia po przykładach: `(sigmoid(z)-y) * x` oraz `(sigmoid(z)-y)`.
- Dopiero po redukcji lokalnych gradientów następuje jedna aktualizacja wspólnych wag i biasu.
- Nie stosujemy L2 ani innych optymalizatorów. Rozmiar niepełnego batcha jest mianownikiem dla jego własnej średniej.
- Referencyjny typ akumulacji to `double`; backendy opisują odchylenia numeryczne wynikające z kolejności redukcji.

Referencyjny interfejs modelu jest w `include/logreg/model.hpp`: `compute_batch_gradient` nie mutuje modelu, `apply_sgd` zmienia go raz po redukcji, a `predict_label` klasyfikuje prawdopodobieństwo równe 0.5 jako klasę 1. `tests/fixtures/sgd_reference.hpp` udostępnia ręcznie obliczony batch do sprawdzania backendów.

Adapter OpenMP znajduje się w `include/logreg/openmp.hpp` i `src/OpenMP/openmp.cpp`. Każdy worker zapisuje do własnego `BatchGradient`; po regionie wartości są łączone w stałej kolejności identyfikatorów wątków i uśredniane przez globalny rozmiar batcha. Dopiero potem `train_batch_openmp` wykonuje wspólną aktualizację. Nie używa atomowych zapisów do wag. Walidacja indeksów/danych może zgłosić błąd przed regionem; niefinitywne cechy są oznaczane lokalnie i błąd zgłaszany po regionie, bez wyjątku wychodzącego z workera. Żądana liczba wątków jest dodatnia i ograniczana do liczby rekordów batcha.

Sterownik znajduje się w `include/logreg/training.hpp`, `include/logreg/config.hpp`, `src/training.cpp` i `src/config.cpp`, a CLI w `src/main.cpp`. Sequential i OpenMP wstrzykują `GradientComputer`. MPI i CUDA przekazują krok aktualizacji, walidację i odczyt modelu przez `TrainingSteps`. Wszystkie backendy korzystają z tej samej pętli epok, tasowania, wyboru checkpointu i early stoppingu. Trening przyjmuje wyłącznie train i validation. JSON odrzuca nieznane klucze i brak pól obowiązkowych, a nowe opcjonalne pola zachowują zgodność z konfiguracją 1.4. Tryb `--config FILE` nie pozwala na nadpisania. `--save-config FILE` zapisuje ustawienia z flag CLI i kończy.

Historia CSV zawiera wiersz na epokę z train/validation loss, validation accuracy, najlepszą dotąd validation accuracy i informacją o osiągnięciu progu. Pomiary CSV mają osobny wiersz na epokę oraz parametry runu. `core_seconds` mierzy obliczenie i redukcję gradientu na CPU lub zsynchronizowane kernele predykcji, gradientu i aktualizacji na CUDA. `full_epoch_seconds` obejmuje tasowanie, obliczenia, istotną komunikację i transfery, aktualizacje, walidację i odczyt checkpointów. Czas do jakości jest sumą pełnych czasów epok do pierwszego osiągnięcia progu. Generowanie, split i zapis artefaktów są częścią osobnego pomiaru czasu procesu.

### MPI

Proces wejściowy wczytuje/przygotowuje dane i rozdziela rekordy między procesy. Globalna permutacja epoki wynika z tego samego seeda i jest znana procesom; każdy proces wybiera z lokalnej partycji przykłady należące do bieżącego globalnego batcha. Lokalne sumy gradientów są łączone przez `MPI_Allreduce`, a skala końcowa używa globalnej liczby przykładów batcha. Walidacyjne liczniki/straty są łączone przed obliczeniem metryk. Wynik na tej maszynie opisujemy jako lokalny MPI, nie skalowanie klastra.

### CUDA

Parametry modelu pozostają na urządzeniu. Wariant przesyła bieżący batch z CPU przed obliczeniem predykcji, gradientu i aktualizacji. Historia/metryki wracają w zakresie potrzebnym do kontroli treningu. Pomiar rdzenia pomija transfer batcha; pomiar pełny obejmuje go i synchronizację GPU.

## Konfiguracja i artefakty

- Tryb CLI przyjmuje parametry bezpośrednio; osobny tryb `--config path.json` wczytuje kompletną konfigurację bez nadpisań flagami parametrów.
- Obsługiwane są osobne operacje zapisu i wczytania konfiguracji.
- Konfiguracja obejmuje co najmniej źródło danych, seed, wymiary generatora, parametry SGD, rozmiary batcha, liczbę epok, próg validation accuracy, early stopping/patience oraz backend.
- Analiza zespołowa przyjmuje listę rozmiarów batcha, np. jako lista CLI; konfiguracje eksperymentu mogą tę listę utrwalić w JSON.
- Zapis: najlepszy i ostatni model jako JSON; historia treningu i surowe pomiary jako CSV. Wyniki zawierają seed, backend, ustawienia, rozmiar danych, czasy rdzenia i pełne, validation accuracy i loss.
- CSV wejściowe używa formatu `x1,x2,...,xN,label` i wspólnego typu `Dataset`. Schemat i walidację opisuje [req 2.1](tasks/req2_1.md).

## Pomiar i weryfikacja

- Wszystkie warianty dostają identyczny podział, kolejność batchy, etykiety i ustawienia.
- Przed pomiarami porównać każdy backend z referencją, sprawdzić różnice gradientów i ustalić tolerancje.
- Czas rdzenia i pełny czas mierzyć osobno, z rozgrzewką i co najmniej pięcioma pomiarami; raportować medianę i rozrzut.
- Dla CPU/MPI zachować globalny rozmiar batcha i raportować przyspieszenie/efektywność. Lokalny MPI jest jawnie oznaczony.
- Dla CUDA uwzględnić transfery i synchronizację w pełnym czasie; różnice jakości nie mogą być pominięte.
- Test końcowy używany wyłącznie do końcowej oceny, po wyborze ustawień na validation.

## Kontrakty implementacyjne wymagające zamrożenia

O1 przygotowuje mały wspólny nagłówek/interfejs dla danych i kroku modelu na początku. Przed równoległą pracą O2 należy opublikować jego nazwy typów, kolejność danych, sygnaturę kroku gradientowego, typ numeryczny i format błędów w `docs/tasks/req1_1.md` oraz wspólnym nagłówku. O2 może implementować adaptery przeciw temu kontraktowi bez modyfikowania implementacji O1. Zmiany kontraktu po jego zamrożeniu wymagają wspólnej aktualizacji tasków i testów.

## Świadomie nieustalone szczegóły

Nie wybrane przez wywiad i do ustalenia w implementacji: wersja CUDA/MPI dostępna na maszynie pomiarowej, nazwa i schemat kolumn wejściowego CSV, tolerancje numeryczne oraz konkretne wartości progów/konfiguracji pomiarowych. Ustalenia trzeba zapisać przed użyciem w eksperymentach, bez zmieniania semantyki powyżej.
