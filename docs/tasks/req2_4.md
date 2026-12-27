# Wymóg 2.4 — badanie wpływu rozmiaru batcha (O2)

## Zakres

Uruchamiać jawną listę rozmiarów batcha na tej samej konfiguracji danych, seedzie, podziale i backendzie. Dla każdej wartości raportować stratę, validation accuracy, czas epoki, czas do zadanego progu jakości oraz medianę/rozrzut z co najmniej pięciu niezależnych pomiarów po rozgrzewce. Zachować surowe CSV i skrypt/komendę reprodukcji.

## Granice

Nie dobierać batch size na test set, nie zmieniać innych parametrów pomiędzy punktami i nie mieszać czasu rdzenia z pełnym czasem. Badanie nie dodaje asynchronicznego SGD ani innego optymalizatora.

## Kryteria akceptacji

- Lista batch size jest walidowana (dodatnie, bez duplikatów) i działa przez CLI/konfigurację JSON.
- Każdy run jest identyfikowalny przez seed, backend i pełną konfigurację.
- Raport pokazuje jakość razem z czasem; wyniki nieporównywalne z powodu różnego globalnego batcha są jawnie oznaczone.
- Wyniki końcowe z MPI i CUDA zbierane są na tej samej maszynie pomiarowej; MPI opisany jako lokalny.

## Sign-off — testy

Dodać testy walidacji listy, eksportu CSV, zachowania pozostałych parametrów między runami, agregacji mediany/rozrzutu i pomiaru czasu do progu. Dodać mały test integracyjny wielu batch size z fake adapterem, a końcowy smoke test na każdym dostępnym backendzie.

## Raport

Po eksperymentach uzupełnić `docs/report/req2_4.md` metodą, tabelą surowych wyników lub odnośnikiem do CSV, wykresami, analizą jakości/czasu i ograniczeniami środowiska.
