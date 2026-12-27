# Wymóg 1.2 — stabilny krok SGD i referencja sekwencyjna (O1)

## Zakres

Zaimplementować stabilną sigmoidę, binarną cross-entropy i sekwencyjny krok mini-batch SGD dla wag oraz trenowalnego biasu, bez L2. Gradient ma być średnią po przykładach aktualnego batcha. Referencja służy za oracle dla OpenMP/MPI/CUDA.

## Granice

Korzystać z zamrożonego kontraktu req1_1. Nie implementować argumentów CLI, loadera ani innych backendów. Jedna aktualizacja wag następuje po zsumowaniu gradientów całego batcha.

## Zamrożony interfejs

- Nagłówek: `include/logreg/model.hpp`; implementacja: `src/model.cpp`.
- `Model` przechowuje wektor wag i oddzielny bias.
- `compute_batch_gradient(dataset, indices, model)` zwraca średnią stratę, średnie gradienty wag/biasu i rozmiar batcha; nie zmienia modelu.
- `apply_sgd(model, gradient, learning_rate)` wykonuje jedną wspólną aktualizację po redukcji.
- `predict_probability` zwraca prawdopodobieństwo, a `predict_label` stosuje próg `p >= 0.5`.
- Funkcje `sigmoid(logit)` i `binary_cross_entropy_from_logit(logit, label)` są współdzielonymi helperami semantycznymi. Nie ma terminu L2.
- Wspólny fixture dla implementacji backendów: `tests/fixtures/sgd_reference.hpp`.

## Kryteria akceptacji

- Sigmoida i BCE zachowują wartości skończone dla dużych dodatnich/ujemnych logitów.
- Gradient wag i biasu zgadza się z centralnymi różnicami skończonymi na małym zbiorze.
- Wynik batcha równy ręcznemu obliczeniu; niepełny batch jest uśredniany przez własny rozmiar.
- Funkcje predykcji zwracają prawdopodobieństwo i klasę według progu 0.5; moduł nie zarządza podziałami train/validation/test.
- Niepoprawny lub pusty batch, niezgodny wymiar modelu, indeks poza zakresem i niedodatni learning rate są odrzucane.

## Sign-off — testy

Testy sigmoidy/BCE w skrajnych zakresach, finite-difference gradientu, ręcznego batcha, biasu, batcha jednoelementowego i niepełnego oraz brak L2. Mały fixture jest wspólnym przypadkiem odniesienia backendów.

## Raport

Po implementacji uzupełnić `docs/report/req1_2.md` opisem wzorów, stabilizacji i wyniku kontroli gradientu.
