# Req 2.1 — wejście CSV

Własny parser wczytuje liczbowy plik użytkownika z nagłówkiem `x1,x2,...,xN,label`. Cechy skończone trafiają do macierzy row-major typu `double`, a etykiety `0` i `1` do osobnego wektora `uint8_t`. Parser nie wymaga dodatkowej biblioteki i obsługuje format określony w specyfikacji wymogu. Diagnostyka wadliwych danych wskazuje plik, wiersz i kolumnę pola.

CLI i JSON wybierają generator lub CSV. Oba źródła przekazują ten sam typ `Dataset` do stratyfikowanego podziału 70/15/15 oraz skalowania dopasowanego wyłącznie na train. Te same funkcje przygotowują dane dla każdego backendu. Do podziału potrzeba co najmniej trzech rekordów każdej klasy.

Test `req2_1_csv_contract` porównuje wartości, kształt, przypisanie do podziałów i parametry skalowania z ręcznie zbudowanym zbiorem. Sprawdza też konfigurację oraz błędy dla pustego pliku, brakującego rekordu, niejednoznacznego nagłówka, wadliwych cech, etykiety, obu kierunków nierównej szerokości i wartości NaN/Inf.
