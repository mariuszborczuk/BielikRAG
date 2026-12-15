# Projekt RAG z Bielikiem: materiał do nauki i prezentacji

Zespół: **Osoba 1 (Nazwisko1)**, **Osoba 2 (Nazwisko2)** · Przetwarzanie języka naturalnego, 2026

---

## 1. Projekt w 30 sekund

Zbudowaliśmy system RAG, który odpowiada na pytania o doświadczenia pacjentów na podstawie opinii z PolEmo 2.0
(dziedzina *medycyna*, 3272 dokumenty). Dla pytania wyszukujemy 4 najbardziej pasujące opinie, a lokalny model **Bielik**
(LM Studio) pisze na ich podstawie krótką odpowiedź z numerami fragmentów albo mówi "Nie wiem.".
Porównaliśmy baseline (MiniLM) z polskim modelem embeddingów **MMLW** i z **filtrem po nastroju** (słownik wydźwięku),
a także trzy modele generujące: **Bielik 1.5B**, **Bielik 4.5B** i **Bielik 11B**. Najlepszy wariant wyszukiwania: **MMLW**; najlepszy model: **Bielik 11B** (najwyższa jakość), a **4.5B** to kompromis jakość/czas.

---

## 2. Wytyczne projektu i jak je spełniliśmy

| wymaganie z wytycznych | co zrobiliśmy | gdzie w notatniku |
|---|---|---|
| Etap 0: środowisko | Python + LM Studio (API zgodne z OpenAI, `localhost:1234`), embeddingi na GPU Maca (MPS) | etap 0 |
| Etap 1: wybór modelu + tabela przewidywań **przed** eksperymentami | Bielik 4.5B; przewidywania: jakość, czas, koszt, prywatność, powtarzalność | etap 1, tabela przewidywań |
| Etap 2: wybór danych i przegląd próbki | PolEmo 2.0, medycyna; przegląd 6 losowych dokumentów | etap 2 |
| Etap 3: baseline z kodu startowego | `paraphrase-multilingual-MiniLM-L12-v2`, k=4, funkcje `wyszukaj`, `zbuduj_kontekst`, `rag`, `cytowania` | etap 3 |
| Etap 4: zestaw pytań ustalony z góry, pytania odłożone, kryteria oceny | 10 pytań głównych (2 bez odpowiedzi) + 4 odłożone; precision@4, wierność, trafność | etap 4 |
| Etap 5: jedno rozszerzenie, hipoteza **przed** uruchomieniem | zmiana tylko modelu embeddingów na MMLW | etap 5 |
| Ocena maksymalna: klasyczne NLP | wariant A: filtr po nastroju (słownik z `slownik_pl.py`, obsługa negacji) | etap 5b |
| Etap 6: pytania odłożone, analiza błędów, wnioski | odłożone tylko dla baseline'u i najlepszego wariantu; 3 najsłabsze odpowiedzi z diagnozą | etap 6 |
| Porównanie przewidywań z wynikami | tabela "przewidywanie / co wyszło" | etap 6 |
| Ograniczenia wdrożenia | halucynacje, prompt injection, RODO, skala, reprezentatywność | etap 6 |
| Jawność użycia narzędzi AI | sekcja "Narzędzia AI" | koniec notatnika |
| Licencje i źródła | PolEmo CC BY-NC-SA 4.0, Bielik i modele embeddingów Apache 2.0 | koniec notatnika |

---

## 3. Podział pracy

| obszar | Osoba 1 (Nazwisko1) | Osoba 2 (Nazwisko2) |
|---|---|---|
| środowisko | instalacja Pythona, `requirements.txt`, embeddingi na MPS | LM Studio, pobranie Bielika 1.5B, 4.5B i 11B, połączenie z API |
| dane | wybór dziedziny, przegląd próbki, statystyki danych | - |
| wyszukiwanie | indeks MiniLM, funkcja `wyszukaj`, cache embeddingów | - |
| generowanie | - | prompt systemowy, `zbuduj_kontekst`, `rag`, test cytowań |
| rozszerzenie MMLW | wybór modelu, hipoteza, porównanie fragmentów | uruchomienie odpowiedzi dla MMLW |
| filtr po nastroju | ocena słownika (macierz pomyłek, czułość), funkcja filtra | uruchomienie odpowiedzi z filtrem |
| porównanie 1.5B / 4.5B / 11B | - | wygenerowanie odpowiedzi trzech modeli, tabela porównania |
| **wspólnie** | ustalenie pytań i kryteriów oceny; **każda osoba oceniała osobno**, potem uzgodnienie rozbieżności; analiza błędów; wnioski | jw. |

**Jak to opowiedzieć:** Osoba 1 odpowiada za część "R" (*retrieval*: dane, embeddingi, MMLW, filtr), Osoba 2 za część "G"
(*generation*: Bielik, prompt, porównanie trzech modeli). Ocena i wnioski były wspólne, żeby ograniczyć subiektywność ocen ręcznych.

---

## 4. Rozwiązania i dlaczego je wybraliśmy

### Bielik w LM Studio (Osoba 2)

* **Polszczyzna:** Bielik (SpeakLeash, ACK Cyfronet AGH) jest trenowany głównie na polskich tekstach; Qwen2.5-1.5B z kodu startowego pisze słabiej po polsku.
* **Prywatność:** model działa lokalnie, opinie medyczne i pytania nie wychodzą z komputera.
* **Koszt:** 0 zł za zapytania; 4.5B w kwantyzacji Q8_0 zajmuje ok. 5 GB.
* **Integracja:** LM Studio wystawia API zgodne z OpenAI, więc wystarczyła ścieżka `utworz_czat("api", ...)` z kodu startowego.
* **Temperatura 0** - powtarzalne odpowiedzi.
* **Trzy rozmiary:** 1.5B (ok. 2 GB, najszybszy), 4.5B (ok. 5 GB, główny), 11B v3.0 (ok. 7-12 GB, największy) - sprawdzamy, ile jakości daje większy model i jakim kosztem czasu.

### Potok RAG

1. Jeden dokument = jeden fragment (opinie są krótkie: mediana 108 słów).
2. Embeddingi znormalizowane, więc iloczyn skalarny = podobieństwo kosinusowe.
3. Top-4 fragmenty ponumerowane `[1]`..`[4]` trafiają do promptu.
4. Prompt: tylko na podstawie fragmentów, numer po każdym stwierdzeniu, dokładnie "Nie wiem." gdy brak odpowiedzi, 2-4 zdania.
5. Miary automatyczne: czy są cytowania, czy numery mieszczą się w 1..4, czy model powiedział "nie wiem".

### MMLW (Osoba 1)

* `sdadas/mmlw-retrieval-roberta-base` (Sławomir Dadas, OPI PIB): polska RoBERTa uczona metodą **destylacji wiedzy** (naśladuje
  angielski model BGE na ok. 60 mln par zdań), potem dostrojona do wyszukiwania na polskim **MS MARCO** (pytanie - akapit).
* Pytania poprzedzamy przedrostkiem `zapytanie: `, dokumenty kodujemy bez niego.
* Limit 512 tokenów zamiast 256: MMLW ucina 0.5% tekstów, MiniLM 19.8%.
* MiniLM był uczony na parafrazach (podobne zdania), a nie na parach pytanie-odpowiedź - to był argument za hipotezą.

### Filtr po nastroju (Osoba 1)

* Embeddingi słabo odróżniają "polecam" od "nie polecam". Dla pytań o skargi szukamy tylko wśród opinii negatywnych wg słownika.
* Słownik: ok. 110 haseł z wagami -3..+3, negacja odwraca znak w oknie 3 słów.
* Jakość słownika: trafność 81.6% przy pokryciu 85.4%, ale czułość tylko 61.6% (przepuszcza 61.6% negatywnych opinii).

### Ocena

| miara | skala | znaczenie |
|---|---|---|
| precision@4 | 0/1 na fragment | czy fragment pomaga odpowiedzieć |
| wierność | 0-2 | czy każde zdanie wynika z cytowanego fragmentu |
| trafność | 0-2 | czy odpowiedź odpowiada na pytanie |

Pytanie bez odpowiedzi: poprawne "Nie wiem." = 2 i 2. Kryteria ustaliliśmy **przed** ocenianiem.

---

## 5. Wyniki, które trzeba znać na pamięć

| wariant | model | precision@4 | wierność | trafność | czas [s] |
|---|---|---|---|---|---|
| baseline | 1.5B | 0.88 | 0.90 | 1.00 | 3.5 |
| baseline | 4.5B | 0.88 | 1.30 | 1.70 | 10.6 |
| baseline | 11B | 0.88 | **1.70** | **2.00** | 22.1 |
| mmlw | 1.5B | 0.88 | 1.40 | 1.30 | 4.3 |
| mmlw | 4.5B | 0.88 | 1.40 | 1.90 | 10.6 |
| mmlw | 11B | 0.88 | 1.60 | **2.00** | 27.2 |
| filtr nastroju | 4.5B | 0.88 | 1.10 | 1.70 | 9.8 |
| filtr nastroju | 11B | 0.88 | 1.60 | **2.00** | 21.6 |
| odłożone: baseline | 4.5B | 0.42 | 1.50 | 1.25 | 8.8 |
| odłożone: mmlw | 4.5B | 0.50 | 1.25 | 1.50 | 7.9 |
| odłożone: mmlw | 11B | 0.50 | 1.75 | 1.75 | 24.9 |

**Najważniejsze wnioski:**

1. **MMLW:** hipoteza potwierdzona częściowo. Średnie precision@4 bez zmian (0.88), ale lepsze fragmenty w pytaniach konkretnych
   (#2: 1.00 wobec 0.75); na odłożonych 0.50 wobec 0.42 (MiniLM mylił ortopedę z ortodontą). Trafność 4.5B wzrosła 1.7 → 1.9.
2. **Filtr:** udział opinii negatywnych w top-4 wzrósł (#7, #8: 75% → 100%), ale precision@4 nie. Słownik oznacza jako negatywne
   pozytywne opinie ze słowami typu "kolejka" (dok. 699).
3. **1.5B vs większe modele:** 4.5B i 11B mówią "Nie wiem." na 6/6 pytań bez odpowiedzi, 1.5B na 1/6, a w pytaniu o COVID-19 **zmyśla statystyki
   z cytowaniem fragmentów**. 1.5B często przepisuje fragmenty: wysoka wierność, niska trafność. 1.5B jest 2-3 razy szybszy od 4.5B, a 11B 2,5 raza wolniejszy.
4. **11B:** najlepsza jakość we wszystkich wariantach (trafność 2.0, wierność 1.6-1.7), "Nie wiem." na 6/6 pytań bez odpowiedzi,
   rzadko myli numery fragmentów. Koszt: ok. 22-27 s na odpowiedź (2,5 raza dłużej niż 4.5B) i 7-12 GB pamięci.
   Słabości: czasem ucina odpowiedź limitem 300 tokenów i przesuwa pojedyncze `[n]`.
5. **Miary automatyczne mylą:** 1.5B ma 100% "z cytowaniem", bo stawia `[1]`..`[4]` przy przepisanych fragmentach; test numerów
   nie wykrywa przestawionych numerów. Dlatego ocena ręczna była konieczna.

**Najsłabsze odpowiedzi (analiza błędów):**

* 4.5B #5 (prywatnie vs NFZ): zmyślone "brak kolejek" - błąd **generowania** (wiedza ogólna modelu), częściowo wyszukiwania.
* 4.5B #3 (dentyści): wyszukiwanie idealne (p = 1.00), a model pominął informację - błąd **generowania**.
* 1.5B #9 (COVID-19): zmyślone statystyki - model zignorował polecenie "Nie wiem".

---

## 6. Ograniczenia (czego nie można wdrożyć)

* **Halucynacje** - nawet z promptem "tylko z fragmentów" model dopowiada; potrzebna automatyczna weryfikacja cytowań.
* **Prompt injection** - opinie piszą użytkownicy, a tekst opinii trafia do promptu.
* **Prywatność / RODO** - nazwiska lekarzy i dane zdrowotne; licencja PolEmo (NC) wyklucza użycie komercyjne.
* **Skala** - kilka-kilkanaście sekund na odpowiedź na jednym Macu.
* **Reprezentatywność** - RAG widzi 4 opinie z tysięcy, więc "najczęstsze skargi" to nie statystyka.
* **Mała próba** - 10 + 4 pytania; różnica jednego trafienia (0.03) nie jest dowodem.

---

## 7. Pytania, które mogą paść, i odpowiedzi

**Dlaczego k = 4?** Kompromis: więcej fragmentów to dłuższy prompt (kontekst 4096 tokenów, 4 fragmenty to ok. 1500-2500 tokenów)
i więcej szumu; mniej to ryzyko pominięcia odpowiedzi. Przyjęliśmy k = 4 w baselinie i nie zmienialiśmy go, żeby każde porównanie dotyczyło jednej zmiany.

**Dlaczego nie dzieliliście dokumentów na mniejsze fragmenty?** Opinie są krótkie (mediana 108 słów), a podział rozbijałby kontekst
jednej opinii. MiniLM ucina co piąty tekst - to jeden z argumentów za MMLW (limit 512).

**Po co pytania odłożone?** Żeby uniknąć dopasowania wariantu do zestawu testowego. Najlepszy wariant wybraliśmy na 10 pytaniach
głównych, a odłożone uruchomiliśmy raz, na końcu.

**Po co pytania bez odpowiedzi w zbiorze?** Sprawdzają, czy model umie odmówić. To pokazało największą różnicę między 4.5B a 1.5B.

**Czym różni się wierność od trafności?** Wierność: czy odpowiedź zgadza się z fragmentami. Trafność: czy odpowiada na pytanie.
Przepisanie fragmentu jest wierne, ale nietrafne.

**Dlaczego precision@4 jest wspólne dla obu modeli?** Oba modele dostały identyczne fragmenty (te same indeksy w plikach CSV),
a precision ocenia tylko wyszukiwanie.

**Jak ograniczyliście subiektywność ocen?** Kryteria spisane przed ocenianiem, każda osoba oceniała osobno, potem uzgodnienie;
przy każdej ocenie uwaga, co nie zgadza się z fragmentem.

**Czy wyniki są powtarzalne?** Temperatura 0; to samo pytanie zadane dwa razy daje identyczną odpowiedź. Odpowiedzi zapisujemy
w `wyniki/*.csv` i oceniamy zawsze te same.

**Po co trzy rozmiary modelu?** Żeby zobaczyć, czy jakość rośnie z rozmiarem i ile to kosztuje czasu i pamięci. Najmniejszy
model (1.5B) nie umie odmówić odpowiedzi, a to w RAG kluczowe; 11B sprawdza, czy po 4.5B jest jeszcze zysk.

**Co byście zrobili dalej?** Lepszy słownik lub klasyfikator nastroju zamiast słownika, wyszukiwanie hybrydowe (BM25 + embeddingi,
np. `polacz_rankingi` z kodu startowego), automatyczna weryfikacja cytowań, większy zestaw pytań.

**Dlaczego hipoteza dla MMLW się nie potwierdziła w pełni?** Na 8 pytaniach z odpowiedzią precision baseline'u było już wysokie (0.88),
więc było mało miejsca na poprawę; MMLW poprawił pytania konkretne, ale pogorszył #3 i #5.

---

## 8. Słowniczek

| pojęcie | znaczenie |
|---|---|
| RAG | *retrieval-augmented generation*: model odpowiada na podstawie wyszukanych fragmentów |
| embedding | wektor liczb opisujący znaczenie tekstu |
| podobieństwo kosinusowe | miara podobieństwa wektorów; dla wektorów znormalizowanych = iloczyn skalarny |
| destylacja wiedzy | mniejszy/inny model uczy się naśladować wyniki modelu-nauczyciela |
| kwantyzacja (Q8_0) | zapis wag modelu na 8 bitach - mniej pamięci, minimalna utrata jakości |
| halucynacja | treść wygenerowana przez model, której nie ma w źródłach |
| prompt injection | tekst w danych, który próbuje zmienić instrukcje modelu |
| precision@k | odsetek trafnych wśród k zwróconych fragmentów |
