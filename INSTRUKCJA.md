# Projekt RAG z Bielikiem: instrukcja

Spis treści: 1. O projekcie · 2. Kod · 3. Uruchomienie · 4. Źródła · **5. $$$ Do zrobienia przez zespół**

---

## 1. O projekcie

**Cel.** System typu RAG odpowiadający na pytania o doświadczenia pacjentów na podstawie
opinii z PolEmo 2.0 (dziedzina *medycyna*). Dla każdego pytania wyszukuje 4 najbardziej pasujące opinie, a model językowy
**Bielik**, uruchomiony lokalnie w **LM Studio**, pisze na ich podstawie krótką odpowiedź z numerami fragmentów `[1]`..`[4]`
albo odpowiada "Nie wiem.", gdy we fragmentach nie ma odpowiedzi. Ani opinie, ani pytania nie opuszczają komputera.

**Co jest porównywane.**

* **baseline** - wyszukiwanie wielojęzycznym modelem MiniLM + Bielik,
* **rozszerzenie (MMLW - muszę mieć lepszą wiadomość)** - ten sam potok, ale polski model embeddingów,
* **klasyczne NLP (filtr po nastroju)** - przy pytaniach o skargi szukamy tylko w opiniach negatywnych według słownika wydźwięku,
* **trzy modele generujące** - Bielik 4.5B (główny), Bielik 1.5B (szybszy, słabszy) i Bielik 11B (największy, najlepsza jakość, najwolniejszy).

### Dane

* **Zbiór:** PolEmo 2.0 (Kocoń, Miłkowski, Zaśko-Zielińska, 2019), CC BY-NC-SA 4.0, tylko do celów dydaktycznych.
* **Dziedzina:** `medycyna`, **3272 dokumenty**: 1209 negatywnych, 961 pozytywnych, 789 neutralnych, 313 niejednoznacznych.
* Długość: mediana 108 słów, średnio 117, maks. 411. Jeden dokument = jeden fragment.
* Zawartość: opinie pacjentów z portali o lekarzach (często z nazwiskiem) i fragmenty tekstów prasowych (zwykle `neutralny`).
* PolEmo pochodzi sprzed 2020 r., więc pytanie o COVID-19 nie ma odpowiedzi w zbiorze.

### Modele

| rola | model | uwagi |
|---|---|---|
| generowanie (główny) | `bielik-4.5b-v3.0-instruct` (Q8_0, ok. 5 GB) | SpeakLeash, Apache 2.0, temperatura 0, maks. 300 tokenów |
| generowanie (porównanie) | `bielik-1.5b-v3.0-instruct` (Q8_0, ok. 2 GB) | szybszy, słabiej trzyma się poleceń |
| generowanie (porównanie) | `bielik-11b-v3.0-instruct` (Q4_K_M ok. 7 GB, Q8_0 ok. 12 GB) | największy Bielik; wolniejszy, wymaga 16 GB+ RAM |
| embeddingi baseline | `paraphrase-multilingual-MiniLM-L12-v2` | limit 256 tokenów, ucina ok. 20% fragmentów |
| embeddingi rozszerzenie | `sdadas/mmlw-retrieval-roberta-base` | 768 wymiarów, limit 512 tokenów, przedrostek `zapytanie: ` |

**Dlaczego Bielik:** lepsza polszczyzna niż Qwen2.5-1.5B z kodu startowego, pełna prywatność (lokalnie), brak opłat za tokeny,
API zgodne z OpenAI (`rag_start.utworz_czat("api", ...)` z adresem `http://localhost:1234/v1`).

**MMLW** ("muszę mieć lepszą wiadomość") to polskie modele embeddingów Sławomira Dadasa (OPI PIB). Powstały przez destylację wiedzy
(polska RoBERTa uczyła się na ok. 60 mln par zdań polsko-angielskich naśladować angielski model BGE), a wariant `retrieval` dostrojono
na polskiej wersji MS MARCO (pary pytanie - akapit). Dlatego pytania poprzedza się `zapytanie: ` (notatnik robi to sam), a dokumenty
koduje bez przedrostka. Baseline MiniLM był uczony na parafrazach, nie na parach pytanie-odpowiedź.

**Filtr po nastroju** (klasyczne NLP): dla pytań o skargi (`skarga=True`) szukamy tylko wśród opinii, które słownik wydźwięku
(`slownik_pl.py`, ok. 110 haseł, negacja w oknie 3 słów) uznaje za negatywne.

### Pytania

10 pytań głównych (ustalonych przed eksperymentami) i 4 odłożone (użyte raz, na końcu, dla baseline'u i najlepszego wariantu).
Typy: konkretne, ogólny obraz, porównanie, negacja, brak odpowiedzi w zbiorze. Pełna lista: tabela "Zestaw pytań" w notatniku.

### Ocena (kryteria ustalone przed ocenianiem)

| miara | skala | znaczenie |
|---|---|---|
| precision@4 (`p`) | 0/1 na fragment | 1 = fragment zawiera informację pomocną w odpowiedzi; 0 = tylko tematycznie zbliżony. Tylko pytania z odpowiedzią w zbiorze |
| wierność | 0/1/2 | 2 = każde zdanie wynika z cytowanego fragmentu; 1 = częściowo dopowiada; 0 = zmyśla lub przekręca |
| trafność | 0/1/2 | 2 = odpowiada na pytanie i ujmuje istotne informacje; 1 = częściowo; 0 = nie |
| pytanie bez odpowiedzi | | poprawne "Nie wiem." = 2 i 2; odpowiedź merytoryczna = wierność wg fragmentów, trafność 0 |

`p` jest wspólne dla wszystkich modeli (te same fragmenty), wierność i trafność ocenia się osobno dla każdego modelu.
Oceny są w komórkach `OCENY_P` i `OCENY_WT` (jeden wiersz = jedna ocena, kolumna `uwaga` = co nie zgadza się z fragmentami).

### Wyniki (z zapisanych odpowiedzi)

| wariant | model | precision@4 | wierność | trafność | czas [s] |
|---|---|---|---|---|---|
| baseline | 1.5b | 0.88 | 0.90 | 1.00 | 3.5 |
| baseline | 4.5b | 0.88 | 1.30 | 1.70 | 10.6 |
| baseline | 11b | 0.88 | 1.70 | 2.00 | 22.1 |
| mmlw | 1.5b | 0.88 | 1.40 | 1.30 | 4.3 |
| mmlw | 4.5b | 0.88 | 1.40 | 1.90 | 10.6 |
| mmlw | 11b | 0.88 | 1.60 | 2.00 | 27.2 |
| filtr_nastroju | 1.5b | 0.88 | 1.00 | 0.90 | 4.2 |
| filtr_nastroju | 4.5b | 0.88 | 1.10 | 1.70 | 9.8 |
| filtr_nastroju | 11b | 0.88 | 1.60 | 2.00 | 21.6 |
| baseline_odlozone | 1.5b | 0.42 | 0.75 | 0.50 | 4.3 |
| baseline_odlozone | 4.5b | 0.42 | 1.50 | 1.25 | 8.8 |
| baseline_odlozone | 11b | 0.42 | 1.50 | 1.75 | 22.1 |
| mmlw_odlozone | 1.5b | 0.50 | 1.25 | 1.00 | 5.2 |
| mmlw_odlozone | 4.5b | 0.50 | 1.25 | 1.50 | 7.9 |
| mmlw_odlozone | 11b | 0.50 | 1.75 | 1.75 | 24.9 |

Najlepszy wariant wyszukiwania: `mmlw` (wybrany na 10 pytaniach głównych). Najlepszy model generujący: Bielik 11B (najwyższa wierność
i trafność, "Nie wiem." na 6/6 pytań bez odpowiedzi), ale ok. 2,5 raza wolniejszy od 4.5B. Bielik 1.5B prawie nigdy nie mówi "nie wiem"
i w jednym przypadku zmyśla dane.

---

## 2. Kod

### Pliki w folderze

| plik | co to |
|---|---|
| `NLP_p02_nazwisko1_nazwisko2.ipynb` | **notatnik projektu** (wersja uproszczona, do oddania) |
| `NLP_p01_nazwisko1_nazwisko2.ipynb` | poprzednia, pełna wersja z długimi komentarzami (tylko do wglądu) |
| `rag_start.py` | kod startowy z zajęć |
| `slownik_pl.py` | słownik wydźwięku (filtr po nastroju) |
| `polemo.csv` | PolEmo 2.0 z lematami i częściami mowy |
| `requirements.txt` | pakiety Pythona |
| `wyniki/` | zapisane odpowiedzi modeli, np. `baseline_4.5b.csv` |
| `INSTRUKCJA.md` | ten plik |
| `NAUKA_prezentacja.md` | materiał do nauki: opis projektu, podział pracy, wyniki, pytania na obronę |

Wszystkie pliki należy trzymać w **jednym folderze**, bo notatnik importuje `rag_start.py` i czyta `polemo.csv` z folderu, w którym je znajdzie.
Podfoldery `cache/` (embeddingi) i `wyniki/` notatnik tworzy sam.

### Struktura notatnika `NLP_p02_nazwisko1_nazwisko2.ipynb`

Każdy wynik jest wyświetlany jako tabela z tytułem, więc notatnik można wydrukować bez dodatkowej obróbki.

| etap | co robi | najważniejsze tabele |
|---|---|---|
| 0 | importy, wyszukanie folderu projektu, konfiguracja, połączenie z LM Studio | "Konfiguracja" |
| 1 | wybór modelu i przewidywania | "Tabela przewidywań" |
| 2 | wczytanie `polemo.csv` (dziedzina medycyna), przegląd próbki | "Dane", "Próbka 6 dokumentów" |
| 3 | indeks MiniLM, funkcje potoku RAG, test na jednym pytaniu | "Indeks baseline'u", "Test baseline'u" |
| 4 | zestaw pytań, oceny ręczne, odpowiedzi i wyniki baseline'u | "Zestaw pytań", "baseline: odpowiedzi", "Wyniki baseline'u" |
| 5 | rozszerzenie MMLW | "Porównanie indeksów", "Baseline vs MMLW" |
| 5b | filtr po nastroju | "Macierz pomyłek słownika", "Jakość słownika", "Wszystkie warianty" |
| 6 | pytania odłożone, porównanie 1.5B, 4.5B i 11B, analiza błędów, wnioski | "Pytania odłożone", "Porównanie modeli", "Najsłabsze odpowiedzi" |

### Potok RAG

1. `wyszukaj(pytanie, k=4)` - 4 najbliższe fragmenty (iloczyn skalarny znormalizowanych wektorów = kosinus).
2. `zbuduj_kontekst(idx)` - fragmenty ponumerowane `[1]`..`[4]` (maks. 1000 znaków każdy).
3. Prompt systemowy: tylko na podstawie fragmentów, numer fragmentu po każdym stwierdzeniu, "Nie wiem." gdy brak odpowiedzi.
4. `rag(pytanie)` - odpowiedź, użyte fragmenty, czas.
5. `sprawdz_cytowania` - miary automatyczne: czy są `[n]`, czy numery w zakresie 1..4, czy "nie wiem".


### Najważniejsze funkcje i zmienne

| nazwa | co to |
|---|---|
| `LMSTUDIO_URL`, `LMSTUDIO_MODEL` | adres serwera i wybrany model (domyślnie pierwszy z "bielik" w nazwie) |
| `UZYJ_ZAPISANYCH` | `True`: wczytaj odpowiedzi z `wyniki/`, `False`: wygeneruj od nowa |
| `K`, `N_TOKENOW` | liczba fragmentów (4) i maks. długość odpowiedzi (300 tokenów) |
| `wczytaj_polemo()` | wczytuje `polemo.csv` i sprawdza, czy plik jest poprawny |
| `wyszukaj`, `wyszukaj_pl`, `wyszukaj_filtr` | wyszukiwanie: MiniLM, MMLW, MiniLM z filtrem nastroju |
| `rag(pytanie)` | pełny potok: fragmenty → prompt → odpowiedź Bielika |
| `uruchom(pytania, ...)` | odpowiedzi dla zestawu pytań, zapis do `wyniki/` |
| `PYTANIA`, `PYTANIA_ODLOZONE` | 10 pytań głównych i 4 odłożone |
| `OCENY_P`, `OCENY_WT` | oceny ręczne: trafność fragmentów oraz wierność i trafność odpowiedzi |
| `pokaz_wyniki(wariant)` | tabela odpowiedzi z ocenami i tabela użytych fragmentów |
| `tabela(warianty)` | tabela miar: precision@4, wierność, trafność, czas, miary automatyczne |
| `tab(df, tytul)` | formatowanie tabel do wydruku |

### Zapis wyników

Odpowiedzi każdego wariantu trafiają do `wyniki/<wariant>_<rozmiar modelu>.csv`, np. `wyniki/baseline_4.5b.csv`
(kolumna `model` zawiera pełną nazwę modelu). Przy `UZYJ_ZAPISANYCH = True` notatnik wczytuje istniejący plik zamiast pytać
model ponownie, więc oceny dotyczą zawsze tych samych odpowiedzi. `UZYJ_ZAPISANYCH = False` generuje odpowiedzi od nowa
i nadpisuje plik. Porównanie modeli zapisuje się w dwóch plikach:
`wyniki/porownanie_modeli.csv` - **wszystkie dostępne dane**: jeden wiersz na odpowiedź (wariant, rozmiar, model, pytanie,
jego typ, odpowiedź, użyte fragmenty, czas, miary automatyczne, `p`, precision@4, wierność, trafność, uwagi) dla każdego modelu
z plikami w `wyniki/`; `wyniki/porownanie_modeli_podsumowanie.csv` - średnie miary dla każdej pary wariant | model. Bielika 1.5B wybiera się zmienną `LMSTUDIO_MODEL=bielik-1.5b-v3.0-instruct`, a 11B `LMSTUDIO_MODEL=bielik-11b-v3.0-instruct`
(identyfikator sprawdzić w `curl http://localhost:1234/v1/models`). Porównanie modeli bierze automatycznie każdy rozmiar,
który ma pliki w `wyniki/` (np. `*_1.5b.csv`, `*_4.5b.csv`, `*_11b.csv`); model bez ocen ręcznych ma w tabeli tylko miary automatyczne.

---

## 3. Uruchomienie

### Krok 1. LM Studio

1. Pobrać LM Studio ze strony <https://lmstudio.ai> (wersja dla macOS z Apple Silicon).
2. Przeciągnąć aplikację do folderu *Aplikacje* i uruchomić ją.

### Krok 2. Pobranie modelu Bielik

1. Otworzyć w LM Studio zakładkę **Discover** (ikona lupy).
2. Wpisać `Bielik` i wybrać model wydany przez **speakleash**.
3. Pobrać wariant odpowiedni do pamięci komputera:

| pamięć RAM | model | kwantyzacja | rozmiar pliku (ok.) | uwagi |
|---|---|---|---|---|
| od 8 GB (zalecane 16 GB) | **Bielik-4.5B-v3.0-Instruct** | Q8_0 | 5 GB | model z treści projektu; dobry kompromis jakość/szybkość, wariant **zaawansowany**; oceny w notatniku wystawiono dla obu modeli |
| podstawowy | Bielik-1.5B-v3.0-Instruct | Q8_0 | 2 GB | bardzo szybki, ale słabiej trzyma się poleceń (cytowania, "nie wiem") |
| od 16 GB (zalecane 24 GB+) | Bielik-11B-v3.0-Instruct | Q4_K_M (lub Q8_0) | 7 GB (12 GB) | największy model do porównania; odpowiedzi kilka razy wolniejsze niż 4.5B |

### Krok 3. Uruchomienie lokalnego serwera

1. Przejść w LM Studio do zakładki **Developer** (ikona `>_`; w starszych wersjach "Local Server").
2. Wybrać u góry pobranego Bielika (**Select a model to load**).
3. Ustawić w opcjach wczytywania *Context Length* na co najmniej **4096** (prompt z 4 fragmentami ma ok. 1500-2500 tokenów).
4. Zostawić domyślny port serwera **1234** (Developer → *Server Settings* → *Server Port*). Notatnik łączy się
   z `http://localhost:1234/v1`; inny adres ustawić zmienną `LMSTUDIO_URL` (patrz "Ustawienia").
5. Włączyć serwer przełącznikiem **Status: Running**.

Alternatywnie w Terminalu (narzędzie `lms` instaluje się razem z LM Studio):

```bash
lms server start
lms ls                       # lista pobranych modeli
lms load <nazwa-bielika>     # identyfikator z listy powyżej
```

Sprawdzić, czy serwer działa:

```bash
curl http://localhost:1234/v1/models
```

Na liście powinien pojawić się Bielik. Notatnik wybiera automatycznie pierwszy model z `bielik` w nazwie
(inny model wskazać zmienną `LMSTUDIO_MODEL`).

### Krok 4. Środowisko Pythona

1. Przejść w Terminalu do folderu projektu (np. wpisać `cd ` i przeciągnąć folder do okna Terminala):

   ```bash
   cd ~/BielikRAG          # ścieżka do folderu projektu
   python3 --version       # wymagany Python 3.11 lub 3.12
   ```

2. W razie braku Pythona 3.11/3.12 pobrać go z <https://www.python.org/downloads/>.
3. Utworzyć środowisko i zainstalować pakiety:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   python -m ipykernel install --user --name bielik-rag --display-name "Python 3 (bielik-rag)"
   ```

4. Na Macu sprawdzić, czy PyTorch widzi GPU (MPS):

   ```bash
   python -c "import torch; print('MPS:', torch.backends.mps.is_available())"
   ```

   Poprawny wynik to `MPS: True`.

### Krok 5. Uruchomienie notatnika

1. Aktywować środowisko (za każdym razem w nowym oknie Terminala) i uruchomić Jupytera:

   ```bash
   source .venv/bin/activate
   jupyter lab
   ```

2. Otworzyć w przeglądarce `NLP_p02_nazwisko1_nazwisko2.ipynb` i wybrać jądro **Python 3 (bielik-rag)**.
3. Uruchomić wszystko: **Run → Restart Kernel and Run All Cells**.
4. Zapisać notatnik z wynikami komórek.

Przy pierwszym uruchomieniu notatnik pobiera z Hugging Face dwa modele embeddingów
(`paraphrase-multilingual-MiniLM-L12-v2` i `sdadas/mmlw-retrieval-roberta-base`, razem ok. 1,5 GB, bez logowania).
Embeddingi bazy (3272 dokumenty) liczą się na MPS ok. 1-2 minuty i trafiają do `cache/`, więc kolejne uruchomienia są szybsze.

### Ustawienia (opcjonalne)

Zmienne środowiskowe ustawiać przed `jupyter lab`:

| zmienna | domyślnie | po co |
|---|---|---|
| `LMSTUDIO_URL` | `http://localhost:1234/v1` | inny port lub inny komputer w sieci, np. `export LMSTUDIO_URL=http://localhost:1235/v1` |
| `LMSTUDIO_MODEL` | (pusta: automatycznie) | wymuszenie konkretnego modelu, np. `export LMSTUDIO_MODEL=bielik-1.5b-v3.0-instruct` |

Klucz API nie jest potrzebny. `rag_start.utworz_czat("api")` wymaga zmiennej `LLM_API_KEY`, więc notatnik ustawia wartość
zastępczą `lm-studio`, której LM Studio nie sprawdza.

---

### Rozwiązywanie problemów

| objaw | co zrobić |
|---|---|
| `Brak połączenia z LM Studio` | włączyć serwer (krok 3); sprawdzić port: `curl http://localhost:1234/v1/models` |
| `W LM Studio nie ma modelu Bielik` | pobrać model (krok 2) albo ustawić `LMSTUDIO_MODEL` na identyfikator z `/v1/models` |
| `API 400 ... context length` | zwiększyć *Context Length* przy wczytywaniu modelu do 4096-8192 |
| `Read timed out` przy pierwszym pytaniu | uruchomić komórkę ponownie (pierwsze wywołanie wczytuje model) albo wczytać model ręcznie w LM Studio |
| bardzo wolne odpowiedzi, Mac "mieli" dyskiem | wybrać mniejszą kwantyzację lub Bielika 1.5B; zamknąć inne aplikacje |
| `MPS: False` | sprawdzić, czy Python jest w wersji arm64: `python -c "import platform; print(platform.machine())"` ma zwrócić `arm64` |
| błąd pobierania modeli z Hugging Face | sprawdzić połączenie z internetem; modele zapisują się w `~/.cache/huggingface` i nie pobierają się drugi raz |
| `Nie znaleziono polemo.csv ...` | notatnik szuka `polemo.csv` i `rag_start.py` w bieżącym folderze, folderach nadrzędnych i podfolderach; trzymać je razem z notatnikiem w jednym folderze |
| `ParserError: Expected 6 fields in line ...` / `Plik ... jest uszkodzony` | `polemo.csv` jest uszkodzony; sprawdzić `md5 polemo.csv` (oryginał: `4293782aaaf48de168e133ab706cce59`) i podmienić na plik z paczki projektu |
| `... brakuje kolumn ...` albo `wskaźnik Git LFS` | `polemo.csv` jest zmieniony (np. zapisany w Excelu) albo niepełny: wgrać oryginalny plik (ok. 16 MB) |
| `TqdmWarning: IProgress not found` | `pip install -r requirements.txt` (dochodzi `ipywidgets`), potem zrestartować Jupytera |
| `ModuleNotFoundError: rag_start` | uruchomić Jupytera z folderu projektu (wszystkie pliki w jednym folderze) |
| puste kolumny wierność/trafność w tabelach | brak ocen dla wczytanego modelu: dopisać je w `OCENY_WT` albo wrócić do Bielika 4.5B lub 1.5B |


---

## 4. Źródła i licencje

* PolEmo 2.0: Kocoń, Miłkowski, Zaśko-Zielińska (2019), CC BY-NC-SA 4.0, tylko do celów dydaktycznych.
* Bielik: SpeakLeash / ACK Cyfronet AGH, Apache 2.0 (<https://huggingface.co/speakleash>).
* `paraphrase-multilingual-MiniLM-L12-v2` (sentence-transformers): Apache 2.0.
* `sdadas/mmlw-retrieval-roberta-base` (MMLW, S. Dadas): Apache 2.0.
* LM Studio: <https://lmstudio.ai> (warunki użytkowania na stronie).

---

## 5. $$$ Do zrobienia przez zespół

Lista na koniec: wszystko, co zespół musi zrobić sam przed oddaniem. W notatniku te miejsca oznaczono `$$$` (w kolumnie `uwaga` tabel ocen albo w tekście).

| # | co zrobić | gdzie |
|---|---|---|
| 0 | Zmienić nazwę pliku notatnika i nagłówek: `Nazwisko1, Nazwisko2` → wasze nazwiska | nazwa pliku, pierwsza komórka |
| 1 | `baseline_odlozone` #101, fragment [1] (dok. 1501): czy to fragment o rejestracji telefonicznej (pacjentka umawiała się przez telefon, przy rejestracji nie powiedziano jej, że to tylko USG)? Jeśli nie, zmienić `p` na `[0, 0, 1, 0]` | komórka `OCENY_P` |
| 2 | `baseline_odlozone` #103, fragment [2] (dok. 1881): czy rejestrację kliniki (termin dopiero na marzec 2018) liczyć jako "personel"? Jeśli nie, zmienić `p` na `[0, 0, 0, 0]` | komórka `OCENY_P` |
| 3 | `mmlw_odlozone` #102, fragmenty [2] (dok. 1948, przepuklina kręgów) i [3] (dok. 3208, oddział rehabilitacji): we fragmentach nie pada słowo "ortopeda". Jeśli to nie ortopedzi, zmienić `p` na `[1, 0, 0, 0]` | komórka `OCENY_P` |
| 4 | Model 1.5b, `mmlw` #7: sprawdzić w `polemo.csv` pełny tekst dok. 12 (fragment [1], w kontekście ucięty na "3) Pani doktor nigdy nie"). Odpowiedź podaje trzeci powód "czas wizyty - zbyt krótki". Jeśli go nie ma w tekście, zostawić wierność 1 | komórka `OCENY_WT` |
| 5 | Każda osoba ocenia odpowiedzi osobno, potem porównać rozbieżności i wpisać uzgodnione oceny | `OCENY_P`, `OCENY_WT` |
| 6 | Przeczytać próbkę danych (etap 2) i potwierdzić albo poprawić "Wniosek z przeglądu" | etap 2 |
| 7 | Uruchomić notatnik z LM Studio i Bielikiem 4.5B: **Run → Restart Kernel and Run All Cells**, zapisać notatnik z wynikami | cały notatnik |
| 8 | Jeśli zmienicie oceny albo wygenerujecie odpowiedzi od nowa (`UZYJ_ZAPISANYCH = False`): poprawić liczby w komórkach z wnioskami, żeby zgadzały się z tabelami | komórki "Wniosek…" |
| 9 | **Bielik 11B:** oceny (`rozmiar` = `"11b"` w `OCENY_WT`) wystawiono po przeczytaniu `wyniki/*_11b.csv`; sprawdzić je razem jak pozostałe (pkt 5). Przy ponownym generowaniu 11B (`LMSTUDIO_MODEL=bielik-11b-v3.0-instruct`) ocenić odpowiedzi od nowa | `OCENY_WT`, etap 6 |
| 10 | Uzupełnić sekcję "Narzędzia AI": z jakich narzędzi korzystaliście i do czego | koniec notatnika |
