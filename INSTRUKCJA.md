# Projekt RAG z Bielikiem: instrukcja uruchomienia

System odpowiada na pytania na podstawie opinii z `polemo.csv` (dziedzina _medycyna_). Fragmenty wyszukuje model
embeddingów, a odpowiedź generuje **Bielik** uruchomiony lokalnie w **LM Studio**.

## Zawartość folderu

| plik                                | co to                                                                                      |
| ----------------------------------- | ------------------------------------------------------------------------------------------ |
| `NLP_p01_nazwisko1_nazwisko2.ipynb` | **notatnik projektu** (etapy 0-6 z treści projektu, rozszerzenie MMLW i filtr po nastroju) |
| `rag_start.py`                      | kod startowy z zajęć                                                                       |
| `slownik_pl.py`                     | słownik wydźwięku (filtr po nastroju)                                                      |
| `polemo.csv`                        | PolEmo 2.0 z lematami i częściami mowy                                                     |
| `requirements.txt`                  | pakiety Pythona                                                                            |
| `wyniki/`                           | zapisane odpowiedzi modelu, np. `baseline_4.5b.csv` (patrz "Zapis wyników")                |
| `INSTRUKCJA.md`                     | ten plik                                                                                   |

Wszystkie pliki trzymać w **jednym folderze**, bo notatnik importuje `rag_start.py` i czyta `polemo.csv` z bieżącego katalogu.
Podfoldery `cache/` (zapisane embeddingi) i `wyniki/` (odpowiedzi w CSV) notatnik tworzy sam, jeśli ich nie ma.

---

## Krok 1. LM Studio

1. Pobrać LM Studio ze strony <https://lmstudio.ai> (wersja dla macOS z Apple Silicon).
2. Przeciągnąć aplikację do folderu _Aplikacje_ i uruchomić ją.

## Krok 2. Pobranie modelu Bielik

1. Otworzyć w LM Studio zakładkę **Discover** (ikona lupy).
2. Wpisać `Bielik` i wybrać model wydany przez **speakleash**.
3. Pobrać wariant odpowiedni do pamięci komputera:

| pamięć RAM               | model                         | kwantyzacja | rozmiar pliku (ok.) | uwagi                                                                                                                           |
| ------------------------ | ----------------------------- | ----------- | ------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| od 8 GB (zalecane 16 GB) | **Bielik-4.5B-v3.0-Instruct** | Q8_0        | 5 GB                | model z treści projektu; dobry kompromis jakość/szybkość, wariant **zaawansowany**; oceny w notatniku wystawiono dla obu modeli |
| podstawowy               | Bielik-1.5B-v3.0-Instruct     | Q8_0        | 2 GB                | bardzo szybki, ale słabiej trzyma się poleceń (cytowania, "nie wiem")                                                           |

## Krok 3. Uruchomienie lokalnego serwera

1. Przejść w LM Studio do zakładki **Developer** (ikona `>_`; w starszych wersjach "Local Server").
2. Wybrać u góry pobranego Bielika (**Select a model to load**).
3. Ustawić w opcjach wczytywania _Context Length_ na co najmniej **4096** (prompt z 4 fragmentami ma ok. 1500-2500 tokenów).
4. Zostawić domyślny port serwera **1234** (Developer → _Server Settings_ → _Server Port_). Notatnik łączy się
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

## Krok 4. Środowisko Pythona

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

## Krok 5. Uruchomienie notatnika

1. Aktywować środowisko (za każdym razem w nowym oknie Terminala) i uruchomić Jupytera:

   ```bash
   source .venv/bin/activate
   jupyter lab
   ```

2. Otworzyć w przeglądarce `NLP_p01_nazwisko1_nazwisko2.ipynb` i wybrać jądro **Python 3 (bielik-rag)**.
3. Uruchomić wszystko: **Run → Restart Kernel and Run All Cells**.
4. Zapisać notatnik z wynikami komórek.

Przy pierwszym uruchomieniu notatnik pobiera z Hugging Face dwa modele embeddingów
(`paraphrase-multilingual-MiniLM-L12-v2` i `sdadas/mmlw-retrieval-roberta-base`, razem ok. 1,5 GB, bez logowania).
Embeddingi bazy (3272 dokumenty) liczą się na MPS ok. 1-2 minuty i trafiają do `cache/`, więc kolejne uruchomienia są szybsze.

### Model MMLW (rozszerzenie z etapu 5)

MMLW ("muszę mieć lepszą wiadomość") to rodzina polskich modeli embeddingów autorstwa Sławomira Dadasa (OPI PIB).
Model zamienia tekst na wektor liczb tak, aby teksty o podobnym znaczeniu miały podobne wektory. Powstał przez destylację wiedzy
(polska RoBERTa uczyła się na ok. 60 mln par zdań polsko-angielskich naśladować angielski model BGE), a wariant `retrieval`
dodatkowo dostrojono na polskiej wersji zbioru MS MARCO (pary pytanie - akapit z odpowiedzią). Dlatego pytania trzeba poprzedzać
przedrostkiem `zapytanie: ` (notatnik robi to sam). Licencja Apache 2.0. W projekcie MMLW zastępuje baseline'owy MiniLM tylko
w wyszukiwaniu; prompt i model generujący zostają bez zmian.

### Zapis wyników

Odpowiedzi każdego wariantu trafiają do `wyniki/<wariant>_<rozmiar modelu>.csv`, gdzie rozmiar to liczba parametrów odczytana
z nazwy modelu w LM Studio, np.:

- `wyniki/baseline_4.5b.csv`, `wyniki/mmlw_4.5b.csv` - odpowiedzi Bielika 4.5B,
- `wyniki/baseline_1.5b.csv` - odpowiedzi Bielika 1.5B (po wybraniu `LMSTUDIO_MODEL=bielik-1.5b-v3.0-instruct`).

Każdy plik zawiera kolumnę `model` z pełną nazwą modelu. Przy `UZYJ_ZAPISANYCH = True` (komórka konfiguracji) notatnik wczytuje
istniejący plik dla wybranego modelu zamiast generować odpowiedzi ponownie, więc oceny ręczne dotyczą zawsze tych samych odpowiedzi.
Aby wygenerować odpowiedzi od nowa, ustawić `UZYJ_ZAPISANYCH = False` (plik dla tego modelu zostanie nadpisany).
Oceny w notatniku (`OCENY_MODELE`) wystawiono dla modeli 4.5B i 1.5B. Sekcja "Porównanie modeli generujących" liczy tabelę obu modeli
z zapisanych plików i zapisuje ją w `wyniki/porownanie_modeli.csv`. Dla innego modelu notatnik wypisze ostrzeżenie i oceny trzeba wystawić od nowa.

### Ustawienia (opcjonalne)

Zmienne środowiskowe ustawiać przed `jupyter lab`:

| zmienna          | domyślnie                  | po co                                                                                   |
| ---------------- | -------------------------- | --------------------------------------------------------------------------------------- |
| `LMSTUDIO_URL`   | `http://localhost:1234/v1` | inny port lub inny komputer w sieci, np. `export LMSTUDIO_URL=http://localhost:1235/v1` |
| `LMSTUDIO_MODEL` | (pusta: automatycznie)     | wymuszenie konkretnego modelu, np. `export LMSTUDIO_MODEL=bielik-1.5b-v3.0-instruct`    |

Klucz API nie jest potrzebny. `rag_start.utworz_czat("api")` wymaga zmiennej `LLM_API_KEY`, więc notatnik ustawia wartość
zastępczą `lm-studio`, której LM Studio nie sprawdza.

---

## Rozwiązywanie problemów

| objaw                                        | co zrobić                                                                                                              |
| -------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `Brak połączenia z LM Studio`                | włączyć serwer (krok 3); sprawdzić port: `curl http://localhost:1234/v1/models`                                        |
| `W LM Studio nie ma modelu Bielik`           | pobrać model (krok 2) albo ustawić `LMSTUDIO_MODEL` na identyfikator z `/v1/models`                                    |
| `API 400 ... context length`                 | zwiększyć _Context Length_ przy wczytywaniu modelu do 4096-8192                                                        |
| `Read timed out` przy pierwszym pytaniu      | uruchomić komórkę ponownie (pierwsze wywołanie wczytuje model) albo wczytać model ręcznie w LM Studio                  |
| bardzo wolne odpowiedzi, Mac "mieli" dyskiem | wybrać mniejszą kwantyzację lub Bielika 1.5B; zamknąć inne aplikacje                                                   |
| `MPS: False`                                 | sprawdzić, czy Python jest w wersji arm64: `python -c "import platform; print(platform.machine())"` ma zwrócić `arm64` |
| błąd pobierania modeli z Hugging Face        | sprawdzić połączenie z internetem; modele zapisują się w `~/.cache/huggingface` i nie pobierają się drugi raz          |
| `ModuleNotFoundError: rag_start`             | uruchomić Jupytera z folderu projektu (wszystkie pliki w jednym folderze)                                              |
| ostrzeżenie "brak ocen dla modelu …"         | wystawić oceny (`WT[...]`) dla odpowiedzi wybranego modelu albo wrócić do Bielika 4.5B lub 1.5B                        |

## Źródła i licencje

- PolEmo 2.0: Kocoń, Miłkowski, Zaśko-Zielińska (2019), CC BY-NC-SA 4.0, tylko do celów dydaktycznych.
- Bielik: SpeakLeash / ACK Cyfronet AGH, Apache 2.0 (<https://huggingface.co/speakleash>).
- `paraphrase-multilingual-MiniLM-L12-v2` (sentence-transformers): Apache 2.0.
- `sdadas/mmlw-retrieval-roberta-base` (MMLW, S. Dadas): Apache 2.0.
- LM Studio: <https://lmstudio.ai> (warunki użytkowania na stronie).
