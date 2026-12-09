# Projekt RAG z Bielikiem: instrukcja uruchomienia 

System odpowiada na pytania na podstawie opinii z `polemo.csv` (dziedzina *medycyna*). Fragmenty wyszukuje model
embeddingów, a odpowiedź generuje **Bielik** uruchomiony lokalnie w **LM Studio**.

## Zawartość folderu

| plik | co to |
|---|---|
| `NLP_p01_nazwisko1_nazwisko2.ipynb` | **notatnik projektu** (etapy 0-6 z treści projektu, rozszerzenie i filtr po nastroju) |
| `rag_start.py` | kod startowy z zajęć|
| `slownik_pl.py` | słownik wydźwięku (filtr po nastroju) |
| `polemo.csv` | PolEmo 2.0 z lematami i częściami mowy |
| `requirements.txt` | pakiety Pythona |
| `INSTRUKCJA.md` | ten plik |

Wszystkie pliki muszą leżeć w **jednym folderze**, bo notatnik importuje `rag_start.py` i czyta `polemo.csv` z bieżącego katalogu.
Notatnik sam utworzy podfoldery `cache/` (zapisane embeddingi) i `wyniki/` (odpowiedzi w CSV).

---

## Krok 1. LM Studio

1. Pobranie LM Studio ze strony <https://lmstudio.ai>.

## Krok 2. Pobranie modelu Bielik

W LM Studio otworzyć zakładkę **Discover** (ikona lupy), wpisać `Bielik` i wybrać model.

Który model pobrano:

| pamięć Ram | zalecany model | kwantyzacja | rozmiar pliku (ok.) | uwagi |
|---|---|---|---|---|
| 8 GB | **Bielik-4.5B-v3.0-Instruct** | Q8_0 | 5 GB | model z treści projektu; dobry kompromis jakość/szybkość, **Zaawansowany** |
| podstawowy | Bielik-1.5B-v3.0-Instruct | Q8_0 | 2 GB | bardzo szybki, ale słabiej trzyma się poleceń (cytowania, „nie wiem”) |

## Krok 3. Uruchomienie lokalnego serwera

1. W LM Studio przejść do zakładki **Developer** (ikona `>_`; w starszych wersjach „Local Server”).
2. Wybrać u góry pobranego Bielika (**Select a model to load**). W ustawieniach wczytywania ustawić
   *Context Length* na co najmniej **4096** (prompt z 4 fragmentami ma ok. 1500-2500 tokenów).
3. Włączyć serwer przełącznikiem **Status: Running** (adres domyślny: `http://localhost:1234`).

Alternatywnie w Terminalu (narzędzie `lms` instaluje się razem z LM Studio):

```bash
lms server start
lms ls         # lista pobranych modeli
lms load <nazwa-bielika>         # identyfikator z listy powyżej
```

Sprawdzenie, czy serwer działa:

```bash
curl http://localhost:1234/v1/models
```

Powinna się pokazać lista modeli z Bielikiem. Notatnik wybierze go automatycznie (pierwszy model z `bielik` w nazwie).

## Krok 4. Środowisko Pythona

W Terminalu przejść do folderu projektu (np. przeciągnąć folder do okna Terminala po wpisaniu `cd `):

```bash
cd ~/bielik_rag         #  ścieżka do folderu
python3 --version          # potrzebny Python 3.11 lub 3.12
```

Pobranie pythona 3.11/3.12 z <https://www.python.org/downloads/>.

Utworzenie środowiska i instalacja pakietów:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name bielik-rag --display-name "Python 3 (bielik-rag)"
```

Dla wersji Mac:
Kontrola, czy GPU Maca jest widoczne dla PyTorcha:

```bash
python -c "import torch; print('MPS:', torch.backends.mps.is_available())"
```

Powinno wypisać `MPS: True`.

## Krok 5. Uruchomienie notatnika

```bash
source .venv/bin/activate        # za każdym razem w nowym oknie Terminala
jupyter lab
```

W przeglądarce otworzyć `NLP_p01_nazwisko1_nazwisko2.ipynb`, wybrać jądro **Python 3 (bielik-rag)**
i uruchomić wszystko: **Run → Restart Kernel and Run All Cells**.

Przy pierwszym uruchomieniu notatnik pobierze z Hugging Face dwa modele embeddingów
(`paraphrase-multilingual-MiniLM-L12-v2` i `sdadas/mmlw-retrieval-roberta-base`, razem ok. 1,5 GB; bez logowania).
Embeddingi bazy (3272 dokumenty) liczą się na MPS w ok. 1-2 minuty i są zapisywane w `cache/`, więc kolejne uruchomienia są szybsze.
Całość (ok. 45 odpowiedzi Bielika) trwa zwykle 5-15 minut, zależnie od wybranego modelu.

### Ustawienia (opcjonalne)

Zmienne środowiskowe ustawiane przed `jupyter lab`:

| zmienna | domyślnie | po co |
|---|---|---|
| `LMSTUDIO_URL` | `http://localhost:1234/v1` | inny port lub inny komputer w sieci |
| `LMSTUDIO_MODEL` | (pusta: automatycznie) | wymuszanie konkretnego modelu, np. `export LMSTUDIO_MODEL=bielik-4.5b-v3.0-instruct` |
| `RAG_ATRAPA` | (wyłączona) | `export RAG_ATRAPA=1` - test kodu bez LM Studio (odpowiada atrapa; wyników nie oceniać) |

Klucz API nie jest potrzebny. `rag_start.utworz_czat("api")` wymaga zmiennej `LLM_API_KEY`, więc notatnik ustawia wartość
zastępczą `lm-studio`, której LM Studio nie sprawdza.
$$$do dodania
---

## Rozwiązywanie problemów

| objaw | co zrobić |
|---|---|
| `Brak połączenia z LM Studio` | włącz serwer (krok 3); sprawdź `curl http://localhost:1234/v1/models` |
| `W LM Studio nie ma modelu Bielik` | pobierz model (krok 2) albo ustaw `LMSTUDIO_MODEL` na identyfikator z `/v1/models` |
| `API 400 ... context length` | zwiększ *Context Length* przy wczytywaniu modelu do 4096-8192 |
| `Read timed out` przy pierwszym pytaniu | pierwsze wywołanie wczytuje model; uruchom komórkę ponownie albo wczytaj model ręcznie w LM Studio |
| bardzo wolne odpowiedzi, Mac dyskiem | model za duży na pamięć: wybierz mniejszą kwantyzację lub Bielik-4.5B; zamknij inne aplikacje |
| `MPS: False` | sprawdź, czy Python jest w wersji arm64: `python -c "import platform; print(platform.machine())"` ma dać `arm64` |
| błąd pobierania modeli z Hugging Face | sprawdź internet; modele zapisują się w `~/.cache/huggingface` i drugi raz się nie pobierają |
| `ModuleNotFoundError: rag_start` | uruchom Jupytera z folderu projektu (wszystkie pliki w jednym folderze) |

## Źródła i licencje

* PolEmo 2.0: Kocoń, Miłkowski, Zaśko-Zielińska (2019), CC BY-NC-SA 4.0, tylko do celów dydaktycznych.
* Bielik: SpeakLeash / ACK Cyfronet AGH, Apache 2.0 (<https://huggingface.co/speakleash>).
* `paraphrase-multilingual-MiniLM-L12-v2` (sentence-transformers), `sdadas/mmlw-retrieval-roberta-base`: Apache 2.0.
* LM Studio: <https://lmstudio.ai> (darmowe do użytku osobistego i edukacyjnego; warunki na stronie).
