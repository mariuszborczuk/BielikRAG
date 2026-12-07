# Projekt RAG z Bielikiem: instrukcja uruchomienia na Mac mini M4 (LM Studio)

System odpowiada na pytania na podstawie opinii z `polemo.csv` (dziedzina *medycyna*). Fragmenty wyszukuje model
embeddingów liczony na GPU Maca (MPS), a odpowiedź generuje **Bielik** uruchomiony lokalnie w **LM Studio**.
Wszystko działa na Twoim komputerze: bez kluczy API i bez wysyłania danych na zewnątrz.

## Zawartość folderu

| plik | co to |
|---|---|
| `NLP_p01_nazwisko1_nazwisko2.ipynb` | **notatnik projektu** (etapy 0-6 z treści projektu, rozszerzenie i filtr po nastroju) |
| `rag_start.py` | kod startowy z zajęć (ładowanie danych, `utworz_czat`, funkcje pomocnicze), bez zmian |
| `slownik_pl.py` | słownik wydźwięku (filtr po nastroju) |
| `polemo.csv` | PolEmo 2.0 z lematami i częściami mowy |
| `requirements.txt` | pakiety Pythona |
| `INSTRUKCJA.md` | ten plik |

Wszystkie pliki muszą leżeć w **jednym folderze**, bo notatnik importuje `rag_start.py` i czyta `polemo.csv` z bieżącego katalogu.
Notatnik sam utworzy podfoldery `cache/` (zapisane embeddingi) i `wyniki/` (odpowiedzi w CSV).

---

## Krok 1. LM Studio

1. Pobierz LM Studio ze strony <https://lmstudio.ai> (wersja dla macOS, Apple Silicon), przeciągnij do *Aplikacje* i uruchom.
2. Przy pierwszym uruchomieniu możesz pominąć pobieranie proponowanego modelu.

## Krok 2. Pobranie modelu Bielik

W LM Studio otwórz zakładkę **Discover** (ikona lupy), wpisz `Bielik` i wybierz model wydany przez **speakleash**
(oficjalne repozytoria z końcówką `-GGUF`; na Macu można też wybrać wersję MLX, jeśli jest dostępna, zwykle jest nieco szybsza).

Który model wybrać na Mac mini M4:

| pamięć Maca | zalecany model | kwantyzacja | rozmiar pliku (ok.) | uwagi |
|---|---|---|---|---|
| 16 GB | **Bielik-4.5B-v3.0-Instruct** | Q8_0 | 5 GB | model z treści projektu; dobry kompromis jakość/szybkość, **polecany na start** |
| 16 GB | Bielik-11B-v3.0-Instruct (lub v2.6) | Q4_K_M | 7 GB | lepsza jakość odpowiedzi, wolniejszy; zamknij inne ciężkie aplikacje |
| 24-32 GB | Bielik-11B-v3.0-Instruct (lub v2.6) | Q6_K / Q8_0 | 9-12 GB | najlepsza jakość z tych wariantów |
| awaryjnie | Bielik-1.5B-v3.0-Instruct | Q8_0 | 2 GB | bardzo szybki, ale słabiej trzyma się poleceń (cytowania, „nie wiem”) |

Pamiętaj, że oprócz modelu w pamięci muszą zmieścić się system, przeglądarka i modele embeddingów (ok. 1-2 GB).
Pierwszy pomiar warto zrobić na 4.5B; 11B to naturalny „drugi model generujący”, jeśli zechcesz go porównać.

## Krok 3. Uruchomienie lokalnego serwera

1. W LM Studio przejdź do zakładki **Developer** (ikona `>_`; w starszych wersjach „Local Server”).
2. Wybierz u góry pobranego Bielika (**Select a model to load**). W ustawieniach wczytywania ustaw
   *Context Length* na co najmniej **4096** (prompt z 4 fragmentami ma ok. 1500-2500 tokenów).
3. Włącz serwer przełącznikiem **Status: Running** (adres domyślny: `http://localhost:1234`).

Alternatywnie w Terminalu (narzędzie `lms` instaluje się razem z LM Studio):

```bash
lms server start
lms ls                      # lista pobranych modeli
lms load <nazwa-bielika>    # np. identyfikator z listy powyżej
```

Sprawdzenie, czy serwer działa:

```bash
curl http://localhost:1234/v1/models
```

Powinna się pokazać lista modeli z Bielikiem. Notatnik wybierze go automatycznie (pierwszy model z `bielik` w nazwie).

## Krok 4. Środowisko Pythona

W Terminalu przejdź do folderu projektu (np. przeciągnij folder do okna Terminala po wpisaniu `cd `):

```bash
cd ~/Desktop/bielik_rag            # Twoja ścieżka do folderu
python3 --version                  # potrzebny Python 3.11 lub 3.12
```

Jeśli nie masz Pythona 3.11/3.12: zainstaluj go z <https://www.python.org/downloads/macos/> albo przez Homebrew
(`brew install python@3.12`, wtedy używaj polecenia `python3.12`).

Utworzenie środowiska i instalacja pakietów:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name bielik-rag --display-name "Python 3 (bielik-rag)"
```

Kontrola, czy GPU Maca jest widoczne dla PyTorcha:

```bash
python -c "import torch; print('MPS:', torch.backends.mps.is_available())"
```

Powinno wypisać `MPS: True`.

## Krok 5. Uruchomienie notatnika

```bash
source .venv/bin/activate          # za każdym razem w nowym oknie Terminala
jupyter lab
```

W przeglądarce otwórz `NLP_p01_nazwisko1_nazwisko2.ipynb`, wybierz jądro **Python 3 (bielik-rag)**
i uruchom wszystko: **Run → Restart Kernel and Run All Cells**.

Przy pierwszym uruchomieniu notatnik pobierze z Hugging Face dwa modele embeddingów
(`paraphrase-multilingual-MiniLM-L12-v2` i `sdadas/mmlw-retrieval-roberta-base`, razem ok. 1,5 GB; bez logowania).
Embeddingi bazy (3272 dokumenty) liczą się na MPS w ok. 1-2 minuty i są zapisywane w `cache/`, więc kolejne uruchomienia są szybsze.
Całość (ok. 45 odpowiedzi Bielika) trwa zwykle 5-15 minut, zależnie od wybranego modelu.

### Ustawienia (opcjonalne)

Zmienne środowiskowe ustawiane przed `jupyter lab`:

| zmienna | domyślnie | po co |
|---|---|---|
| `LMSTUDIO_URL` | `http://localhost:1234/v1` | inny port lub inny komputer w sieci |
| `LMSTUDIO_MODEL` | (pusta: automatycznie) | wymuszenie konkretnego modelu, np. `export LMSTUDIO_MODEL=bielik-11b-v3.0-instruct` |
| `RAG_ATRAPA` | (wyłączona) | `export RAG_ATRAPA=1` - test kodu bez LM Studio (odpowiada atrapa; wyników nie oceniać) |

Klucz API nie jest potrzebny. `rag_start.utworz_czat("api")` wymaga zmiennej `LLM_API_KEY`, więc notatnik ustawia wartość
zastępczą `lm-studio`, której LM Studio nie sprawdza.

---

## Praca nad projektem (co trzeba zrobić samodzielnie)

Notatnik wykonuje cały potok i liczy tabele, ale część wymagań to praca ręczna zespołu:

1. **Etap 1-2:** przeczytać i w razie potrzeby poprawić uzasadnienie wyboru i tabelę przewidywań (przed eksperymentami).
2. **Etap 4:** przeczytać odpowiedzi i fragmenty, wpisać oceny w słownikach `OCENY["baseline"][nr] = {"p": [...], "wiernosc": ..., "trafnosc": ...}`.
   Najpierw każda osoba osobno, potem uzgodnienie rozbieżności. Odpowiedzi są też zapisane w `wyniki/*.csv`.
3. **Etap 5 i filtr po nastroju:** wystawić oceny od nowa dla nowych wariantów (`OCENY["mmlw"]`, `OCENY["filtr_nastroju"]`).
4. **Pytania odłożone:** ustawić `NAJLEPSZY` na podstawie tabeli i ocenić odpowiedzi tylko raz.
5. **Etap 6:** diagnoza najsłabszych odpowiedzi, weryfikacja hipotez, uzupełnienie tabeli przewidywań, opis narzędzi AI.
6. Wypełnić pola oznaczone `>>> UZUPEŁNIĆ` i *do uzupełnienia*, zmienić nazwę pliku na własne nazwiska.
7. Na koniec: **Restart Kernel and Run All Cells**, zapisać notatnik z wynikami komórek. Oceny są w kodzie, więc tabele się odtworzą.
   Uwaga: odpowiedzi przy temperaturze 0 są zwykle powtarzalne, ale jeśli po ponownym uruchomieniu się zmienią, oceny trzeba sprawdzić.

## Rozwiązywanie problemów

| objaw | co zrobić |
|---|---|
| `Brak połączenia z LM Studio` | włącz serwer (krok 3); sprawdź `curl http://localhost:1234/v1/models` |
| `W LM Studio nie ma modelu Bielik` | pobierz model (krok 2) albo ustaw `LMSTUDIO_MODEL` na identyfikator z `/v1/models` |
| `API 400 ... context length` | zwiększ *Context Length* przy wczytywaniu modelu do 4096-8192 |
| `Read timed out` przy pierwszym pytaniu | pierwsze wywołanie wczytuje model; uruchom komórkę ponownie albo wczytaj model ręcznie w LM Studio |
| bardzo wolne odpowiedzi, Mac „mieli” dyskiem | model za duży na pamięć: wybierz mniejszą kwantyzację lub Bielik-4.5B; zamknij inne aplikacje |
| `MPS: False` | sprawdź, czy Python jest w wersji arm64: `python -c "import platform; print(platform.machine())"` ma dać `arm64` |
| błąd pobierania modeli z Hugging Face | sprawdź internet; modele zapisują się w `~/.cache/huggingface` i drugi raz się nie pobierają |
| `ModuleNotFoundError: rag_start` | uruchom Jupytera z folderu projektu (wszystkie pliki w jednym folderze) |

## Źródła i licencje

* PolEmo 2.0: Kocoń, Miłkowski, Zaśko-Zielińska (2019), CC BY-NC-SA 4.0, tylko do celów dydaktycznych.
* Bielik: SpeakLeash / ACK Cyfronet AGH, Apache 2.0 (<https://huggingface.co/speakleash>).
* `paraphrase-multilingual-MiniLM-L12-v2` (sentence-transformers), `sdadas/mmlw-retrieval-roberta-base`: Apache 2.0.
* LM Studio: <https://lmstudio.ai> (darmowe do użytku osobistego i edukacyjnego; warunki na stronie).
