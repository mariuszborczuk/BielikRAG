# Projekt RAG z Bielikiem: instrukcja uruchomienia

System odpowiada na pytania na podstawie opinii z `polemo.csv` (dziedzina *medycyna*). Fragmenty wyszukuje model
embeddingów, a odpowiedź generuje **Bielik** (1.5B lub 4.5B) uruchomiony przez bibliotekę `transformers`
w Google Colab albo na własnym komputerze.

## Zawartość folderu

| plik | co to |
|---|---|
| `NLP_p01_nazwisko1_nazwisko2.ipynb` | **notatnik projektu** (etapy 0-6 z treści projektu, rozszerzenie MMLW i filtr po nastroju) |
| `rag_start.py` | kod startowy z zajęć |
| `slownik_pl.py` | słownik wydźwięku (filtr po nastroju) |
| `polemo.csv` | PolEmo 2.0 z lematami i częściami mowy |
| `requirements.txt` | pakiety Pythona |
| `wyniki/` | zapisane odpowiedzi modelu, np. `baseline_4.5b.csv` (patrz „Zapis wyników”) |
| `Bielik-1.5B-v3.0-Instruct/`, `Bielik-4.5B-v3.0-Instruct/` | wagi Bielika obok notatnika; notatnik pobiera je, jeśli ich nie ma |
| `INSTRUKCJA.md` | ten plik |

Wszystkie pliki trzymać w **jednym folderze**, bo notatnik importuje `rag_start.py` i czyta `polemo.csv` z bieżącego katalogu.
Podfoldery `cache/` (zapisane embeddingi), `wyniki/` (odpowiedzi w CSV) i foldery modeli notatnik tworzy sam.

---

## Krok 1. Dostęp do modeli Bielik na Hugging Face (jednorazowo)

Modele Bielik na Hugging Face wymagają akceptacji warunków, więc do pobrania potrzebny jest token.

1. Założyć konto lub zalogować się na <https://huggingface.co>.
2. Zaakceptować warunki na stronach obu modeli:
   * <https://huggingface.co/speakleash/Bielik-1.5B-v3.0-Instruct>
   * <https://huggingface.co/speakleash/Bielik-4.5B-v3.0-Instruct>
3. Utworzyć token typu *Read* na <https://huggingface.co/settings/tokens>.
4. Nie wpisywać tokenu do notatnika. Przekazać go jako sekret Colaba (krok 2A) albo zmienną środowiskową (krok 2B).

## Krok 2A. Uruchomienie w Google Colab

1. Otworzyć <https://colab.research.google.com> i wgrać notatnik: **Plik → Prześlij notatnik** → `NLP_p01_nazwisko1_nazwisko2.ipynb`.
2. W panelu **Pliki** (ikona folderu po lewej) wgrać do tego samego folderu (`/content`) pliki `requirements.txt`, `rag_start.py`,
   `slownik_pl.py` i `polemo.csv`. Opcjonalnie wgrać też folder `wyniki/` z zapisanymi odpowiedziami (bez niego notatnik
   wygeneruje odpowiedzi od nowa wczytanym modelem).
3. Dodać sekret `HF_TOKEN` (ikona klucza po lewej) i włączyć dla niego dostęp z notatnika.
4. Włączyć GPU: **Środowisko wykonawcze → Zmień typ środowiska wykonawczego → T4 GPU**.
5. Uruchomić wszystko: **Środowisko wykonawcze → Uruchom wszystko** (Ctrl+F9).

Pierwsza komórka instaluje pakiety z `requirements.txt` i sprawdza `polemo.csv`. Komórka „Model generujący” pobiera Bieliki
do tego samego folderu (`/content/Bielik-1.5B-v3.0-Instruct`, `/content/Bielik-4.5B-v3.0-Instruct`) i wczytuje wybrany model.
Folder `/content` znika po zakończeniu sesji Colaba, więc przy każdej nowej sesji pliki trzeba wgrać, a modele pobiorą się ponownie.

## Krok 2B. Uruchomienie na własnym komputerze

1. Przejść w terminalu do folderu projektu i sprawdzić wersję Pythona (wymagany 3.11 lub 3.12):

   ```bash
   cd /ścieżka/do/projektu        # folder z notatnikiem
   python3 --version
   ```

2. Utworzyć środowisko i zainstalować pakiety:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate          # w Windows: .venv\Scripts\activate
   pip install --upgrade pip
   pip install -r requirements.txt
   python -m ipykernel install --user --name bielik-rag --display-name "Python 3 (bielik-rag)"
   ```

3. Ustawić token i uruchomić Jupytera z folderu projektu:

   ```bash
   export HF_TOKEN=hf_...             # w Windows: set HF_TOKEN=hf_...
   jupyter lab
   ```

4. Otworzyć `NLP_p01_nazwisko1_nazwisko2.ipynb`, wybrać jądro **Python 3 (bielik-rag)** i uruchomić
   **Run → Restart Kernel and Run All Cells**.
5. Zapisać notatnik z wynikami komórek.

---

## Pobieranie modeli Bielik

Komórka „Model generujący” (sekcja 0) szuka modeli w **tym samym folderze co notatnik**:

| folder obok notatnika | strona modelu (pobranie ręczne) | rozmiar (ok.) |
|---|---|---|
| `Bielik-1.5B-v3.0-Instruct/` | <https://huggingface.co/speakleash/Bielik-1.5B-v3.0-Instruct> | 3,2 GB |
| `Bielik-4.5B-v3.0-Instruct/` | <https://huggingface.co/speakleash/Bielik-4.5B-v3.0-Instruct> | 9,5 GB |

Model uznaje się za wykryty, gdy w jego folderze są wszystkie pliki z tabeli poniżej. Brakujący model notatnik pobiera
(`huggingface_hub.snapshot_download`), obecny pomija, więc kolejne uruchomienia nie pobierają niczego drugi raz.
Jeśli pobranie się nie uda, notatnik wypisze link ze zmiennej `LINKI_MODELI` i pełną ścieżkę folderu, do którego trzeba wgrać pliki.

Pobranie ręczne:

1. Zalogować się na Hugging Face i zaakceptować warunki na stronie modelu.
2. Otworzyć zakładkę **Files and versions**.
3. Pobrać pliki i zapisać je w folderze modelu obok notatnika:

| folder | pliki |
|---|---|
| `Bielik-1.5B-v3.0-Instruct/` | `config.json`, `generation_config.json`, `model.safetensors` (3,2 GB), `special_tokens_map.json`, `tokenizer.json`, `tokenizer_config.json` |
| `Bielik-4.5B-v3.0-Instruct/` | `config.json`, `generation_config.json`, `model-00001-of-00002.safetensors` (5,0 GB), `model-00002-of-00002.safetensors` (4,5 GB), `model.safetensors.index.json`, `special_tokens_map.json`, `tokenizer.json`, `tokenizer_config.json` |

Plików `README.md` i `.gitattributes` nie trzeba pobierać.

Ustawienia w komórce konfiguracji:

| zmienna | domyślnie | znaczenie |
|---|---|---|
| `POBIERZ_MODELE` | `["1.5b", "4.5b"]` | które modele pobrać, jeśli ich brak; `["wybrany"]` = tylko model z `MODEL`; `[]` = nic nie pobierać (tylko linki) |
| `MODEL` | `"auto"` | model do odpowiedzi: `"4.5b"`, `"1.5b"` albo `"auto"` (4.5B przy GPU z co najmniej 12 GB pamięci, w przeciwnym razie 1.5B) |
| `KATALOG_MODELI` | `.` (folder notatnika) | folder z podfolderami modeli; można wskazać inny dysk zmienną środowiskową `RAG_MODELE` |
| `LINKI_MODELI` | strony modeli na Hugging Face | linki do pobrania ręcznego, wypisywane, gdy modelu nie wykryto |

Te same wartości można ustawić zmiennymi środowiskowymi przed `jupyter lab`, np. `export RAG_MODEL=1.5b`.
Modele wcześniej pobrane ręcznie wystarczy skopiować do `Bielik-1.5B-v3.0-Instruct/` i `Bielik-4.5B-v3.0-Instruct/` obok notatnika.

Bielik 4.5B potrzebuje ok. 9 GB pamięci karty graficznej (fp16), 1.5B ok. 3 GB. Na samym procesorze oba modele działają,
ale wolno (1.5B kilkanaście sekund na odpowiedź, 4.5B do kilku minut).

Bez tokenu, bez akceptacji warunków albo bez internetu notatnik też wykona się do końca: wypisze ostrzeżenie, odpowiedzi
i tabele policzy z zapisanych plików `wyniki/*.csv`, a nowe zapytania (komórka testowa, powtarzalność) obsłuży atrapa.
Atrapę można też włączyć celowo: `export RAG_ATRAPA=1`.

---

## Model MMLW (rozszerzenie z etapu 5)

MMLW („muszę mieć lepszą wiadomość”) to rodzina polskich modeli embeddingów autorstwa Sławomira Dadasa (OPI PIB).
Model zamienia tekst na wektor liczb tak, aby teksty o podobnym znaczeniu miały podobne wektory. Powstał przez destylację wiedzy
(polska RoBERTa uczyła się na ok. 60 mln par zdań polsko-angielskich naśladować angielski model BGE), a wariant `retrieval`
dodatkowo dostrojono na polskiej wersji zbioru MS MARCO (pary pytanie - akapit z odpowiedzią). Dlatego pytania trzeba poprzedzać
przedrostkiem `zapytanie: ` (notatnik robi to sam). Licencja Apache 2.0. W projekcie MMLW zastępuje baseline'owy MiniLM tylko
w wyszukiwaniu; prompt i model generujący zostają bez zmian.

Przy pierwszym uruchomieniu notatnik pobiera oba modele embeddingów (`paraphrase-multilingual-MiniLM-L12-v2`
i `sdadas/mmlw-retrieval-roberta-base`, razem ok. 1,5 GB, bez logowania). Embeddingi bazy (3272 dokumenty) trafiają do `cache/`,
więc kolejne uruchomienia są szybsze.

## Zapis wyników

Odpowiedzi każdego wariantu trafiają do `wyniki/<wariant>_<rozmiar modelu>.csv`, np.:

* `wyniki/baseline_4.5b.csv`, `wyniki/mmlw_4.5b.csv` - odpowiedzi Bielika 4.5B,
* `wyniki/baseline_1.5b.csv` - odpowiedzi Bielika 1.5B.

Każdy plik zawiera kolumny `model` (pełna nazwa modelu) i `rozmiar`. Przy `UZYJ_ZAPISANYCH = True` notatnik wczytuje istniejący
plik dla wybranego modelu zamiast generować odpowiedzi ponownie, więc oceny ręczne dotyczą zawsze tych samych odpowiedzi.
Aby wygenerować odpowiedzi od nowa, ustawić `UZYJ_ZAPISANYCH = False` (plik dla tego modelu zostanie nadpisany) i wystawić
oceny od nowa.

Oceny w notatniku (`OCENY_MODELE`) wystawiono dla modeli 4.5B i 1.5B. Sekcja „Porównanie modeli generujących” liczy tabelę obu
modeli z zapisanych plików i zapisuje ją w `wyniki/porownanie_modeli.csv`.

---

## Rozwiązywanie problemów

| objaw | co zrobić |
|---|---|
| `nie udało się pobrać ... GatedRepoError` / `401` / `403` | zaakceptować warunki modelu (krok 1) i sprawdzić, czy `HF_TOKEN` jest ustawiony |
| `ModuleNotFoundError: huggingface_hub` | `pip install -r requirements.txt` (lokalnie) |
| pobieranie przerwane w połowie | uruchomić komórkę ponownie; `snapshot_download` dokończy brakujące pliki |
| `CUDA out of memory` przy 4.5B | ustawić `MODEL = "1.5b"` albo `export RAG_MODEL=1.5b` |
| brak miejsca na dysku | wskazać inny folder: `export RAG_MODELE=/inny/dysk`; albo pobrać tylko jeden model: `POBIERZ_MODELE = ["wybrany"]` |
| bardzo wolne odpowiedzi | brak GPU; w Colabie włączyć T4, lokalnie użyć Bielika 1.5B |
| `FileNotFoundError: Brak plików ...` | wgrać `rag_start.py`, `slownik_pl.py`, `polemo.csv` do folderu notatnika (w Colabie `/content`) |
| `Error tokenizing data. C error: Expected 6 fields in line 54, saw 11` | notatnik naprawia cudzysłowy w `polemo.csv` sam (kopia: `polemo_uszkodzony.csv`); najlepiej użyć oryginalnego pliku |
| `pomijam uszkodzony plik wyniki/...` | podmienić plik na oryginalny albo wygenerować odpowiedzi od nowa |
| `ModuleNotFoundError: rag_start` | uruchomić Jupytera z folderu projektu (wszystkie pliki w jednym folderze) |
| ostrzeżenie „brak ocen dla modelu …” | wystawić oceny (`WT[...]`) dla odpowiedzi wybranego modelu albo wrócić do Bielika 4.5B lub 1.5B |

## Źródła i licencje

* PolEmo 2.0: Kocoń, Miłkowski, Zaśko-Zielińska (2019), CC BY-NC-SA 4.0, tylko do celów dydaktycznych.
* Bielik: SpeakLeash / ACK Cyfronet AGH, Apache 2.0 (<https://huggingface.co/speakleash>).
* `paraphrase-multilingual-MiniLM-L12-v2` (sentence-transformers): Apache 2.0.
* `sdadas/mmlw-retrieval-roberta-base` (MMLW, S. Dadas): Apache 2.0.
