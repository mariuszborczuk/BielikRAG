"""Kod startowy do projektu RAG (Przetwarzanie języka naturalnego).

Zawiera uzupełnienie wykładów oraz laboratoriów: ładowanie danych i uruchomienie modelu
generującego (lokalnego lub przez API), funkcje pomocnicze do rozszerzeń.
"""
import json
import os
import sys
import urllib.request

import numpy as np
import pandas as pd

W_COLABIE = "google.colab" in sys.modules

MODELE_LOKALNE = {
    "qwen-1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "qwen-3b": "Qwen/Qwen2.5-3B-Instruct",
}

POQUAD_URL = "https://huggingface.co/datasets/clarin-pl/poquad/resolve/main/poquad-dev.json"


# ---------------------------------------------------------------- dane

POLEMO_MD5 = "4293782aaaf48de168e133ab706cce59"   # oryginalny polemo.csv (8216 wierszy, 6 kolumn)


def _wczytaj_polemo_csv(plik):
    """Wczytuje polemo.csv; przy uszkodzonym pliku podaje czytelny komunikat zamiast ParserError."""
    import hashlib

    if not os.path.exists(plik):
        raise FileNotFoundError(f"brak pliku {plik!r}: trzymaj polemo.csv w tym samym folderze co notatnik")
    try:
        return pd.read_csv(plik, encoding="utf-8")
    except (pd.errors.ParserError, UnicodeDecodeError) as blad:
        try:   # wolniejszy parser radzi sobie z częścią problemów (inne separatory, końce linii)
            df = pd.read_csv(plik, encoding="utf-8-sig", sep=None, engine="python")
            if {"domena", "nastroj", "tekst"} <= set(df.columns):
                return df
        except Exception:
            pass
        with open(plik, "rb") as f:
            md5 = hashlib.md5(f.read()).hexdigest()
        raise RuntimeError(
            f"Plik {plik!r} jest uszkodzony albo zmieniony ({blad}).\n"
            f"Suma MD5 pliku: {md5}, oryginał: {POLEMO_MD5}.\n"
            "Podmień polemo.csv na oryginalny plik z paczki projektu (ok. 16,7 MB) i nie otwieraj go w Excelu/Numbers."
        ) from None


def wczytaj_dane(zbior="polemo", domena="medycyna", plik=None):
    """Zwraca parę (baza, pytania_wzorcowe).

    baza: DataFrame z kolumną `tekst` (jeden dokument w wierszu).
    pytania_wzorcowe: DataFrame tylko dla PoQuAD, w pozostałych przypadkach None.

    zbior="polemo": opinie z polemo.csv, domena: medycyna / hotele / produkty / uczelnia
                    (dodatkowe kolumny: nastroj, lematy, pos)
    zbior="poquad": akapity PoQuAD (plik dev, ok. 6 MB, pobierany przy pierwszym użyciu)
    zbior="wlasny": plik CSV w UTF-8 z kolumną `tekst`, domyślnie moje_dane.csv
    """
    if zbior == "polemo":
        df = _wczytaj_polemo_csv(plik or "polemo.csv")
        baza = df[df.domena == domena].reset_index(drop=True)
        if baza.empty:
            raise ValueError(f"brak dziedziny {domena!r}; dostępne: {sorted(df.domena.unique())}")
        return baza, None

    if zbior == "poquad":
        plik = plik or "poquad-dev.json"
        if not os.path.exists(plik):
            urllib.request.urlretrieve(POQUAD_URL, plik)
        with open(plik, encoding="utf-8") as f:
            artykuly = json.load(f)["data"]
        akapity, wzorce = [], []
        for art in artykuly:
            for par in art["paragraphs"]:
                for q in par["qas"]:
                    odp = q.get("answers") or []
                    wzorce.append({"pytanie": q["question"],
                                   "nr_dokumentu": len(akapity),          # wiersz w `baza`
                                   "w_korpusie": not q["is_impossible"],
                                   "wzorzec": odp[0]["text"] if odp and not q["is_impossible"] else ""})
                akapity.append({"tytul": art["title"], "tekst": par["context"]})
        return pd.DataFrame(akapity), pd.DataFrame(wzorce)

    if zbior == "wlasny":
        baza = pd.read_csv(plik or "moje_dane.csv", encoding="utf-8")
        if "tekst" not in baza.columns:
            raise ValueError(f"plik musi mieć kolumnę 'tekst'; ma: {list(baza.columns)}")
        return baza.dropna(subset=["tekst"]).reset_index(drop=True), None

    raise ValueError(f"nieznany zbiór: {zbior!r} (polemo / poquad / wlasny)")


def podziel(tekst, rozmiar=80, zakladka=20):
    """Dzieli tekst na fragmenty po `rozmiar` słów; sąsiednie mają `zakladka` słów wspólnych."""
    slowa = tekst.split()
    krok = rozmiar - zakladka
    return [" ".join(slowa[i:i + rozmiar]) for i in range(0, max(len(slowa) - zakladka, 1), krok)]


# ---------------------------------------------------------------- model generujący

def utworz_czat(wariant="qwen-1.5b", api_url="https://api.openai.com/v1", api_model=""):
    """Zwraca funkcję czat(wiadomosci, n=200) -> tekst odpowiedzi.

    wiadomosci: lista słowników {"role": "system" | "user" | "assistant", "content": "..."}
    n: maksymalna liczba generowanych tokenów. Temperatura 0.

    wariant: "qwen-1.5b", "qwen-3b" albo "api" (API zgodne z OpenAI).
    Klucz API: sekret Colaba lub zmienna środowiskowa LLM_API_KEY. Nigdy w notatniku.
    """
    if wariant == "api":
        import requests

        if not api_model:
            raise ValueError("podaj api_model (nazwa modelu z dokumentacji dostawcy)")
        if W_COLABIE:
            from google.colab import userdata
            klucz = userdata.get("LLM_API_KEY")
        else:
            klucz = os.environ["LLM_API_KEY"]

        def czat(wiadomosci, n=200):
            r = requests.post(f"{api_url}/chat/completions",
                              headers={"Authorization": f"Bearer {klucz}"},
                              json={"model": api_model, "messages": wiadomosci,
                                    "max_tokens": n, "temperature": 0},
                              timeout=120)
            if not r.ok:   # treść błędu mówi zwykle, co poprawić (nazwa modelu, parametr, limit)
                raise RuntimeError(f"API {r.status_code}: {r.text[:500]}")
            return r.json()["choices"][0]["message"]["content"]

        return czat

    if wariant not in MODELE_LOKALNE:
        raise ValueError(f"nieznany wariant: {wariant!r} (qwen-1.5b / qwen-3b / api)")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if wariant == "qwen-3b" and device == "cpu":
        print("UWAGA: model 3B na CPU będzie bardzo wolny i może zabraknąć pamięci. Włączcie GPU.")
    nazwa = MODELE_LOKALNE[wariant]
    tok = AutoTokenizer.from_pretrained(nazwa)
    llm = AutoModelForCausalLM.from_pretrained(
        nazwa, torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()
    print(f"model {nazwa} na: {device}")

    def czat(wiadomosci, n=200):
        tekst = tok.apply_chat_template(wiadomosci, tokenize=False, add_generation_prompt=True)
        x = tok(tekst, return_tensors="pt").to(device)
        with torch.no_grad():
            y = llm.generate(**x, max_new_tokens=n, do_sample=False,
                             temperature=None, top_p=None, top_k=None)
        return tok.decode(y[0, x.input_ids.shape[1]:], skip_special_tokens=True)

    return czat


# ---------------------------------------------------------------- dodatki do rozszerzeń

def polacz_rankingi(*podobienstwa, k=4, stala=60):
    """Reciprocal Rank Fusion: łączy kilka wektorów podobieństwa (po jednym na fragment)
    na podstawie pozycji w rankingach. Zwraca indeksy k najlepszych fragmentów."""
    punkty = sum(1 / (stala + np.argsort(np.argsort(-np.asarray(p)))) for p in podobienstwa)
    return np.argsort(-punkty)[:k]


def nastroj_slownik(lematy, okno=3):
    """Wynik słownikowy opinii (L2): dodatni = pozytywna, ujemny = negatywna.
    `lematy` to napis z lematami rozdzielonymi spacją. Wymaga pliku slownik_pl.py."""
    from slownik_pl import NEGACJE, SLOWNIK

    w = str(lematy).split()
    wynik = 0
    for i, t in enumerate(w):
        if t in SLOWNIK:
            v = SLOWNIK[t]
            if any(c in NEGACJE for c in w[max(0, i - okno):i]):   # negacja odwraca znak
                v = -v
            wynik += v
    return wynik


def dokumenty_lda(opinie, stop=(), czesci=("NOUN", "ADJ", "VERB")):
    """Listy tokenów do LDA z kolumn `lematy` i `pos` (tylko PolEmo)."""
    stop = set(stop)
    return [[l for l, p in zip(str(ls).split(), str(ps).split())
             if p in czesci and l not in stop and len(l) > 2]
            for ls, ps in zip(opinie.lematy, opinie.pos)]
