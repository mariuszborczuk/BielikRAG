"""Mały słownik wydźwięku dla polszczyzny (lematy) do laboratorium 2.

Słownik został przygotowany ręcznie na potrzeby zajęć (ok. 110 haseł z wagami od -3 do +3),
dla opinii konsumenckich (hotele, medycyna, produkty). Nie jest kompletny ani zrównoważony:
pełni rolę prostego baseline'u i materiału do analizy błędów.
"""

SLOWNIK = {
 # pozytywne
 "dobry": 1, "dobrze": 1, "świetny": 2, "świetnie": 2, "wspaniały": 2, "wspaniale": 2, "doskonały": 2, "doskonale": 2,
 "rewelacyjny": 2, "fantastyczny": 2, "super": 2, "idealny": 2, "cudowny": 2, "znakomity": 2, "wyśmienity": 2,
 "polecać": 2, "polecenie": 1, "miły": 1, "miło": 1, "sympatyczny": 1, "uprzejmy": 1, "życzliwy": 1, "pomocny": 1,
 "profesjonalny": 2, "kompetentny": 2, "cierpliwy": 1, "czysty": 1, "wygodny": 1, "smaczny": 1, "ładny": 1,
 "piękny": 1, "przyjemny": 1, "komfortowy": 1, "zadowolony": 1, "zadowolenie": 1, "satysfakcja": 1, "ciekawy": 1,
 "wartościowy": 1, "rzetelny": 1, "solidny": 1, "sprawny": 1, "szybki": 1, "szybko": 1, "tani": 1, "okazja": 1,
 "dziękować": 1, "podziękowanie": 1, "bezproblemowy": 1, "godny": 1, "uśmiechnięty": 1, "serdeczny": 1, "dobrze": 1,
 # negatywne
 "zły": -2, "źle": -2, "fatalny": -3, "fatalnie": -3, "okropny": -3, "okropnie": -3, "tragiczny": -3, "tragedia": -3,
 "koszmar": -3, "koszmarny": -3, "beznadziejny": -3, "kiepski": -2, "słaby": -1, "marny": -2, "brudny": -2,
 "brud": -2, "niemiły": -2, "arogancki": -2, "chamski": -3, "bezczelny": -3, "nieprofesjonalny": -2,
 "rozczarowany": -2, "rozczarowanie": -2, "rozczarować": -2, "odradzać": -3, "unikać": -2, "wstyd": -2,
 "żenujący": -2, "oburzający": -2, "drogi": -1, "drogo": -1, "wada": -1, "awaria": -2, "uszkodzony": -2,
 "zepsuty": -2, "zepsuć": -2, "pleśń": -2, "hałas": -1, "hałaśliwy": -1, "zimny": -1, "stary": -1, "zaniedbany": -2,
 "nieuprzejmy": -2, "lekceważyć": -2, "ignorować": -2, "czekać": -1, "kolejka": -1, "opóźnienie": -1,
 "irytujący": -2, "denerwować": -2, "zawieść": -2, "zawód": -2, "niestety": -1, "problem": -1, "reklamacja": -1,
 "oszukać": -3, "oszustwo": -3, "nigdy": -1, "bubel": -3, "badziewie": -3, "porażka": -3, "kompromitacja": -3,
}
NEGACJE = {"nie", "bez", "brak", "nigdy", "żaden", "ani"}
WZMOCNIENIA = {"bardzo": 1.5, "wyjątkowo": 1.5, "niezwykle": 1.5, "strasznie": 1.5, "totalnie": 1.5, "mało": 0.5}
