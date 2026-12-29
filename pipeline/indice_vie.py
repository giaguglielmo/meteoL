"""Indice nazionale delle vie, per cercarle anche senza scrivere il comune.
Legge vie/<comune>.json (da vie.py) e scrive indicevie/<chiave>.json con [nome, lat, lon, indice del comune].
Ogni via sta sotto l'inizio di ciascuna parola "vera" del nome, saltando il tipo (via, piazza, ...) e gli articoli:
"Via Appia Nuova" -> "app" e "nuo", "Piazza San Pietro" -> "san-pie". Il sito sceglie la chiave dalla prima parola scritta.
Uso: python pipeline/indice_vie.py"""
import json, os, re, shutil, unicodedata

TIPI = set('via viale vle piazza piazzale piazzetta largo corso vicolo vico strada stradone str contrada localita loc borgo '
           'salita discesa traversa rampa scalinata galleria lungomare lungolago lungofiume lungarno lungotevere circonvallazione '
           'calle campo campiello fondamenta rio ramo sottoportego salizada rione regione frazione quartiere parco passeggiata '
           'viottolo vialetto sentiero carraia strada_provinciale sp ss sr statale provinciale comunale vicinale privata '
           'di del dello della dei degli delle d de da dal dallo dalla dai dagli dalle al allo alla ai agli alle a e ed in il lo la i gli le l'.split())
SANTI = {'san', 'santa', 'santo', 'sant', 'santi', 'ss', 's', 'st', 'beato', 'beata', 'madonna', 'don', 'monte', 'monsignor', 'mons', 'padre', 'papa'}


def norm(x):
    x = unicodedata.normalize('NFD', str(x)); x = ''.join(c for c in x if unicodedata.category(c) != 'Mn')
    return re.sub(r'\s+', ' ', re.sub(r"[^a-z0-9 ]", ' ', x.lower())).strip()


def chiavi(nome):
    """una chiave per ogni parola "vera" del nome, così "garibaldi" trova anche "Corso Giuseppe Garibaldi";
    dopo San/Santa/S. anche la chiave combinata ("san-pie") per non avere file enormi"""
    T = [t for t in norm(nome).split(' ') if t]
    K = set()
    for i, t in enumerate(T):
        if t in TIPI: continue
        if t in SANTI:
            j = i + 1
            while j < len(T) - 1 and T[j] in TIPI: j += 1
            if j < len(T) and len(T[j]) >= 3: K.add('san-' + T[j][:3] if t in ('s', 'ss', 'st') else t[:3] + '-' + T[j][:3])
            continue
        if len(t) >= 3: K.add(t[:3])
    return K


def main():
    radice = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src = os.path.join(radice, 'vie')
    per = {}
    for f in os.listdir(src):
        k_c = int(f.split('.')[0])
        for nome, la, lo in json.load(open(os.path.join(src, f), encoding='utf-8')):
            for k in chiavi(nome): per.setdefault(k, []).append([nome, la, lo, k_c])
    dest = os.path.join(radice, 'indicevie')
    shutil.rmtree(dest, ignore_errors=True); os.makedirs(dest)
    for k, L in per.items():
        L.sort(key=lambda x: norm(x[0]))
        json.dump(L, open(os.path.join(dest, k + '.json'), 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
    dim = sorted((os.path.getsize(os.path.join(dest, x)), x) for x in os.listdir(dest))
    print('chiavi:', len(per), '· vie:', sum(map(len, per.values())), '· peso totale:', sum(d for d, _ in dim) // 1024, 'kB',
          '· file più grandi:', [(x, d // 1024) for d, x in dim[-5:]])


if __name__ == '__main__':
    main()
