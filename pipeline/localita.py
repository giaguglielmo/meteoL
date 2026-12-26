"""Elenco delle località e frazioni italiane da OpenStreetMap (ODbL), per la ricerca del sito senza servizi esterni.
Legge i luoghi (place=*) estratti con osmium in formato GeoJSON-seq, assegna a ciascuno il comune che lo contiene
(confini in regioni/*.json) e scrive localita.min.json: [nome, tipo, lat, lon, indice del comune in comuni.min.json].
Uso: python pipeline/localita.py luoghi.geojsonseq"""
import json, sys, glob, os, unicodedata, re
from shapely.geometry import shape, Point, MultiPolygon, Polygon
from shapely.strtree import STRtree

TIPI = {'city': 0, 'town': 1, 'suburb': 2, 'quarter': 3, 'village': 4, 'neighbourhood': 5, 'hamlet': 6}


def norm(x):
    x = unicodedata.normalize('NFD', str(x)); x = ''.join(c for c in x if unicodedata.category(c) != 'Mn')
    return re.sub(r'\s+', ' ', x.lower().replace('’', ' ').replace("'", ' ')).strip()


def main(src):
    radice = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    comuni = json.load(open(os.path.join(radice, 'comuni.min.json')))
    indice = {(norm(c[0]), c[1]): i for i, c in enumerate(comuni)}
    per_nome = {}
    for i, c in enumerate(comuni): per_nome.setdefault(norm(c[0]), []).append(i)
    geom, chi = [], []
    for f in sorted(glob.glob(os.path.join(radice, 'regioni', '*.json'))):
        for sigla, L in json.load(open(f)).items():
            for nome, la, lo, poly in L:
                try:
                    g = MultiPolygon([Polygon(p[0], p[1:]) for p in poly]).buffer(0)
                except Exception:
                    continue
                i = indice.get((norm(nome), sigla))
                if i is None:
                    cand = per_nome.get(norm(nome), [])
                    i = cand[0] if len(cand) == 1 else None
                if i is None: continue
                geom.append(g); chi.append(i)
    albero = STRtree(geom)
    print('comuni con confine:', len(geom), 'su', len(comuni))
    out, visti, scarti = [], set(), 0
    for riga in open(src, encoding='utf-8'):
        riga = riga.strip().lstrip('\x1e')
        if not riga: continue
        f = json.loads(riga); p = f.get('properties', {})
        tipo = TIPI.get(p.get('place'))
        nome = p.get('name:it') or p.get('name')
        if tipo is None or not nome or f['geometry']['type'] != 'Point': continue
        lon, lat = f['geometry']['coordinates']
        pt = Point(lon, lat)
        k = None
        for j in albero.query(pt):
            if geom[j].contains(pt): k = chi[j]; break
        if k is None: scarti += 1; continue
        # il capoluogo del comune ha già la sua voce nell'elenco dei comuni
        if norm(nome) == norm(comuni[k][0]) and tipo in (0, 1, 4): continue
        chiave = (norm(nome), k)
        if chiave in visti: continue
        visti.add(chiave)
        out.append([nome, tipo, round(lat, 4), round(lon, 4), k])
    out.sort(key=lambda x: (x[1], norm(x[0])))
    json.dump(out, open(os.path.join(radice, 'localita.min.json'), 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
    print('località:', len(out), '· fuori dai confini:', scarti, '· file:', os.path.getsize(os.path.join(radice, 'localita.min.json')) // 1024, 'kB')


if __name__ == '__main__':
    main(sys.argv[1])
