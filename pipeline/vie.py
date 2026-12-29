"""Vie e piazze italiane da OpenStreetMap (ODbL), per cercare un indirizzo nel sito senza servizi esterni.
Legge strade e piazze con nome estratte con osmium in formato GeoJSON-seq, assegna a ciascuna il comune che la
contiene (confini in regioni/*.json) e scrive un file per comune: vie/<indice del comune in comuni.min.json>.json
con [nome, lat, lon] per ogni via (un solo punto per nome: quello del tratto più lungo).
Uso: python pipeline/vie.py vie.geojsonseq"""
import json, sys, glob, os, shutil, unicodedata, re
import numpy as np
from shapely.geometry import MultiPolygon, Polygon
from shapely import points as punti
from shapely.strtree import STRtree


def norm(x):
    x = unicodedata.normalize('NFD', str(x)); x = ''.join(c for c in x if unicodedata.category(c) != 'Mn')
    return re.sub(r'\s+', ' ', x.lower().replace('’', ' ').replace("'", ' ')).strip()


def confini(radice, comuni):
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
                if i is not None: geom.append(g); chi.append(i)
    return geom, chi


def punto_e_lunghezza(g):
    """punto a metà del tratto (o centro della piazza) e lunghezza approssimata in gradi"""
    t, c = g['type'], g['coordinates']
    if t == 'Point': return c, 0.0
    if t == 'LineString': L = c
    elif t == 'MultiLineString': L = max(c, key=len)
    elif t == 'Polygon': L = c[0]
    elif t == 'MultiPolygon': L = max((p[0] for p in c), key=len)
    else: return None, 0.0
    if not L: return None, 0.0
    a = np.asarray(L, float)
    if t.endswith('Polygon'): return a.mean(axis=0).tolist(), 0.0
    if len(a) == 1: return a[0].tolist(), 0.0
    d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(a, axis=0).T))]); lung = float(d[-1])
    if lung == 0: return a[0].tolist(), 0.0
    # il punto a metà della lunghezza del tratto
    return [float(np.interp(lung / 2, d, a[:, 0])), float(np.interp(lung / 2, d, a[:, 1]))], lung


def main(src):
    radice = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    comuni = json.load(open(os.path.join(radice, 'comuni.min.json')))
    geom, chi = confini(radice, comuni)
    print('comuni con confine:', len(geom), 'su', len(comuni))
    nomi, X, Y, LU = [], [], [], []
    for riga in open(src, encoding='utf-8'):
        riga = riga.strip().lstrip('\x1e')
        if not riga: continue
        f = json.loads(riga); p = f.get('properties', {})
        nome = (p.get('name:it') or p.get('name') or '').strip()
        if len(nome) < 3 or len(nome) > 80: continue
        pt, lung = punto_e_lunghezza(f.get('geometry') or {})
        if pt is None: continue
        nomi.append(nome); X.append(pt[0]); Y.append(pt[1]); LU.append(lung)
    print('tratti con nome:', len(nomi))
    albero = STRtree(geom)
    q_pt, q_g = albero.query(punti(np.array(X), np.array(Y)), predicate='within')
    comune = np.full(len(nomi), -1, np.int64)
    comune[q_pt] = np.array(chi)[q_g]
    migliori = {}
    for i in range(len(nomi)):
        k = int(comune[i])
        if k < 0: continue
        chiave = (k, norm(nomi[i]))
        if chiave not in migliori or LU[i] > LU[migliori[chiave]]: migliori[chiave] = i
    cart = os.path.join(radice, 'vie')
    shutil.rmtree(cart, ignore_errors=True); os.makedirs(cart)
    per_comune = {}
    for (k, _), i in migliori.items():
        per_comune.setdefault(k, []).append([nomi[i], round(Y[i], 5), round(X[i], 5)])
    tot = 0
    for k, L in per_comune.items():
        L.sort(key=lambda x: norm(x[0]))
        json.dump(L, open(os.path.join(cart, f'{k}.json'), 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
        tot += len(L)
    dim = sum(os.path.getsize(os.path.join(cart, x)) for x in os.listdir(cart))
    print('vie:', tot, '· comuni con vie:', len(per_comune), '· fuori dai confini:', int((comune < 0).sum()), '· peso:', dim // 1024, 'kB')


if __name__ == '__main__':
    main(sys.argv[1])
