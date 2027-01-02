#!/usr/bin/env python3
"""MeteoL – elaborazione dei modelli ICON-2I e ICON-EU per tutte le aree del sito.

Gira su GitHub Actions. Scarica un run solo quando è nuovo, calcola per ogni comune,
municipio e quartiere:
  - mediane sull'area (temperatura, vento, pioggia, nuvolosità…)
  - grandezze sull'intorno (area + fascia di R km, ±1 ora): probabilità di precipitazione,
    precipitazione "alta" (90° percentile), probabilità di temporale
  - per ICON-2I la pioggia (e la neve) di ogni area viene dal campo lisciato su una finestra di
    circa LISCIA_KM km di lato: a 2 km di risoluzione il valore di pochi punti è troppo variabile
e scrive file JSON statici in dati/, letti dall'app al posto delle richieste a Open-Meteo.

uso: python3 previsioni.py --sito <cartella del sito> --cache <cartella di cache> [--prova <cartella con GRIB finti>]
"""
import argparse, re, datetime as dt, gzip, hashlib, io, json, math, os, re, sys, time, unicodedata
from concurrent.futures import ThreadPoolExecutor
from zoneinfo import ZoneInfo
import numpy as np

ROMA = ZoneInfo('Europe/Rome')
UA = {'User-Agent': 'MeteoL (github.com/giaguglielmo/meteoL) previsioni.py'}
ITALIA = (35.2, 47.3, 6.2, 19.0)          # lat min, lat max, lon min, lon max
RAGGIO = {'icon2i': 10.0, 'iconeu': 20.0, 'ecmwf': 30.0, 'gfs': 30.0}  # km dell'intorno per pioggia e temporali
SOGLIA_P = 0.2                             # mm/h perché un punto "abbia pioggia"
ORE = {'icon2i': 72, 'iconeu': 78}
ORE_RAFFICHE_EU = list(range(81, 121, 3))      # ICON-EU oltre le 78 h: raffiche ogni 3 ore fino a 120 h
VERSIONE_AREE = 3

def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)

# ---------------------------------------------------------------- nomi e chiavi (identici all'app)
def norm(s):
    s = unicodedata.normalize('NFD', str(s))
    s = ''.join(c for c in s if not unicodedata.combining(c)).lower()
    s = re.sub(r"[’']", ' ', s)
    return re.sub(r'\s+', ' ', s).strip()
def slug(s):
    return re.sub(r'[^a-z0-9]+', '-', norm(s)).strip('-')
def id_comune(nome, sigla): return f'c-{sigla.lower()}-{slug(nome)}'
def id_zona(citta, zid): return f'z-{slug(citta)}-{slug(zid)}'
def id_quartiere(citta, cod): return f'q-{slug(citta)}-{slug(cod)}'

# ---------------------------------------------------------------- rete
def scarica(url, dest=None, tentativi=4):
    import urllib.request
    for k in range(tentativi):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=90) as r:
                if dest:
                    with open(dest + '.tmp', 'wb') as f:
                        while True:
                            b = r.read(1 << 20)
                            if not b: break
                            f.write(b)
                    os.replace(dest + '.tmp', dest)
                    return dest
                return r.read()
        except Exception as e:
            if k == tentativi - 1: raise
            log('  riprovo', url, e); time.sleep(5 * (k + 1))

# ---------------------------------------------------------------- aree
def carica_aree(sito):
    """Elenco di aree: id, nome, tipo, gruppo (provincia o città), poligoni [lon,lat], punto interno."""
    comuni = json.load(open(os.path.join(sito, 'comuni.min.json'), encoding='utf-8'))
    per_sigla = {}
    for c in comuni: per_sigla.setdefault(c[1], {})[slug(c[0])] = c[0]
    aree = []
    regdir = os.path.join(sito, 'regioni')
    for f in sorted(os.listdir(regdir)):
        R = json.load(open(os.path.join(regdir, f), encoding='utf-8'))
        for sg, L in R.items():
            nomi = per_sigla.get(sg, {})
            for nome, la, lo, poly in L:
                n = nomi.get(slug(nome))
                if not n:  # nomi leggermente diversi tra ISTAT/openpolis e l'elenco dei comuni
                    cand = [v for k, v in nomi.items() if k.startswith(slug(nome)) or slug(nome).startswith(k)]
                    n = cand[0] if len(cand) == 1 else None
                if not n: continue
                aree.append({'id': id_comune(n, sg), 'nome': n, 'tipo': 'comune', 'gruppo': 'p-' + sg.lower(), 'poly': poly, 'pt': (la, lo)})
    zdir = os.path.join(sito, 'zone')
    for f in sorted(os.listdir(zdir)):
        if f == 'indice.json': continue
        Z = json.load(open(os.path.join(zdir, f), encoding='utf-8'))
        citta = Z['citta']
        for zid, nome, costa, poly in Z['zone']:
            aree.append({'id': id_zona(citta, zid), 'nome': nome, 'tipo': 'zona', 'gruppo': 'z-' + slug(citta), 'poly': poly, 'pt': None})
        for q in Z.get('quartieri', []):
            aree.append({'id': id_quartiere(citta, q[2]), 'nome': q[0], 'tipo': 'quartiere', 'gruppo': None, 'poly': q[6], 'pt': None})
    return aree

def impronta_aree(sito):
    h = hashlib.sha1(str(VERSIONE_AREE).encode())
    for d in ('regioni', 'zone'):
        for f in sorted(os.listdir(os.path.join(sito, d))):
            h.update(open(os.path.join(sito, d, f), 'rb').read())
    h.update(open(os.path.join(sito, 'comuni.min.json'), 'rb').read())
    return h.hexdigest()[:16]

def appartenenze(aree, lat, lon, raggio_km):
    """Per ogni area: indici delle celle dentro (A) e delle celle nell'intorno (N)."""
    from shapely.geometry import Polygon, MultiPolygon, Point
    from shapely import contains_xy, prepare
    from shapely.affinity import scale
    lat0 = 42.0; k = math.cos(math.radians(lat0))
    X = lon * k; Y = lat                       # coordinate quasi isotrope (gradi di latitudine)
    ordine = np.argsort(Y); Ys = Y[ordine]
    def candidati(bx0, by0, bx1, by1):
        i0, i1 = np.searchsorted(Ys, by0), np.searchsorted(Ys, by1)
        idx = ordine[i0:i1]
        return idx[(X[idx] >= bx0) & (X[idx] <= bx1)]
    r = raggio_km / 111.0
    A, N = [], []
    for a in aree:
        polys = []
        for p in a['poly']:
            try:
                g = Polygon([(x * k, y) for x, y in p[0]], [[(x * k, y) for x, y in h] for h in p[1:]])
                if not g.is_valid: g = g.buffer(0)
                polys.append(g)
            except Exception: pass
        g = MultiPolygon([q for p in polys for q in (p.geoms if hasattr(p, 'geoms') else [p])]) if polys else None
        if g is None or g.is_empty:
            A.append(np.zeros(0, np.int32)); N.append(np.zeros(0, np.int32)); continue
        prepare(g)
        bx0, by0, bx1, by1 = g.bounds
        c = candidati(bx0, by0, bx1, by1)
        ia = c[contains_xy(g, X[c], Y[c])] if len(c) else c
        if len(ia) == 0:
            # area più piccola di una cella: le celle più vicine al centro
            pc = g.representative_point()
            c2 = candidati(pc.x - 3 * r, pc.y - 3 * r, pc.x + 3 * r, pc.y + 3 * r)
            if len(c2) == 0: A.append(np.zeros(0, np.int32)); N.append(np.zeros(0, np.int32)); continue
            d = np.hypot(X[c2] - pc.x, Y[c2] - pc.y)
            ia = c2[np.argsort(d)[:min(3, len(c2))]]
        gb = g.simplify(0.003).buffer(r, 8)
        prepare(gb)
        bx0, by0, bx1, by1 = gb.bounds
        c = candidati(bx0, by0, bx1, by1)
        inn = c[contains_xy(gb, X[c], Y[c])] if len(c) else c
        A.append(np.asarray(ia, np.int32)); N.append(np.asarray(inn, np.int32))
    return A, N

# ---------------------------------------------------------------- lettura GRIB
def leggi_grib(path, filtro=None):
    """Itera sui messaggi: (chiave, passo in ore, valori, info griglia)."""
    import eccodes
    with open(path, 'rb') as f:
        while True:
            h = eccodes.codes_grib_new_from_file(f)
            if h is None: break
            try:
                g = lambda k: eccodes.codes_get(h, k)
                gi = lambda k: eccodes.codes_get(h, k, ktype=int)
                chiave = (gi('discipline'), gi('parameterCategory'), gi('parameterNumber'), gi('typeOfFirstFixedSurface'))
                if filtro and chiave not in filtro: continue
                pdt = g('productDefinitionTemplateNumber')
                passo = g('forecastTime')
                unit = g('indicatorOfUnitOfTimeRange')
                passo = passo / 60.0 if unit == 0 else float(passo)
                stat = None
                if pdt in (8, 11):
                    stat = g('typeOfStatisticalProcessing')
                    durata = g('lengthOfTimeRange'); ud = g('indicatorOfUnitForTimeRange')
                    durata = durata / 60.0 if ud == 0 else float(durata)
                    passo_fine = passo + durata
                else:
                    durata, passo_fine = 0.0, passo
                info = {'grid': g('gridType'), 'Ni': g('Ni') if g('gridType') == 'regular_ll' else None,
                        'Nj': g('Nj') if g('gridType') == 'regular_ll' else None, 'stat': stat, 'durata': durata,
                        'data': g('dataDate'), 'ora': g('dataTime')}
                if info['grid'] == 'regular_ll':
                    for k2 in ('latitudeOfFirstGridPointInDegrees', 'longitudeOfFirstGridPointInDegrees',
                               'latitudeOfLastGridPointInDegrees', 'longitudeOfLastGridPointInDegrees',
                               'iDirectionIncrementInDegrees', 'jDirectionIncrementInDegrees', 'jScansPositively'):
                        info[k2] = g(k2)
                yield chiave, passo_fine, eccodes.codes_get_values(h).astype(np.float32), info
            finally:
                eccodes.codes_release(h)

def griglia_regolare(info):
    ni, nj = info['Ni'], info['Nj']
    la1, la2 = info['latitudeOfFirstGridPointInDegrees'], info['latitudeOfLastGridPointInDegrees']
    lo1, lo2 = info['longitudeOfFirstGridPointInDegrees'], info['longitudeOfLastGridPointInDegrees']
    lats = np.linspace(la1, la2, nj); lons = np.linspace(lo1, lo2, ni)
    LO, LA = np.meshgrid(lons, lats)          # ordine dei valori: righe = j, colonne = i
    return LA.ravel().astype(np.float32), LO.ravel().astype(np.float32)

# ---------------------------------------------------------------- ICON-2I (ItaliaMeteo, Meteo-Hub)
MH = 'https://meteohub.agenziaitaliameteo.it/api'
K2I = {(0, 0, 0, 103): 't2m', (0, 0, 6, 103): 'td2m', (0, 2, 2, 103): 'u10', (0, 2, 3, 103): 'v10',
       (0, 6, 1, 1): 'tcc', (0, 1, 60, 1): 'sdwe', (0, 1, 52, 1): 'tp'}

def ultimo_run_2i():
    L = json.loads(scarica(f'{MH}/datasets/ICON_2I_SURFACE_PRESSURE_LEVELS/opendata'))
    L.sort(key=lambda x: (x['date'], x['run']))
    x = L[-1]
    run = dt.datetime.fromisoformat(f"{x['date']}T{x['run']}").replace(tzinfo=dt.timezone.utc)
    return run, f"{MH}/opendata/{x['filename']}"

def riempi_ore(X, massimo=4):
    """A volte nel file di ICON-2I manca qualche ora: si stima in linea retta tra l'ora prima e quella dopo
    (buchi fino a 4 ore; oltre restano vuoti). X: ore × punti, modificato sul posto. Torna gli indici delle ore stimate."""
    ok = np.where(np.isfinite(X).any(1))[0]; fatte = []
    for a, b in zip(ok[:-1], ok[1:]):
        if not 1 < b - a <= massimo + 1: continue
        for i in range(a + 1, b):
            f = (i - a) / (b - a); X[i] = X[a] * (1 - f) + X[b] * f; fatte.append(int(i))
    return fatte

def carica_2i(path, run):
    campi, lat, lon, sel = {}, None, None, None
    passi = set()
    for chiave, passo, v, info in leggi_grib(path, set(K2I)):
        if lat is None:
            la, lo = griglia_regolare(info)
            sel = np.where((la >= ITALIA[0]) & (la <= ITALIA[1]) & (lo >= ITALIA[2]) & (lo <= ITALIA[3]))[0]
            lat, lon = la[sel], lo[sel]
        h = int(round(passo))
        if h > ORE['icon2i']: continue
        campi.setdefault(K2I[chiave], {})[h] = v[sel]
        passi.add(h)
    ore = list(range(1, ORE['icon2i'] + 1))
    F = {}
    for nome, d in campi.items():
        F[nome] = np.stack([d.get(h, np.full(len(lat), np.nan, np.float32)) for h in ore])
    stimate = sorted({ore[i] for nome in F for i in riempi_ore(F[nome])})
    if stimate: log('  ICON-2I: ore mancanti nel file, stimate tra le vicine:', stimate)
    return {'modello': 'icon2i', 'run': run, 'ore': ore, 'lat': lat, 'lon': lon, 'F': F, 'sel': sel, 'stimate': stimate}

# ---------------------------------------------------------------- ICON-EU (DWD, griglia nativa)
DWD = 'https://opendata.dwd.de/weather/nwp/v1/m/icon-eu/p'
QUOTA_EU = ['T@85000', 'T@50000', 'FI@50000']    # temperatura a 850 e 500 hPa, geopotenziale a 500 hPa
VAR_EU = ['T_2M', 'TD_2M', 'U_10M', 'V_10M', 'VMAX_10M', 'TOT_PREC', 'SNOW_GSP', 'SNOW_CON', 'WW', 'HZEROCL', 'CAPE_ML', 'CLCT', 'H_SNOW', 'PMSL']

def ultimo_run_eu():
    t = scarica(f'{DWD}/TOT_PREC/r/').decode()
    runs = sorted(set(re.findall(r'href="(\d{4}-\d\d-\d\dT\d\d%3A00)/"', t)))
    for r in reversed(runs):
        run = dt.datetime.strptime(r.replace('%3A', ':'), '%Y-%m-%dT%H:%M').replace(tzinfo=dt.timezone.utc)
        if run.hour % 6: continue                          # solo i run principali, che arrivano oltre +78 h
        s = scarica(f'{DWD}/TOT_PREC/r/{r}/s/').decode()
        if f'PT{ORE["iconeu"]:03d}H00M.grib2' in s and 'PT000H00M' in s:
            ok = all(f'PT{ORE["iconeu"]:03d}H00M' in scarica(f'{DWD}/{v}/r/{r}/s/').decode() for v in ('WW', 'VMAX_10M', 'T_2M'))
            if ok: return run, r
    raise RuntimeError('nessun run ICON-EU completo')

def carica_eu(cartella, run, rtag, prova=False):
    os.makedirs(cartella, exist_ok=True)
    def file(var, h):
        p = os.path.join(cartella, f"{var.replace('@', '_')}_{h:03d}.grib2")
        if not os.path.exists(p) and not prova:
            if '@' in var:                                  # livello di pressione: T@85000 → T/lvt1/100/lv1/85000
                v, lev = var.split('@'); scarica(f'{DWD}/{v}/lvt1/100/lv1/{lev}/r/{rtag}/s/PT{h:03d}H00M.grib2', p)
            else: scarica(f'{DWD}/{var}/r/{rtag}/s/PT{h:03d}H00M.grib2', p)
        return p
    lavori = [('CLAT', 0), ('CLON', 0), ('HSURF', 0)] + [(v, h) for v in VAR_EU for h in range(0, ORE['iconeu'] + 1)] + [('VMAX_10M', h) for h in ORE_RAFFICHE_EU]
    lavori += [(v, h) for v in QUOTA_EU for h in range(3, ORE['iconeu'] + 1, 3)]     # solo per le mappe della sezione Modelli
    def prova_file(x):
        try: file(*x)
        except Exception as e: log('  non scaricato', x, e)
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(prova_file, lavori))
    def valori(var, h):
        try:
            for _, _, v, _ in leggi_grib(file(var, h)): return v
        except Exception as e:
            log('  manca', var, h, e)
        return None
    def valori_o_nan(var, h, n):
        v = valori(var, h)
        return v if v is not None else np.full(n, np.nan, np.float32)
    la, lo = valori('CLAT', 0), valori('CLON', 0)
    if np.nanmax(np.abs(la)) < 3.2: la, lo = np.degrees(la), np.degrees(lo)
    sel = np.where((la >= ITALIA[0]) & (la <= ITALIA[1]) & (lo >= ITALIA[2]) & (lo <= ITALIA[3]))[0]
    ore = list(range(1, ORE['iconeu'] + 1))
    F = {}
    for var in VAR_EU:
        F[var] = np.stack([valori_o_nan(var, h, len(la))[sel] for h in [0] + ore])   # anche il passo 0, per le cumulate
    hs = valori_o_nan('HSURF', 0, len(la))[sel]
    vmax_oltre = np.stack([valori_o_nan('VMAX_10M', h, len(la))[sel] for h in ORE_RAFFICHE_EU])
    nan = np.full(len(sel), np.nan, np.float32)
    quota = {v: np.stack([valori_o_nan(v, h, len(la))[sel] if h % 3 == 0 else nan for h in ore]) for v in QUOTA_EU}
    log('  ICON-EU: celle in Italia', len(sel))
    # cumulate dall'inizio del run → valori orari
    tp = np.clip(np.diff(F.pop('TOT_PREC'), axis=0), 0, None)
    sn = np.clip(np.diff(F.pop('SNOW_GSP') + F.pop('SNOW_CON'), axis=0), 0, None)
    G = {k: v[1:] for k, v in F.items()}
    G['TOT_PREC'], G['SNOW'] = tp, sn
    return {'modello': 'iconeu', 'run': run, 'ore': ore, 'lat': la[sel], 'lon': lo[sel], 'F': G, 'hsurf': hs, 'vmax_oltre': vmax_oltre, 'quota': quota}


# ---------------------------------------------------------------- ECMWF IFS (dati aperti, 0,25°), giorni oltre le 72 ore
# copie dei dati aperti ECMWF: prima il mirror di Google (più veloce e stabile), poi il server ECMWF
ECM_COPIE = ['https://storage.googleapis.com/ecmwf-open-data', 'https://data.ecmwf.int/forecasts']
ECM = ECM_COPIE[0]
PASSI_ECM = list(range(0, 145, 3)) + list(range(150, 169, 6))      # da 0: serve anche al confronto tra modelli
PARAM_ECM = ['2t', '2d', '10u', '10v', 'tp', 'sf', 'tcc', 'mucape', 'sd', 'msl']    # più la raffica: 10fg, 10fg3 o 10fg6 secondo il passo

def scarica_pezzo(url, inizio, lunghezza, dest, tentativi=4):
    import urllib.request
    for k in range(tentativi):
        try:
            req = urllib.request.Request(url, headers={**UA, 'Range': f'bytes={inizio}-{inizio + lunghezza - 1}'})
            with urllib.request.urlopen(req, timeout=90) as r: b = r.read()
            if len(b) != lunghezza: raise IOError(f'ricevuti {len(b)} byte invece di {lunghezza}')
            with open(dest + '.tmp', 'wb') as f: f.write(b)
            os.replace(dest + '.tmp', dest); return dest
        except Exception as e:
            if k == tentativi - 1: raise
            log('  riprovo', url, e); time.sleep(5 * (k + 1))

def ultimo_run_ecmwf(prova=None):
    global ECM
    if prova:
        return dt.datetime.fromisoformat(json.load(open(os.path.join(prova, 'prova.json')))['ecmwf']).replace(tzinfo=dt.timezone.utc)
    oggi = dt.datetime.now(dt.timezone.utc).replace(minute=0, second=0, microsecond=0)
    for d in range(0, 3):
        for hh in (12, 0):
            run = (oggi - dt.timedelta(days=d)).replace(hour=hh)
            if run > oggi: continue
            for copia in ECM_COPIE:
                u = f"{copia}/{run:%Y%m%d}/{run:%H}z/ifs/0p25/oper/{run:%Y%m%d%H}0000-{PASSI_ECM[-1]}h-oper-fc.index"
                try:
                    scarica(u, tentativi=1)
                    ECM = copia; return run
                except Exception: pass
    raise RuntimeError('nessun run ECMWF completo')

def carica_ecmwf(cartella, run, prova=None):
    """Scarica solo i campi utili (con l'indice di ogni file) e li porta a passo orario sull'Italia."""
    import eccodes
    os.makedirs(cartella, exist_ok=True)
    base = f"{ECM}/{run:%Y%m%d}/{run:%H}z/ifs/0p25/oper/{run:%Y%m%d%H}0000"
    altra = f"{[c for c in ECM_COPIE if c != ECM][0]}/{run:%Y%m%d}/{run:%H}z/ifs/0p25/oper/{run:%Y%m%d%H}0000"
    def indice(s):
        if prova: return open(os.path.join(prova, 'ecmwf', f'{s}h.index')).read()
        try: return scarica(f'{base}-{s}h-oper-fc.index').decode()
        except Exception:
            return scarica(f'{altra}-{s}h-oper-fc.index').decode()
    def pezzo(s, nome, j):
        p = os.path.join(cartella, f'{s:03d}_{nome}.grib2')
        if os.path.exists(p): return p
        if prova:
            with open(os.path.join(prova, 'ecmwf', f'{s}h.grib2'), 'rb') as f:
                f.seek(j['_offset']); open(p, 'wb').write(f.read(j['_length']))
            return p
        try: return scarica_pezzo(f'{base}-{s}h-oper-fc.grib2', j['_offset'], j['_length'], p, tentativi=2)
        except Exception:
            return scarica_pezzo(f'{altra}-{s}h-oper-fc.grib2', j['_offset'], j['_length'], p)
    lavori = []
    for s in PASSI_ECM:
        try:
            for riga in indice(s).strip().splitlines():
                j = json.loads(riga)
                par = j.get('param', '')
                if j.get('levtype') == 'pl':        # solo per le mappe della sezione Modelli
                    if par in ('t', 'gh') and str(j.get('levelist')) in ('850', '500') and not (par == 'gh' and str(j.get('levelist')) == '850'):
                        lavori.append((s, f"{par}{j.get('levelist')}", j))
                    continue
                if j.get('levtype') != 'sfc': continue
                if par in PARAM_ECM: lavori.append((s, par, j))
                elif par.startswith('10fg'): lavori.append((s, 'raffica', j))
        except Exception as e:
            log('  ECMWF: indice mancante', s, e)
    def prova_pezzo(x):
        try: pezzo(*x)
        except Exception as e: log('  ECMWF non scaricato', x[0], x[1], e)
    with ThreadPoolExecutor(6) as ex: list(ex.map(prova_pezzo, lavori))
    lat = lon = sel = None; V = {}
    for s, nome, _ in lavori:
        p = os.path.join(cartella, f'{s:03d}_{nome}.grib2')
        if not os.path.exists(p): continue
        with open(p, 'rb') as f:
            h = eccodes.codes_grib_new_from_file(f)
            try:
                if lat is None:
                    g = lambda k: eccodes.codes_get(h, k)
                    ni, nj = g('Ni'), g('Nj'); di, dj = g('iDirectionIncrementInDegrees'), g('jDirectionIncrementInDegrees')
                    la1, lo1 = g('latitudeOfFirstGridPointInDegrees'), g('longitudeOfFirstGridPointInDegrees')
                    su = g('jScansPositively')
                    lats = la1 + (np.arange(nj) * dj if su else -np.arange(nj) * dj)
                    lons = (lo1 + np.arange(ni) * di + 180) % 360 - 180
                    LO, LA = np.meshgrid(lons, lats); LA, LO = LA.ravel(), LO.ravel()
                    sel = np.where((LA >= ITALIA[0]) & (LA <= ITALIA[1]) & (LO >= ITALIA[2]) & (LO <= ITALIA[3]))[0]
                    lat, lon = LA[sel].astype(np.float32), LO[sel].astype(np.float32)
                V.setdefault(nome, {})[s] = eccodes.codes_get_values(h)[sel].astype(np.float32)
            finally:
                eccodes.codes_release(h)
    if lat is None: raise RuntimeError('nessun campo ECMWF letto')
    n = len(lat); passi = PASSI_ECM; ore = list(range(passi[0] + 1, passi[-1] + 1))
    nan = np.full(n, np.nan, np.float32)
    def serie(nome): return np.stack([V.get(nome, {}).get(s, nan) for s in passi])
    F = {}
    for nome in ('2t', '2d', '10u', '10v', 'tcc', 'mucape', 'sd', 'msl', 't850', 't500', 'gh500'):
        X = serie(nome); F[nome] = np.stack([interpola(X, passi, h) for h in ore])
    for nome in ('tp', 'sf'):        # cumulate dall'inizio (metri) → mm all'ora, divisi in parti uguali nell'intervallo
        X = serie(nome) * 1000.0
        F[nome] = np.stack([np.clip(X[k] - X[k - 1], 0, None) / (passi[k] - passi[k - 1]) for h in ore for k in [np.searchsorted(passi, h)]])
    X = serie('raffica'); F['raffica'] = np.stack([X[np.searchsorted(passi, h)] for h in ore])
    if np.nanmax(F['tcc']) <= 1.01: F['tcc'] = F['tcc'] * 100
    log('  ECMWF: celle in Italia', n, '· campi', len(lavori))
    dur = np.array([passi[np.searchsorted(passi, h)] - passi[np.searchsorted(passi, h) - 1] for h in ore], np.float32)
    return {'modello': 'ecmwf', 'run': run, 'ore': ore, 'lat': lat, 'lon': lon, 'F': F, 'dur': dur}

def calcola_ecmwf(M, aree, A, N, raffiche_eu=None):
    """Come per ICON, ma su una griglia più rada. Raffiche da ICON-EU finché ci sono, poi da ECMWF."""
    F = M['F']; T = len(M['ore'])
    t2 = F['2t'] - 273.15; td = F['2d'] - 273.15; u, v = F['10u'], F['10v']
    P = F['tp']; SN = np.minimum(F['sf'], P); tcc = F['tcc']; sd = F['sd'] * 1000 / 250.0
    vel = np.hypot(u, v) * 3.6; raf = F['raffica'] * 3.6
    # zero termico stimato dalle temperature a 850 e 500 hPa (ECMWF non lo pubblica tra i dati aperti):
    # sopra 850 hPa (circa 1500 m) si interpola fino a 500 hPa, sotto si usa un calo di 6,5 °C ogni 1000 m
    try:
        t8 = F['t850'] - 273.15; t5 = F['t500'] - 273.15; z5 = F['gh500']
        if np.nanmedian(z5) > 20000: z5 = z5 / 9.80665
        zt = np.where(t8 > 0, 1500 + t8 * (z5 - 1500) / np.maximum(t8 - t5, 1), 1500 + t8 / 0.0065)
        zt = np.clip(zt, 0, 5500)
    except Exception:
        zt = None
    # ECMWF dà la pioggia ogni 3 o 6 ore, qui divisa in parti uguali: un punto "ha pioggia" se nel suo passo
    # ne cadono almeno SOGLIA_P mm (con la soglia oraria, 0,5 mm in 3 ore risultavano asciutti)
    dur = M.get('dur'); Pp = P * dur[:, None] if dur is not None and len(dur) == len(P) else P
    Pw = massimo_mobile(Pp) >= SOGLIA_P
    tempi = np.array([(M['run'] + dt.timedelta(hours=h)).timestamp() for h in M['ore']])
    if raffiche_eu is not None:
        pos = {float(t): k for k, t in enumerate(raffiche_eu['tempi'])}
        jj = np.array([pos.get(float(t), -1) for t in tempi])
    out = []
    for i, a in enumerate(aree):
        ia, inn = A[i], N[i]
        if len(ia) == 0: out.append(None); continue
        if len(inn) == 0: inn = ia
        med = lambda X: np.median(X[:, ia], axis=1)
        r = {}
        r['temperature_2m'] = med(t2); r['dew_point_2m'] = np.minimum(med(td), r['temperature_2m'])
        r['wind_speed_10m'] = med(vel)
        r['wind_direction_10m'] = dir_vento(np.nanmean(u[:, ia], 1), np.nanmean(v[:, ia], 1))
        r['precipitation'] = med(P); r['snowfall'] = med(SN) * 0.7; r['snow_depth'] = med(sd)
        r['cloud_cover'] = med(tcc)
        r['precipitation_probability'] = np.where(np.isfinite(r['precipitation']), np.mean(Pw[:, inn], axis=1) * 100, np.nan)   # senza pioggia, niente probabilità
        r['precipitation_high'] = np.percentile(P[:, inn], 90, axis=1)
        cape = np.percentile(F['mucape'][:, inn], 90, axis=1); r['cape'] = cape
        if zt is not None: r['freezing_level_height'] = med(zt)
        g = med(raf)
        if raffiche_eu is not None:
            e = raffiche_eu['X'][i]; ge = np.where(jj >= 0, e[np.clip(jj, 0, None)], np.nan)
            g = np.where(np.isfinite(ge), ge, g)
        r['wind_gusts_10m'] = np.fmax(g, r['wind_speed_10m'] * 1.3)
        fn = np.where(r['precipitation'] > 0.05, med(SN) / np.maximum(r['precipitation'], 1e-6), 0)
        nebbia = (r['temperature_2m'] - r['dew_point_2m'] <= 0.5) & (r['wind_speed_10m'] < 8) & (r['precipitation'] < 0.1)
        temporale = (np.nan_to_num(cape) >= 800) & (r['precipitation'] >= 0.5)
        # niente probabilità di temporale per ECMWF: sulla sua griglia sarebbe solo una stima fissa, non una probabilità
        r['weather_code'] = codice_tempo(r['precipitation'], fn, r['cloud_cover'], nebbia, temporale, np.nan_to_num(cape) >= 300).astype(float)
        out.append(r)
    return out


# ---------------------------------------------------------------- GFS (NOAA, pubblico dominio), per il confronto tra modelli
GFS = 'https://noaa-gfs-bdp-pds.s3.amazonaws.com'
PASSI_GFS = list(range(0, 169, 3))
CAMPI_GFS = {'TMP:2 m above ground': 't2', 'APCP:surface': 'pr', 'GUST:surface': 'gu',
             # solo per le mappe della sezione Modelli
             'PRMSL:mean sea level': 'msl', 'TCDC:entire atmosphere': 'tcc', 'UGRD:10 m above ground': 'u10', 'VGRD:10 m above ground': 'v10',
             'TMP:850 mb': 't850', 'TMP:500 mb': 't500', 'HGT:500 mb': 'gh500'}

def interpola(X, passi, h):
    """valore all'ora h tra due passi del modello (sul passo esatto, il suo valore)."""
    k = int(np.searchsorted(passi, h)); w = (h - passi[k - 1]) / (passi[k] - passi[k - 1])
    return X[k] if w >= 1 else X[k - 1] + (X[k] - X[k - 1]) * w

def ultimo_run_gfs(prova=None):
    if prova:
        P = json.load(open(os.path.join(prova, 'prova.json')))
        return dt.datetime.fromisoformat(P['gfs']).replace(tzinfo=dt.timezone.utc) if 'gfs' in P else None
    oggi = dt.datetime.now(dt.timezone.utc).replace(minute=0, second=0, microsecond=0)
    for k in range(0, 8):
        run = (oggi - dt.timedelta(hours=6 * k)).replace(hour=(oggi - dt.timedelta(hours=6 * k)).hour // 6 * 6)
        try:
            scarica(f"{GFS}/gfs.{run:%Y%m%d}/{run:%H}/atmos/gfs.t{run:%H}z.pgrb2.0p25.f{PASSI_GFS[-1]:03d}.idx", tentativi=1)
            return run
        except Exception:
            pass
    raise RuntimeError('nessun run GFS completo')

def carica_gfs(cartella, run, prova=None):
    import eccodes
    os.makedirs(cartella, exist_ok=True)
    base = f"{GFS}/gfs.{run:%Y%m%d}/{run:%H}/atmos/gfs.t{run:%H}z.pgrb2.0p25"
    lavori = []
    for s_ in PASSI_GFS:
        try:
            idx = open(os.path.join(prova, 'gfs', f'f{s_:03d}.idx')).read() if prova else scarica(f'{base}.f{s_:03d}.idx').decode()
            R = [r.split(':') for r in idx.strip().splitlines()]
            for k, r in enumerate(R):
                chiave = f'{r[3]}:{r[4]}'
                if chiave in CAMPI_GFS:
                    # nei file GFS ci sono due APCP: quella del blocco di 6 ore ("6-9 hour acc fcst")
                    # e quella dall'inizio della corsa ("0-5 day acc fcst"); la seconda, presa per sbaglio,
                    # moltiplicava la pioggia. Si tiene solo il blocco che finisce su questo passo.
                    if chiave == 'APCP:surface':
                        mm = re.match(r'(\d+)-(\d+) hour acc', r[5])
                        if not mm or int(mm.group(2)) != s_ or s_ - int(mm.group(1)) > 6: continue
                    ini = int(r[1]); fine = int(R[k + 1][1]) if k + 1 < len(R) else None
                    lavori.append((s_, CAMPI_GFS[chiave], ini, fine, r[5]))
        except Exception as e:
            log('  GFS: indice mancante', s_, e)
    def prendi(x):
        s_, nome, ini, fine, _ = x
        p = os.path.join(cartella, f'{s_:03d}_{nome}.grib2')
        if os.path.exists(p): return
        try:
            if prova:
                with open(os.path.join(prova, 'gfs', f'f{s_:03d}.grib2'), 'rb') as f:
                    f.seek(ini); open(p, 'wb').write(f.read((fine - ini) if fine else -1))
            else:
                if fine is None: raise IOError('ultimo campo del file senza lunghezza')
                scarica_pezzo(f'{base}.f{s_:03d}', ini, fine - ini, p)
        except Exception as e:
            log('  GFS non scaricato', s_, nome, e)
    with ThreadPoolExecutor(6) as ex: list(ex.map(prendi, lavori))
    lat = lon = sel = None; V = {}; acc = {}
    for s_, nome, _, _, desc in lavori:
        p = os.path.join(cartella, f'{s_:03d}_{nome}.grib2')
        if not os.path.exists(p): continue
        with open(p, 'rb') as f:
            h = eccodes.codes_grib_new_from_file(f)
            try:
                if lat is None:
                    g = lambda k: eccodes.codes_get(h, k)
                    ni, nj = g('Ni'), g('Nj'); di, dj = g('iDirectionIncrementInDegrees'), g('jDirectionIncrementInDegrees')
                    la1, lo1 = g('latitudeOfFirstGridPointInDegrees'), g('longitudeOfFirstGridPointInDegrees')
                    lats = la1 + (np.arange(nj) * dj if g('jScansPositively') else -np.arange(nj) * dj)
                    lons = (lo1 + np.arange(ni) * di + 180) % 360 - 180
                    LO, LA = np.meshgrid(lons, lats); LA, LO = LA.ravel(), LO.ravel()
                    sel = np.where((LA >= ITALIA[0]) & (LA <= ITALIA[1]) & (LO >= ITALIA[2]) & (LO <= ITALIA[3]))[0]
                    lat, lon = LA[sel].astype(np.float32), LO[sel].astype(np.float32)
                val = eccodes.codes_get_values(h)[sel].astype(np.float32)
            finally:
                eccodes.codes_release(h)
        if nome == 'pr':
            # "0-6 hour acc fcst": cumulata da inizio intervallo, a blocchi di 6 ore
            m = re.match(r'(\d+)-(\d+) hour acc', desc)
            a0 = int(m.group(1)) if m else s_ - 3
            acc[(a0, s_)] = val
        else:
            V.setdefault(nome, {})[s_] = val
    if lat is None: raise RuntimeError('nessun campo GFS letto')
    n = len(lat); passi = PASSI_GFS; ore = list(range(passi[0] + 1, passi[-1] + 1)); nan = np.full(n, np.nan, np.float32)
    # pioggia per intervallo tra due passi successivi
    inc = {}
    for (a0, b), v in acc.items():
        prec = max([x for x in passi if x < b], default=None)
        if prec is None: continue
        inc[b] = v if a0 == prec else (v - acc[(a0, prec)] if (a0, prec) in acc else nan)
    def serie(nome): return np.stack([V.get(nome, {}).get(x, nan) for x in passi])
    F = {}
    for nome in ('t2', 'gu', 'msl', 'tcc', 'u10', 'v10', 't850', 't500', 'gh500'):
        X = serie(nome)
        F[nome] = np.stack([interpola(X, passi, h) for h in ore])
    F['pr'] = np.stack([np.clip(inc.get(passi[k], nan), 0, None) / (passi[k] - passi[k - 1]) for h in ore for k in [np.searchsorted(passi, h)]])
    log('  GFS: celle in Italia', n, '· campi', len(lavori))
    return {'modello': 'gfs', 'run': run, 'ore': ore, 'lat': lat, 'lon': lon, 'F': F}

def calcola_gfs(M, aree, A):
    F = M['F']; t2 = F['t2'] - 273.15; P = F['pr']; G = F['gu'] * 3.6; out = []
    for i in range(len(aree)):
        ia = A[i]
        if len(ia) == 0: out.append(None); continue
        out.append({'temperature_2m': np.median(t2[:, ia], 1), 'precipitation': np.median(P[:, ia], 1), 'wind_gusts_10m': np.median(G[:, ia], 1)})
    return out

# ---------------------------------------------------------------- calcoli per area
def massimo_mobile(P):
    """massimo su ora precedente, ora, ora successiva (per tollerare errori di tempo)."""
    Q = P.copy(); Q[1:] = np.fmax(Q[1:], P[:-1]); Q[:-1] = np.fmax(Q[:-1], P[1:]); return Q

def dir_vento(u, v):
    return (np.degrees(np.arctan2(-u, -v)) + 360) % 360

def bulbo_umido(t, td):
    """Temperatura di bulbo umido (°C), formula di Stull (2011) da T e umidità relativa."""
    es = lambda x: np.exp(17.625 * x / (243.04 + x))
    rh = np.clip(100 * es(td) / es(t), 1, 100)
    return (t * np.arctan(0.151977 * np.sqrt(rh + 8.313659)) + np.arctan(t + rh) - np.arctan(rh - 1.676331)
            + 0.00391838 * rh ** 1.5 * np.arctan(0.023101 * rh) - 4.686035)

def codice_tempo(p, frazione_neve, tcc, nebbia, temporale, rovesci, forte=None):
    """Codici WMO come quelli di Open-Meteo, dai valori già mediati sull'area.
    In più: 4 coperto, 96 temporale forte (come nei simboli del sito)."""
    c = np.where(tcc < 12, 0, np.where(tcc < 35, 1, np.where(tcc < 65, 2, np.where(tcc < 90, 3, 4))))
    c = np.where(nebbia, 45, c)
    pioggia = np.where(p < 1, 61, np.where(p < 4, 63, 65))
    # rovesci solo con pioggia intensa (almeno 2 mm in un'ora): con meno resta pioggia debole o moderata
    pioggia = np.where(rovesci & (p >= 2), np.where(p < 6, 81, 82), pioggia)
    neve = np.where(p < 0.5, 71, np.where(p < 2, 73, 75))
    prec = np.where(frazione_neve >= .8, neve, np.where(frazione_neve >= .2, 68, pioggia))
    c = np.where(p >= 0.1, prec, c)
    c = np.where(temporale & (p >= 0.3), 95, c)
    if forte is not None: c = np.where((c == 95) & forte, 96, c)
    return c

LISCIA_KM = 12.0   # lato della finestra di media spaziale per la pioggia di ICON-2I

def liscia(P, lat, lon, lato_km=LISCIA_KM):
    """Media mobile spaziale (finestra quadrata di circa lato_km) di un campo (tempi, celle) su griglia regolare.
    Le celle selezionate formano un rettangolo della griglia lat/lon; se non è così il campo resta com'è."""
    ula, ulo = np.unique(lat), np.unique(lon)
    if len(ula) * len(ulo) != len(lat) or len(ula) < 3 or len(ulo) < 3: return P
    ny, nx = len(ula), len(ulo)
    dla, dlo = abs(float(ula[1] - ula[0])), abs(float(ulo[1] - ulo[0]))
    hy = max(1, int(round(lato_km / 2 / 111.0 / dla)))
    hx = max(1, int(round(lato_km / 2 / (111.0 * math.cos(math.radians(42))) / dlo)))
    out = np.empty_like(P)
    for t in range(P.shape[0]):
        g = P[t].reshape(ny, nx).astype(np.float64)
        ok = np.isfinite(g); v = np.where(ok, g, 0.0)
        def somma(X):
            S = np.zeros((ny + 1, nx + 1)); S[1:, 1:] = X.cumsum(0).cumsum(1)
            y0 = np.clip(np.arange(ny) - hy, 0, ny); y1 = np.clip(np.arange(ny) + hy + 1, 0, ny)
            x0 = np.clip(np.arange(nx) - hx, 0, nx); x1 = np.clip(np.arange(nx) + hx + 1, 0, nx)
            return S[y1][:, x1] - S[y0][:, x1] - S[y1][:, x0] + S[y0][:, x0]
        n = somma(ok.astype(np.float64))
        m = np.where(n > 0, somma(v) / np.maximum(n, 1), np.nan)
        out[t] = np.where(ok, m, np.nan).ravel().astype(P.dtype)
    return out

def calcola(M, aree, A, N, extra=None, mh=None):
    """Serie orarie per area. extra: per ICON-2I, grandezze prese da ICON-EU (raffiche, zero termico, temporali)."""
    m = M['modello']; F = M['F']; T = len(M['ore'])
    if m == 'icon2i':
        t2 = F['t2m'] - 273.15; td = F['td2m'] - 273.15; u, v = F['u10'], F['v10']
        P = np.clip(F['tp'], 0, None); tcc = F['tcc']; sd = F['sdwe'] / 250.0
        tw = bulbo_umido(t2, np.minimum(td, t2))
        fn = np.clip((1.5 - tw) / 1.0, 0, 1)                  # 1 = neve sotto 0,5 °C di bulbo umido
        SN = P * fn
        # pioggia e neve per le aree dal campo lisciato: su pochi punti a 2 km il valore cambia troppo da un punto all'altro
        Ps = liscia(P, M['lat'], M['lon']); SNs = Ps * fn
    else:
        t2 = F['T_2M'] - 273.15; td = F['TD_2M'] - 273.15; u, v = F['U_10M'], F['V_10M']
        P = F['TOT_PREC']; tcc = F['CLCT']; sd = F['H_SNOW']; SN = np.minimum(F['SNOW'], P)
        fn = np.where(P > 0.05, SN / np.maximum(P, 1e-6), 0)
        Ps, SNs = P, SN
    vel = np.hypot(u, v) * 3.6
    Pw = massimo_mobile(P) >= SOGLIA_P
    if mh is not None:   # temporale: codice del tempo ≥ 95 oppure indice di fulminazione alto, con ±1 ora di tolleranza
        ts_mh = massimo_mobile(((np.nan_to_num(mh['ww']) >= 95) | (np.nan_to_num(mh['lpi']) >= 5)).astype(np.float32))
    out = []
    for i, a in enumerate(aree):
        ia, inn = A[i], N[i]
        if len(ia) == 0: out.append(None); continue
        if len(inn) == 0: inn = ia
        med = lambda X: np.median(X[:, ia], axis=1)
        r = {}
        r['temperature_2m'] = med(t2); r['dew_point_2m'] = np.minimum(med(td), r['temperature_2m'])
        r['wind_speed_10m'] = med(vel)
        r['wind_direction_10m'] = dir_vento(np.nanmean(u[:, ia], 1), np.nanmean(v[:, ia], 1))
        r['precipitation'] = med(Ps)
        r['snowfall'] = med(SNs) * 0.7                                  # come Open-Meteo: cm con rapporto 7:1
        r['snow_depth'] = med(sd)
        r['cloud_cover'] = med(tcc)
        r['precipitation_probability'] = np.where(np.isfinite(r['precipitation']), np.mean(Pw[:, inn], axis=1) * 100, np.nan)   # senza pioggia, niente probabilità
        r['precipitation_high'] = np.percentile(P[:, inn], 90, axis=1)
        if m == 'iconeu':
            r['wind_gusts_10m'] = med(F['VMAX_10M']) * 3.6
            r['freezing_level_height'] = med(F['HZEROCL'])
            r['cape'] = np.percentile(F['CAPE_ML'][:, inn], 90, axis=1)
            ts = massimo_mobile((F['WW'] >= 95).astype(np.float32))
            r['thunderstorm_probability'] = np.mean(ts[:, inn], axis=1) * 100
            ww = F['WW'][:, ia].astype(int)
            r['weather_code'] = np.array([np.bincount(np.clip(x, 0, 99)).argmax() for x in ww], float)
        elif mh is not None:
            # campi nativi di ICON-2I da Meteo-Hub
            r['wind_gusts_10m'] = np.fmax(med(mh['gust']) * 3.6, r['wind_speed_10m'])
            r['freezing_level_height'] = med(mh['hzero'])
            sl = mh['snowlim'][:, ia]                                      # manca dove l'aria è tutta sopra o sotto zero
            r['snowfall_height'] = np.array([np.median(x[np.isfinite(x)]) if np.isfinite(x).any() else np.nan for x in sl])
            r['cape'] = np.percentile(mh['cape'][:, inn], 90, axis=1)
            r['thunderstorm_probability'] = np.mean(ts_mh[:, inn], axis=1) * 100
            r['lightning_potential'] = np.percentile(mh['lpi'][:, inn], 90, axis=1)
            for k, kk in (('clc_l', 'cloud_cover_low'), ('clc_m', 'cloud_cover_mid'), ('clc_h', 'cloud_cover_high')):
                r[kk] = med(mh[k])
            r['_ghi3'] = med(mh['ghi3'])
            ww = np.nan_to_num(mh['ww'][:, ia], nan=0).astype(int)
            wc = np.array([np.bincount(np.clip(x, 0, 99)).argmax() for x in ww], float)
            # il codice del modello per la nebbia e i temporali; per pioggia e neve l'intensità mediata sull'area
            fr = med(fn)
            nebbia = (wc == 45) | (wc == 48)
            tp = np.nan_to_num(r['thunderstorm_probability']) >= 30
            rov = np.nan_to_num(r['cape']) >= 300
            forte = (np.nan_to_num(r['precipitation_high']) >= 15) | ((np.nan_to_num(r['cape']) >= 1500) & (np.nan_to_num(r['thunderstorm_probability']) >= 50))
            r['weather_code'] = codice_tempo(r['precipitation'], fr, r['cloud_cover'], nebbia, tp, rov, forte).astype(float)
        else:
            e = extra[i] if extra else None
            for k in ('wind_gusts_10m', 'freezing_level_height', 'cape', 'thunderstorm_probability'):
                r[k] = e[k] if e is not None and k in e else np.full(T, np.nan)
            r['wind_gusts_10m'] = np.fmax(r['wind_gusts_10m'], r['wind_speed_10m'] * 1.3)
            nebbia = (r['temperature_2m'] - r['dew_point_2m'] <= 0.5) & (r['wind_speed_10m'] < 8) & (r['precipitation'] < 0.1)
            fr = med(fn)
            tp = np.nan_to_num(r['thunderstorm_probability']) >= 30
            rov = np.nan_to_num(r['cape']) >= 300
            r['weather_code'] = codice_tempo(r['precipitation'], fr, r['cloud_cover'], nebbia, tp, rov).astype(float)
        out.append(r)
    return out

# ---------------------------------------------------------------- scrittura
ARROT = {'temperature_2m': 1, 'dew_point_2m': 1, 'wind_speed_10m': 1, 'wind_direction_10m': 0, 'wind_gusts_10m': 0,
         'precipitation': 2, 'snowfall': 2, 'snow_depth': 3, 'cloud_cover': 0, 'precipitation_probability': 0,
         'precipitation_high': 1, 'freezing_level_height': -1, 'cape': -1, 'thunderstorm_probability': 0, 'weather_code': 0,
         'snowfall_height': -1, 'lightning_potential': 1, 'cloud_cover_low': 0, 'cloud_cover_mid': 0, 'cloud_cover_high': 0,
         'shortwave_radiation': 0, 'uv_index': 1, 'et0_fao_evapotranspiration': 2}
def lista(x, nd):
    out = []
    for v in x:
        if v is None or not np.isfinite(v): out.append(None)
        elif nd <= 0: out.append(int(round(float(v), nd)))
        else: out.append(round(float(v), nd))
    return out

# Grafica social di MeteoRoma: la previsione della corsa delle 12 UTC resta pubblicata per 24 ore
# (fino alla corsa delle 12 del giorno dopo), anche quando arrivano le corse successive.
SOCIALE = {'q-roma-qu-xiii-17'}   # Casalotti

def istantanea(dest, m, aid, doc, vecchio):
    """Salva dati/social/<modello>/<area>.json con la corsa delle 12; le ore di oggi già passate
    (prima dell'inizio della corsa) si prendono dal file della corsa precedente, se c'è."""
    try:
        h = doc['hourly']; t0 = h['time'][0]; oggi = t0[:10]
        if os.path.exists(vecchio):
            with open(vecchio) as f: old = json.load(f)['hourly']
            idx = [i for i, t in enumerate(old.get('time', [])) if t[:10] == oggi and t < t0]
            if idx:
                h = {k: ([old[k][i] for i in idx] + v if k in old else [None] * len(idx) + v) for k, v in h.items()}
        out = os.path.join(dest, 'social', m); os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, aid + '.json'), 'w') as f:
            json.dump({**doc, 'hourly': h}, f, separators=(',', ':'))
    except Exception as e:
        print('istantanea social non riuscita:', aid, e)

def scrivi(dest, M, aree, ris, quote, nmed, mappe=True, agg=None):
    run = M['run']; m = M['modello']
    tempi = [(run + dt.timedelta(hours=h)).astimezone(ROMA).strftime('%Y-%m-%dT%H:%M') for h in M['ore']]
    base = os.path.join(dest, m); os.makedirs(os.path.join(base, 'a'), exist_ok=True); os.makedirs(os.path.join(base, 'mappa'), exist_ok=True)
    gruppi = {}
    for a, r, q, n in zip(aree, ris, quote, nmed):
        if r is None: continue
        h = {'time': tempi}
        for k, nd in ARROT.items():
            if k in r: h[k] = lista(r[k], nd)
        doc = {'run': run.strftime('%Y-%m-%dT%H:%MZ'), 'modello': m, 'n': int(n), 'raggio_km': RAGGIO[m], 'hourly': h}
        if q: doc['quota'] = q
        if M.get('stimate'): doc['stimate'] = [tempi[i] for i, h_ in enumerate(M['ore']) if h_ in M['stimate']]
        if agg and agg.get(a['id']): doc.update(agg[a['id']])
        if a['id'] in SOCIALE and run.hour == 12: istantanea(dest, m, a['id'], doc, os.path.join(base, 'a', a['id'] + '.json'))
        with open(os.path.join(base, 'a', a['id'] + '.json'), 'w') as f:
            json.dump(doc, f, separators=(',', ':'))
        if mappe and a['gruppo']: gruppi.setdefault(a['gruppo'], []).append((a, r))
    # file delle mappe: per ogni provincia e ogni città divisa in zone
    for g, L in gruppi.items():
        v = {}
        for a, r in L:
            v[a['id']] = [lista(r['temperature_2m'], 1), lista(r['precipitation'], 1), lista(r['weather_code'], 0),
                          lista(r['wind_speed_10m'], 0), lista(r['wind_direction_10m'], 0), lista(r['wind_gusts_10m'], 0)]
        with open(os.path.join(base, 'mappa', g + '.json'), 'w') as f:
            json.dump({'run': run.strftime('%Y-%m-%dT%H:%MZ'), 'time': tempi, 'campi': ['t', 'p', 'c', 'v', 'd', 'g'], 'aree': v}, f, separators=(',', ':'))

def campi_modello(dest, M, Fmh=None, quota=None):
    """mappe su tutta Italia per la sezione Modelli del sito (vedi campi.py)."""
    try:
        import campi
        m = M['modello']; F = M['F']; kmh = lambda x: x * 3.6; hpa = lambda x: x / 100.0
        if m == 'icon2i':
            t2 = F['t2m'] - 273.15; P = np.clip(F['tp'], 0, None)
            tw = bulbo_umido(t2, np.minimum(F['td2m'] - 273.15, t2))
            S = {'t': (t2, 'istante'), 'p': (P, 'somma'), 'n': (P * np.clip((1.5 - tw) / 1.0, 0, 1) * 0.7, 'somma'),
                 'c': (F['tcc'], 'istante'), 'w': ((kmh(F['u10']), kmh(F['v10'])), 'istante')}
            if Fmh is not None and 'gust' in Fmh: S['g'] = (kmh(Fmh['gust']), 'massimo')
            if quota:          # dai livelli del modello (radiosondaggi), ogni 6 ore
                pos = {h: i for i, h in enumerate(M['ore'])}
                for k, nome in (('t850', 't8'), ('t500', 't5')):
                    X = np.full((len(M['ore']), len(M['lat'])), np.nan, np.float32)
                    for j, h in enumerate(quota['passi']):
                        if h in pos and quota[k].shape[1] == X.shape[1]: X[pos[h]] = quota[k][j] - 273.15
                    if np.isfinite(X).any(): S[nome] = (X, 'istante')
            ris = None
        elif m == 'iconeu':
            S = {'t': (F['T_2M'] - 273.15, 'istante'), 'p': (F['TOT_PREC'], 'somma'), 'n': (np.minimum(F['SNOW'], F['TOT_PREC']) * 0.7, 'somma'),
                 'c': (F['CLCT'], 'istante'), 'w': ((kmh(F['U_10M']), kmh(F['V_10M'])), 'istante'), 'm': (hpa(F['PMSL']), 'istante'),
                 'g': (kmh(F['VMAX_10M']), 'massimo')}
            Q = M.get('quota', {})
            if 'T@85000' in Q: S['t8'] = (Q['T@85000'] - 273.15, 'istante')
            if 'T@50000' in Q: S['t5'] = (Q['T@50000'] - 273.15, 'istante')
            if 'FI@50000' in Q: S['z5'] = (Q['FI@50000'] / 98.0665, 'istante')
            ris = 0.0625
        elif m == 'ecmwf':
            S = {'t': (F['2t'] - 273.15, 'istante'), 'p': (F['tp'], 'somma'), 'n': (F['sf'] * 0.7, 'somma'), 'c': (F['tcc'], 'istante'),
                 'w': ((kmh(F['10u']), kmh(F['10v'])), 'istante')}
            if 'msl' in F: S['m'] = (hpa(F['msl']), 'istante')
            if 'raffica' in F: S['g'] = (kmh(F['raffica']), 'massimo')
            ris = 0.25
        else:
            S = {'t': (F['t2'] - 273.15, 'istante'), 'p': (F['pr'], 'somma')}
            if 'tcc' in F: S['c'] = (F['tcc'], 'istante')
            if 'u10' in F: S['w'] = ((kmh(F['u10']), kmh(F['v10'])), 'istante')
            if 'msl' in F: S['m'] = (hpa(F['msl']), 'istante')
            if 'gu' in F: S['g'] = (kmh(F['gu']), 'massimo')
            ris = 0.25
        if m in ('ecmwf', 'gfs'):
            if 't850' in F: S['t8'] = (F['t850'] - 273.15, 'istante')
            if 't500' in F: S['t5'] = (F['t500'] - 273.15, 'istante')
            if 'gh500' in F: S['z5'] = (F['gh500'] / 10.0, 'istante')
        campi.scrivi(dest, M, S, ris, log)
    except Exception as e:
        log('  campi per la sezione Modelli non scritti:', m if 'm' in dir() else '', e)

DEM = 'https://copernicus-dem-90m.s3.amazonaws.com'
def nome_dem(la, lo):
    n = f"Copernicus_DSM_COG_30_{'N' if la >= 0 else 'S'}{abs(la):02d}_00_{'E' if lo >= 0 else 'W'}{abs(lo):03d}_00_DEM"
    return f'{DEM}/{n}/{n}.tif'

def quote_dem(cache, aree, impr, passo=3, locale=None):
    """Quota min/mediana/max di ogni area dal Copernicus DEM GLO-90 (pixel dentro il confine).
    Si calcola una volta sola e si conserva nella cache. passo=3: un pixel ogni 3 (circa 270 m)."""
    f = os.path.join(cache, f'quote_dem_{impr}.json')
    if os.path.exists(f):
        Q = json.load(open(f))
        if len(Q) == len(aree): return Q
    import tifffile
    from shapely.geometry import Polygon, MultiPolygon
    from shapely import contains_xy, prepare
    cart = os.path.join(cache, 'dem'); os.makedirs(cart, exist_ok=True)
    riquadri = set()
    for a in aree:
        for p in a['poly']:
            xs = [x for x, y in p[0]]; ys = [y for x, y in p[0]]
            for la in range(math.floor(min(ys)), math.floor(max(ys)) + 1):
                for lo in range(math.floor(min(xs)), math.floor(max(xs)) + 1): riquadri.add((la, lo))
    def prendi(t):
        p = os.path.join(cart, f'{t[0]}_{t[1]}.tif')
        if os.path.exists(p): return t, p
        if locale:   # prova: riquadri finti in una cartella
            q = os.path.join(locale, f'{t[0]}_{t[1]}.tif')
            return t, (q if os.path.exists(q) else None)
        try: return t, scarica(nome_dem(*t), p)
        except Exception as e:
            log('  DEM assente', t, str(e)[:60]); return t, None      # riquadri di solo mare non esistono
    t0 = time.time()
    with ThreadPoolExecutor(8) as ex: file = dict(ex.map(prendi, sorted(riquadri)))
    log(f'  DEM: {sum(1 for v in file.values() if v)} riquadri in {time.time()-t0:.0f} s')
    griglie = {}
    def griglia(t):
        if t not in griglie:
            p = file.get(t)
            if not p: griglie[t] = None
            else:
                z = tifffile.imread(p).astype(np.float32)
                ny, nx = z.shape
                z = z[::passo, ::passo]
                lats = t[0] + 1 - (np.arange(0, ny, passo) + 0.5) / ny
                lons = t[1] + (np.arange(0, nx, passo) + 0.5) / nx
                griglie[t] = (z, lats, lons)
        return griglie[t]
    Q = []
    for a in aree:
        zs = []
        polys = []
        for p in a['poly']:
            try:
                g = Polygon(p[0], p[1:])
                polys.append(g if g.is_valid else g.buffer(0))
            except Exception: pass
        if not polys: Q.append(None); continue
        g = MultiPolygon([q for p in polys for q in (p.geoms if hasattr(p, 'geoms') else [p])]); prepare(g)
        x0, y0, x1, y1 = g.bounds
        for la in range(math.floor(y0), math.floor(y1) + 1):
            for lo in range(math.floor(x0), math.floor(x1) + 1):
                G = griglia((la, lo))
                if G is None: continue
                z, lats, lons = G
                ri = np.where((lats >= y0) & (lats <= y1))[0]; ci = np.where((lons >= x0) & (lons <= x1))[0]
                if not len(ri) or not len(ci): continue
                LO, LA = np.meshgrid(lons[ci], lats[ri])
                dentro = contains_xy(g, LO.ravel(), LA.ravel())
                v = z[np.ix_(ri, ci)].ravel()[dentro]
                zs.append(v[v > -100])
        z = np.concatenate(zs) if zs else np.zeros(0)
        if not len(z):   # area più piccola di un pixel campionato: il pixel più vicino al centro
            c = g.representative_point(); G = griglia((math.floor(c.y), math.floor(c.x)))
            if G is not None:
                zz, lats, lons = G; z = np.array([zz[np.abs(lats - c.y).argmin(), np.abs(lons - c.x).argmin()]])
        Q.append({'min': int(round(float(z.min()))), 'med': int(round(float(np.median(z)))), 'max': int(round(float(z.max())))} if len(z) else None)
    json.dump(Q, open(f, 'w'))
    if not locale: import shutil; shutil.rmtree(cart, ignore_errors=True)       # i riquadri non servono più
    return Q

def centro_area(ar):
    if ar.get('pt'): return ar['pt']
    xs = [x for p in ar['poly'] for x, y in p[0]]; ys = [y for p in ar['poly'] for x, y in p[0]]
    return (sum(ys) / len(ys), sum(xs) / len(xs)) if xs else (42.0, 12.5)

def passato_aggiorna(cache, impr, aree, run, ore, ris, tieni=96, prime=12, lungo=360):
    """Conserva pioggia ed evapotraspirazione delle prime ore di ogni run ICON-2I (le più affidabili)
    e restituisce, per ogni area, le ore già trascorse prima dell'inizio del run."""
    f = os.path.join(cache, f'passato_{impr}.npz')
    D = {}
    if os.path.exists(f):
        with np.load(f) as z:
            if z['P'].shape[0] == len(aree):
                for k, t in enumerate(z['tempi']): D[int(t)] = (z['P'][:, k], z['E'][:, k])
    nan = np.full(len(aree), np.nan, np.float32)
    for k, h in enumerate(ore[:prime]):
        t = int((run + dt.timedelta(hours=h)).timestamp())
        P = np.array([r['precipitation'][k] if r is not None else np.nan for r in ris], np.float32)
        E = np.array([r['et0_fao_evapotranspiration'][k] if r is not None and 'et0_fao_evapotranspiration' in r else np.nan for r in ris], np.float32)
        D[t] = (P, E)
    t0 = int(run.timestamp())
    # si conservano 15 giorni: ora per ora si mandano gli ultimi 4, per gli altri basta la somma (serve ai funghi)
    tempi = sorted(t for t in D if t0 - lungo * 3600 < t <= t0 + prime * 3600)
    np.savez_compressed(f, tempi=np.array(tempi), P=np.stack([D[t][0] for t in tempi], 1) if tempi else np.zeros((len(aree), 0)),
                        E=np.stack([D[t][1] for t in tempi], 1) if tempi else np.zeros((len(aree), 0)))
    tutti = [t for t in tempi if t <= t0]
    vecchi = [t for t in tutti if t > t0 - tieni * 3600]
    if not vecchi: return [None] * len(aree)
    tl = [dt.datetime.fromtimestamp(t, dt.timezone.utc).astimezone(ROMA).strftime('%Y-%m-%dT%H:%M') for t in vecchi]
    out = []
    for i in range(len(aree)):
        p = [D[t][0][i] for t in vecchi]; e = [D[t][1][i] for t in vecchi]
        if not np.isfinite(p).any(): out.append(None); continue
        d = {'time': tl, 'precipitation': lista(p, 2)}
        if np.isfinite(e).any(): d['et0'] = lista(e, 2)
        q = np.array([D[t][0][i] for t in tutti], np.float32); ok = np.isfinite(q)
        d['p15'] = round(float(q[ok].sum()), 1); d['n15'] = int(ok.sum())
        out.append(d)
    return out

# ---------------------------------------------------------------- principale
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sito', required=True); ap.add_argument('--cache', required=True)
    ap.add_argument('--uscita', default=None); ap.add_argument('--prova', default=None)
    ap.add_argument('--forza', action='store_true')
    ap.add_argument('--forza-ens-icon', action='store_true')   # rielabora solo gli spaghi ICON-EU-EPS
    # si elabora a passi, ognuno pubblicato appena pronto: 'icon' (ICON-2I con radiosondaggi, ICON-EU),
    # 'globali' (ECMWF, GFS, mare WW3), 'spaghi' (ensemble); 'tutto' fa tutto insieme
    ap.add_argument('--parte', choices=['tutto', 'icon', 'globali', 'spaghi', 'modelli'], default='tutto')
    a = ap.parse_args()
    os.makedirs(a.cache, exist_ok=True)
    dest = a.uscita or os.path.join(a.cache, 'dati')
    os.makedirs(dest, exist_ok=True)
    stato_f = os.path.join(dest, 'stato.json')
    stato = json.load(open(stato_f)) if os.path.exists(stato_f) else {}

    # quali run sono disponibili
    if a.prova:
        P = json.load(open(os.path.join(a.prova, 'prova.json')))
        r2i = dt.datetime.fromisoformat(P['icon2i']).replace(tzinfo=dt.timezone.utc); u2i = os.path.join(a.prova, 'icon2i.grib')
        reu = dt.datetime.fromisoformat(P['iconeu']).replace(tzinfo=dt.timezone.utc); teu = None
    else:
        r2i, u2i = ultimo_run_2i()
        reu, teu = ultimo_run_eu()
    try: recm = ultimo_run_ecmwf(a.prova)
    except Exception as e: log('  ECMWF non disponibile:', e); recm = None
    log('run disponibili: ICON-2I', r2i, '· ICON-EU', reu, '· ECMWF', recm)
    nuovoecm = recm is not None and (a.forza or stato.get('ecmwf', {}).get('run') != recm.strftime('%Y-%m-%dT%H:%MZ'))
    try: rgfs = ultimo_run_gfs(a.prova)
    except Exception as e: log('  GFS non disponibile:', e); rgfs = None
    nuovogfs = rgfs is not None and (a.forza or stato.get('gfs', {}).get('run') != rgfs.strftime('%Y-%m-%dT%H:%MZ'))
    nuovo2i = a.forza or stato.get('icon2i', {}).get('run') != r2i.strftime('%Y-%m-%dT%H:%MZ')
    nuovoeu = a.forza or stato.get('iconeu', {}).get('run') != reu.strftime('%Y-%m-%dT%H:%MZ')
    # mare WW3 (Meteo-Hub ARCO): una corsa al giorno
    cl_ww3 = rww3 = None
    if os.environ.get('METEOHUB_USER') and os.environ.get('METEOHUB_ARCO_KEY'):
        try:
            import ww3
            cl_ww3 = ww3.WW3(os.environ['METEOHUB_USER'], os.environ['METEOHUB_ARCO_KEY'], log=log)
            rww3 = cl_ww3.ultima_corsa()[1]
        except Exception as e: log('  WW3 non disponibile:', e); cl_ww3 = None
    nuovoww3 = rww3 is not None and (a.forza or stato.get('ww3', {}).get('run') != rww3.strftime('%Y-%m-%dT%H:%MZ')
                                     or not os.path.exists(os.path.join(a.cache, 'mare_serie.npz')))
    log('WW3:', rww3, '(nuovo)' if nuovoww3 else '')
    # spaghi ensemble ECMWF (IFS ENS e AIFS ENS, dati aperti ECMWF): run delle 00 e delle 12
    rens = bens = None
    try:
        import ensemble
        rens, bens = ensemble.ultimo_run()
    except Exception as e: log('  ensemble ECMWF non disponibile:', e)
    nuovoens = rens is not None and (a.forza or stato.get('ens', {}).get('run') != rens.strftime('%Y-%m-%dT%H:%MZ'))
    log('ensemble ECMWF:', rens, '(nuovo)' if nuovoens else '')
    # spaghi GEFS (NOAA) e ICON-EU-EPS (DWD)
    altre_ens = {}
    for chiave in ('ens_gefs', 'ens_icon'):
        try:
            r_, b_ = ensemble.FONTI[chiave][0]()
            nuovo_ = a.forza or (a.forza_ens_icon and chiave == 'ens_icon') or stato.get(chiave, {}).get('run') != r_.strftime('%Y-%m-%dT%H:%MZ')
            log(f'{chiave}:', r_, '(nuovo)' if nuovo_ else '')
            if nuovo_: altre_ens[chiave] = (r_, b_)
        except Exception as e: log(f'  {chiave} non disponibile:', e)
    ecm_rinviato = False
    if a.parte in ('icon', 'globali', 'modelli'): nuovoens = False; altre_ens = {}
    if a.parte == 'icon':
        ecm_rinviato = nuovoecm; nuovoecm = nuovogfs = nuovoww3 = False
    if a.parte == 'globali': nuovo2i = nuovoeu = False
    if a.parte == 'spaghi': nuovo2i = nuovoeu = nuovoecm = nuovogfs = nuovoww3 = False
    log('parte:', a.parte)
    if not (nuovo2i or nuovoeu or nuovoecm or nuovogfs or nuovoww3 or nuovoens or altre_ens):
        log('niente di nuovo'); open(os.path.join(a.cache, 'NIENTE_DI_NUOVO'), 'w').close(); return
    if os.path.exists(os.path.join(a.cache, 'NIENTE_DI_NUOVO')): os.remove(os.path.join(a.cache, 'NIENTE_DI_NUOVO'))

    aree = carica_aree(a.sito)
    impr = impronta_aree(a.sito)
    log('aree', len(aree))
    f_extra = os.path.join(a.cache, f'extra_eu_{impr}.npz')
    # quote TINITALY (10 m), calcolate una volta e salvate nel repo; in mancanza, Copernicus DEM a 90 m
    fq = os.path.join(a.sito, 'pipeline', 'quote.json')
    quote = None
    if os.path.exists(fq):
        QQ = json.load(open(fq)); quote = [QQ['aree'].get(x['id']) for x in aree]
        log('quote da', QQ.get('fonte'), '·', sum(1 for q in quote if q), 'aree')
    if quote is None or sum(1 for q in quote if q) < 0.9 * len(aree):
      try: quote = quote_dem(a.cache, aree, impr, locale=os.path.join(a.prova, 'dem') if a.prova else None)
      except Exception as e:
        log('  quote non disponibili:', e); quote = quote or [None] * len(aree)
    adesso = lambda: dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%MZ')

    # ICON-EU: se c'è un run nuovo, oppure se manca il riassunto che serve a ICON-2I
    if nuovoeu or (nuovo2i and not os.path.exists(f_extra)):
        t0 = time.time()
        cart_eu = os.path.join(a.prova, 'iconeu') if a.prova else os.path.join(a.cache, 'grib_eu')
        Meu = carica_eu(cart_eu, reu, teu, prova=bool(a.prova))
        log('ICON-EU letto in %.0f s' % (time.time() - t0))
        Aeu, Neu = appartenenze_in_cache(a.cache, impr, 'iconeu', aree, Meu)
        ris_eu = calcola(Meu, aree, Aeu, Neu)
        scrivi(dest, Meu, aree, ris_eu, quote, [len(x) for x in Aeu])
        campi_modello(dest, Meu)
        # riassunto per ICON-2I: raffiche, zero termico, CAPE e temporali, ora per ora
        tempi = np.array([(reu + dt.timedelta(hours=h)).timestamp() for h in Meu['ore']])
        K = ('wind_gusts_10m', 'freezing_level_height', 'cape', 'thunderstorm_probability')
        X = np.full((len(aree), len(K), len(tempi)), np.nan, np.float32)
        for i2, r in enumerate(ris_eu):
            if r is not None:
                for k2, kk in enumerate(K): X[i2, k2] = r[kk]
        np.savez_compressed(f_extra, tempi=tempi, X=X)
        # raffiche orarie per ECMWF: ogni ora fino a 78 h, poi il massimo di ogni 3 ore fino a 120 h
        try:
            ore_r = list(Meu['ore']) + [h - k for h in ORE_RAFFICHE_EU for k in (2, 1, 0)]
            R2 = np.full((len(aree), len(ore_r)), np.nan, np.float32)
            no = len(Meu['ore'])
            for i2, r in enumerate(ris_eu):
                if r is None: continue
                R2[i2, :no] = r['wind_gusts_10m']
                if len(Aeu[i2]): R2[i2, no:] = np.repeat(np.median(Meu['vmax_oltre'][:, Aeu[i2]], axis=1) * 3.6, 3)
            np.savez_compressed(os.path.join(a.cache, f'raffiche_eu_{impr}.npz'),
                                tempi=np.array([(reu + dt.timedelta(hours=h)).timestamp() for h in ore_r]), X=R2)
        except Exception as e: log('  raffiche oltre 78 h non salvate:', e)
        stato['iconeu'] = {'run': reu.strftime('%Y-%m-%dT%H:%MZ'), 'fatto': adesso()}
        json.dump(stato, open(stato_f, 'w'))
        log('ICON-EU scritto')
        if not a.prova: import shutil; shutil.rmtree(cart_eu, ignore_errors=True)

    # ICON-2I
    if nuovo2i:
        t0 = time.time()
        if a.prova: f2i = u2i
        else:
            f2i = os.path.join(a.cache, 'icon2i.grib')
            log('scarico ICON-2I…'); scarica(u2i, f2i)
        M2 = carica_2i(f2i, r2i)
        if not a.prova: os.remove(f2i)
        log('ICON-2I letto in %.0f s, celle in Italia %d' % (time.time() - t0, len(M2['lat'])))
        A2, N2 = appartenenze_in_cache(a.cache, impr, 'icon2i', aree, M2)
        with np.load(f_extra) as Z: ZT, ZX = Z['tempi'], Z['X']      # una lettura sola: npz decomprime a ogni accesso
        pos = {float(t): k for k, t in enumerate(ZT)}
        idx = [pos.get((r2i + dt.timedelta(hours=h)).timestamp()) for h in M2['ore']]
        K = ('wind_gusts_10m', 'freezing_level_height', 'cape', 'thunderstorm_probability')
        extra = []
        ok = np.array([j is not None for j in idx]); jj = np.array([j if j is not None else 0 for j in idx])
        for i2 in range(len(aree)):
            extra.append({kk: np.where(ok, ZX[i2, k2, jj], np.nan) for k2, kk in enumerate(K)})
        # campi in più da Meteo-Hub (servono i segreti METEOHUB_USER e METEOHUB_PASSWORD)
        Fmh = Smh = None
        mh_prova = a.prova and os.path.exists(os.path.join(a.prova, 'mh_orari.grib'))
        if mh_prova or (os.environ.get('METEOHUB_USER') and os.environ.get('METEOHUB_PASSWORD')):
            try:
                t1 = time.time()
                import meteohub
                cl = None if mh_prova else meteohub.MeteoHub(os.environ['METEOHUB_USER'], os.environ['METEOHUB_PASSWORD'], log=log)
                Fmh, Smh = meteohub.carica(cl, r2i, M2['sel'], M2['ore'], A2, os.path.join(a.cache, 'grib_mh'), log=log,
                                           prova=a.prova if mh_prova else None)
                for k in ('gust', 'lpi'): riempi_ore(Fmh[k])
                for i in range(1, len(Fmh['ww'])):                       # codice del tempo: vale quello dell'ora prima
                    if M2['ore'][i] in M2['stimate'] and not np.isfinite(Fmh['ww'][i]).any(): Fmh['ww'][i] = Fmh['ww'][i - 1]
                stato['meteohub'] = {'run': r2i.strftime('%Y-%m-%dT%H:%MZ'), 'esito': 'ok', 'fatto': adesso()}
                log('Meteo-Hub: campi in più letti in %.0f s' % (time.time() - t1))
            except Exception as e:
                log('  Meteo-Hub non disponibile, uso ICON-EU per raffiche e temporali:', e)
                stato['meteohub'] = {'run': r2i.strftime('%Y-%m-%dT%H:%MZ'), 'esito': str(e)[:200], 'fatto': adesso()}
                Fmh = Smh = None
        ris2 = calcola(M2, aree, A2, N2, extra, mh=Fmh)
        agg = {}
        if Fmh is not None:
            import meteohub
            for i2, (ar, r) in enumerate(zip(aree, ris2)):
                if r is None: continue
                la, lo = centro_area(ar)
                q = quote[i2]['med'] if quote[i2] else 0
                ghi, uv, et0 = meteohub.radiazione_uv_et0(la, lo, q, r2i, M2['ore'], r.pop('_ghi3'), r['temperature_2m'],
                                                          r['dew_point_2m'], r['wind_speed_10m'])
                r['shortwave_radiation'], r['uv_index'], r['et0_fao_evapotranspiration'] = ghi, uv, et0
        # pioggia (ed evaporazione) delle ore passate: le prime ore di ogni run, conservate nella cache
        try:
            for ar, pa in zip(aree, passato_aggiorna(a.cache, impr, aree, r2i, M2['ore'], ris2)):
                if pa: agg.setdefault(ar['id'], {})['passato'] = pa
        except Exception as e: log('  pioggia passata non aggiornata:', e)
        scrivi(dest, M2, aree, ris2, quote, [len(x) for x in A2], agg=agg)
        # radiosondaggi sui livelli del modello, quadrati di 0,25° (file a parte, letti solo in Mappe e grafici)
        liv_prova = a.prova and os.path.exists(os.path.join(a.prova, 'mh_livelli_0.grib'))
        if Fmh is not None or liv_prova:
            try:
                t1 = time.time()
                import sondaggi
                Q, SQ = sondaggi.calcola(None if liv_prova else cl, r2i, M2, aree, centro_area, a.cache, os.path.join(a.cache, 'grib_liv'), log,
                                         prova=a.prova if liv_prova else None)
                sondaggi.scrivi(dest, r2i, Q, SQ, log)
                stato['sondaggi'] = {'run': r2i.strftime('%Y-%m-%dT%H:%MZ'), 'esito': 'ok', 'fatto': adesso()}
                log('radiosondaggi in %.0f s' % (time.time() - t1))
            except Exception as e:
                log('  radiosondaggi non calcolati:', e)
                stato['sondaggi'] = {'run': r2i.strftime('%Y-%m-%dT%H:%MZ'), 'esito': str(e)[:200], 'fatto': adesso()}
        # mappe della sezione Modelli (dopo i radiosondaggi, che danno anche la temperatura in quota)
        try:
            import sondaggi as _so; q2 = _so.QUOTA
        except Exception: q2 = None
        campi_modello(dest, M2, Fmh, q2)
        # numeri per il bollettino della home: tutti i punti del modello, raccolti in grandi zone
        try:
            import bollettino
            bollettino.scrivi(dest, M2, Fmh, a.sito, a.cache, ROMA, liscia, bulbo_umido, log, q2)
        except Exception as e: log('  bollettino non scritto:', e)
        # temperatura dell'acqua per le aree costiere (serve il mare WW3 già calcolato almeno una volta)
        if Fmh is not None and np.isfinite(Fmh.get('tg', np.array([np.nan]))).any():
            try:
                import ww3
                if ww3.sst_da_icon(a.cache, impr, aree, M2, Fmh['tg'], r2i, log): ww3.scrivi(a.cache, dest, ROMA, log)
            except Exception as e: log('  temperatura dell\'acqua non calcolata:', e)
        stato['icon2i'] = {'run': r2i.strftime('%Y-%m-%dT%H:%MZ'), 'fatto': adesso()}
        json.dump(stato, open(stato_f, 'w'))
    # ECMWF: giorni oltre le 72 ore. Si rielabora anche quando ICON-EU porta raffiche nuove (senza riscaricare)
    # (al passo 'icon' si riscrive ECMWF solo con le raffiche nuove, senza scaricarlo: un run ECMWF nuovo va al passo dopo)
    if nuovoecm or (recm is not None and nuovoeu and not ecm_rinviato):
        try:
            t0 = time.time()
            f_ecm = os.path.join(a.cache, 'ecmwf_campi.npz')
            Mecm = None
            if not nuovoecm and os.path.exists(f_ecm):
                z = np.load(f_ecm)
                if str(z['run']) == recm.strftime('%Y-%m-%dT%H:%MZ'):
                    Mecm = {'modello': 'ecmwf', 'run': recm, 'ore': [int(h) for h in z['ore']], 'lat': z['lat'], 'lon': z['lon'],
                            'F': {k[2:]: z[k] for k in z.files if k.startswith('F_')}}
            if Mecm is None:
                cart = os.path.join(a.cache, 'grib_ecmwf')
                Mecm = carica_ecmwf(cart, recm, a.prova)
                import shutil; shutil.rmtree(cart, ignore_errors=True)
                np.savez_compressed(f_ecm, run=recm.strftime('%Y-%m-%dT%H:%MZ'), ore=np.array(Mecm['ore']), lat=Mecm['lat'], lon=Mecm['lon'],
                                    **{'F_' + k: v for k, v in Mecm['F'].items()})
            Ae, Ne = appartenenze_in_cache(a.cache, impr, 'ecmwf', aree, Mecm)
            fr = os.path.join(a.cache, f'raffiche_eu_{impr}.npz')
            RE = None
            if os.path.exists(fr):
                with np.load(fr) as z: RE = {'tempi': z['tempi'], 'X': z['X']}
            ris_e = calcola_ecmwf(Mecm, aree, Ae, Ne, RE)
            scrivi(dest, Mecm, aree, ris_e, quote, [len(x) for x in Ae], mappe=False)
            campi_modello(dest, Mecm)
            stato['ecmwf'] = {'run': recm.strftime('%Y-%m-%dT%H:%MZ'), 'fatto': adesso()}
            json.dump(stato, open(stato_f, 'w'))
            log('ECMWF scritto in %.0f s' % (time.time() - t0))
        except Exception as e:
            log('  ECMWF non elaborato:', e)
    # GFS: solo per il confronto tra modelli (temperatura, precipitazione, raffiche)
    if nuovogfs:
        try:
            t0 = time.time(); cart = os.path.join(a.cache, 'grib_gfs')
            Mg = carica_gfs(cart, rgfs, a.prova)
            campi_modello(dest, Mg)
            import shutil; shutil.rmtree(cart, ignore_errors=True)
            Ag, _ = appartenenze_in_cache(a.cache, impr, 'gfs', aree, Mg)
            scrivi(dest, Mg, aree, calcola_gfs(Mg, aree, Ag), [None] * len(aree), [len(x) for x in Ag], mappe=False)
            stato['gfs'] = {'run': rgfs.strftime('%Y-%m-%dT%H:%MZ'), 'fatto': adesso()}
            json.dump(stato, open(stato_f, 'w'))
            log('GFS scritto in %.0f s' % (time.time() - t0))
        except Exception as e:
            log('  GFS non elaborato:', e)
    # mare: WW3 di ItaliaMeteo (una corsa al giorno), solo con la chiave ARCO di Meteo-Hub
    if nuovoww3:
        try:
            t0 = time.time()
            ww3.calcola(cl_ww3, a.cache, impr, aree, log)
            ww3.scrivi(a.cache, dest, ROMA, log)
            stato['ww3'] = {'run': rww3.strftime('%Y-%m-%dT%H:%MZ'), 'fatto': adesso()}
            json.dump(stato, open(stato_f, 'w'))
            log('WW3 scritto in %.0f s' % (time.time() - t0))
        except Exception as e:
            log('  WW3 non elaborato:', e)
    if nuovoens:
        try:
            t0 = time.time()
            ch = ensemble.punti(aree, centro_area)
            R = ensemble.calcola(rens, bens, ch, log)
            if R: ensemble.scrivi(dest, rens, ch, R, log)
            # se manca un modello (AIFS a volte esce dopo) si riprova al giro successivo, per al massimo 10 ore
            vecchio = dt.datetime.now(dt.timezone.utc) - rens > dt.timedelta(hours=18)
            if R and (len(R) == len(ensemble.MODELLI) or vecchio):
                stato['ens'] = {'run': rens.strftime('%Y-%m-%dT%H:%MZ'), 'modelli': sorted(R), 'fatto': adesso()}
                json.dump(stato, open(stato_f, 'w'))
            log('ensemble ECMWF in %.0f s' % (time.time() - t0))
        except Exception as e:
            log('  ensemble ECMWF non elaborato:', e)
    for chiave, (r_, b_) in altre_ens.items():
        try:
            t0 = time.time()
            ch = ensemble.punti(aree, centro_area)
            R = ensemble.FONTI[chiave][1](r_, b_, ch, log)
            if R:
                ensemble.scrivi(dest, r_, ch, R, log)
                stato[chiave] = {'run': r_.strftime('%Y-%m-%dT%H:%MZ'), 'fatto': adesso()}
                json.dump(stato, open(stato_f, 'w'))
            log(f'{chiave} in %.0f s' % (time.time() - t0))
        except Exception as e:
            log(f'  {chiave} non elaborato:', e)
    log('fatto:', stato)

def appartenenze_in_cache(cache, impr, modello, aree, M):
    f = os.path.join(cache, f'aree_{modello}_{impr}_{len(M["lat"])}.npz')
    if os.path.exists(f):
        z = np.load(f, allow_pickle=True)
        if len(z['A']) == len(aree): return list(z['A']), list(z['N'])
    t0 = time.time()
    A, N = appartenenze(aree, M['lat'].astype(np.float64), M['lon'].astype(np.float64), RAGGIO[modello])
    for x in os.listdir(cache):
        if x.startswith(f'aree_{modello}_'): os.remove(os.path.join(cache, x))
    np.savez_compressed(f, A=np.array(A, dtype=object), N=np.array(N, dtype=object))
    log(f'  aree su {modello} calcolate in {time.time()-t0:.0f} s')
    return A, N

if __name__ == '__main__':
    main()
