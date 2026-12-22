#!/usr/bin/env python3
"""MeteoL – elaborazione dei modelli ICON-2I e ICON-EU per tutte le aree del sito.

Gira su GitHub Actions. Scarica un run solo quando è nuovo, calcola per ogni comune,
municipio e quartiere:
  - mediane sull'area (temperatura, vento, pioggia, nuvolosità…)
  - grandezze sull'intorno (area + fascia di R km, ±1 ora): probabilità di precipitazione,
    precipitazione "alta" (90° percentile), probabilità di temporale
e scrive file JSON statici in dati/, letti dall'app al posto delle richieste a Open-Meteo.

uso: python3 previsioni.py --sito <cartella del sito> --cache <cartella di cache> [--prova <cartella con GRIB finti>]
"""
import argparse, datetime as dt, gzip, hashlib, io, json, math, os, re, sys, time, unicodedata
from concurrent.futures import ThreadPoolExecutor
from zoneinfo import ZoneInfo
import numpy as np

ROMA = ZoneInfo('Europe/Rome')
UA = {'User-Agent': 'MeteoL (github.com/giaguglielmo/meteoL) previsioni.py'}
ITALIA = (35.2, 47.3, 6.2, 19.0)          # lat min, lat max, lon min, lon max
RAGGIO = {'icon2i': 10.0, 'iconeu': 20.0}  # km dell'intorno per pioggia e temporali
SOGLIA_P = 0.2                             # mm/h perché un punto "abbia pioggia"
ORE = {'icon2i': 72, 'iconeu': 78}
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
            with urllib.request.urlopen(req, timeout=300) as r:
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
    return {'modello': 'icon2i', 'run': run, 'ore': ore, 'lat': lat, 'lon': lon, 'F': F}

# ---------------------------------------------------------------- ICON-EU (DWD, griglia nativa)
DWD = 'https://opendata.dwd.de/weather/nwp/v1/m/icon-eu/p'
VAR_EU = ['T_2M', 'TD_2M', 'U_10M', 'V_10M', 'VMAX_10M', 'TOT_PREC', 'SNOW_GSP', 'SNOW_CON', 'WW', 'HZEROCL', 'CAPE_ML', 'CLCT', 'H_SNOW']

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
        p = os.path.join(cartella, f'{var}_{h:03d}.grib2')
        if not os.path.exists(p) and not prova:
            scarica(f'{DWD}/{var}/r/{rtag}/s/PT{h:03d}H00M.grib2', p)
        return p
    lavori = [('CLAT', 0), ('CLON', 0), ('HSURF', 0)] + [(v, h) for v in VAR_EU for h in range(0, ORE['iconeu'] + 1)]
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
    log('  ICON-EU: celle in Italia', len(sel))
    # cumulate dall'inizio del run → valori orari
    tp = np.clip(np.diff(F.pop('TOT_PREC'), axis=0), 0, None)
    sn = np.clip(np.diff(F.pop('SNOW_GSP') + F.pop('SNOW_CON'), axis=0), 0, None)
    G = {k: v[1:] for k, v in F.items()}
    G['TOT_PREC'], G['SNOW'] = tp, sn
    return {'modello': 'iconeu', 'run': run, 'ore': ore, 'lat': la[sel], 'lon': lo[sel], 'F': G, 'hsurf': hs}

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

def codice_tempo(p, frazione_neve, tcc, nebbia, temporale, rovesci):
    """Codici WMO come quelli di Open-Meteo, dai valori già mediati sull'area."""
    c = np.where(tcc < 20, 0, np.where(tcc < 45, 1, np.where(tcc < 75, 2, 3)))
    c = np.where(nebbia, 45, c)
    pioggia = np.where(p < 1, 61, np.where(p < 4, 63, 65))
    pioggia = np.where(rovesci, np.where(p < 2, 80, np.where(p < 8, 81, 82)), pioggia)
    neve = np.where(p < 0.5, 71, np.where(p < 2, 73, 75))
    prec = np.where(frazione_neve >= .8, neve, np.where(frazione_neve >= .2, 68, pioggia))
    c = np.where(p >= 0.1, prec, c)
    return np.where(temporale & (p >= 0.3), 95, c)

def calcola(M, aree, A, N, extra=None):
    """Serie orarie per area. extra: per ICON-2I, grandezze prese da ICON-EU (raffiche, zero termico, temporali)."""
    m = M['modello']; F = M['F']; T = len(M['ore'])
    if m == 'icon2i':
        t2 = F['t2m'] - 273.15; td = F['td2m'] - 273.15; u, v = F['u10'], F['v10']
        P = np.clip(F['tp'], 0, None); tcc = F['tcc']; sd = F['sdwe'] / 250.0
        tw = bulbo_umido(t2, np.minimum(td, t2))
        fn = np.clip((1.5 - tw) / 1.0, 0, 1)                  # 1 = neve sotto 0,5 °C di bulbo umido
        SN = P * fn
    else:
        t2 = F['T_2M'] - 273.15; td = F['TD_2M'] - 273.15; u, v = F['U_10M'], F['V_10M']
        P = F['TOT_PREC']; tcc = F['CLCT']; sd = F['H_SNOW']; SN = np.minimum(F['SNOW'], P)
        fn = np.where(P > 0.05, SN / np.maximum(P, 1e-6), 0)
    vel = np.hypot(u, v) * 3.6
    Pw = massimo_mobile(P) >= SOGLIA_P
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
        r['precipitation'] = med(P)
        r['snowfall'] = med(SN) * 0.7                                  # come Open-Meteo: cm con rapporto 7:1
        r['snow_depth'] = med(sd)
        r['cloud_cover'] = med(tcc)
        r['precipitation_probability'] = np.mean(Pw[:, inn], axis=1) * 100
        r['precipitation_high'] = np.percentile(P[:, inn], 90, axis=1)
        if m == 'iconeu':
            r['wind_gusts_10m'] = med(F['VMAX_10M']) * 3.6
            r['freezing_level_height'] = med(F['HZEROCL'])
            r['cape'] = np.percentile(F['CAPE_ML'][:, inn], 90, axis=1)
            ts = massimo_mobile((F['WW'] >= 95).astype(np.float32))
            r['thunderstorm_probability'] = np.mean(ts[:, inn], axis=1) * 100
            ww = F['WW'][:, ia].astype(int)
            r['weather_code'] = np.array([np.bincount(np.clip(x, 0, 99)).argmax() for x in ww], float)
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
         'precipitation_high': 1, 'freezing_level_height': -1, 'cape': -1, 'thunderstorm_probability': 0, 'weather_code': 0}
def lista(x, nd):
    out = []
    for v in x:
        if v is None or not np.isfinite(v): out.append(None)
        elif nd <= 0: out.append(int(round(float(v), nd)))
        else: out.append(round(float(v), nd))
    return out

def scrivi(dest, M, aree, ris, quote, nmed):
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
        with open(os.path.join(base, 'a', a['id'] + '.json'), 'w') as f:
            json.dump(doc, f, separators=(',', ':'))
        if a['gruppo']: gruppi.setdefault(a['gruppo'], []).append((a, r))
    # file delle mappe: per ogni provincia e ogni città divisa in zone
    for g, L in gruppi.items():
        v = {}
        for a, r in L:
            v[a['id']] = [lista(r['temperature_2m'], 1), lista(r['precipitation'], 1), lista(r['weather_code'], 0),
                          lista(r['wind_speed_10m'], 0), lista(r['wind_direction_10m'], 0), lista(r['wind_gusts_10m'], 0)]
        with open(os.path.join(base, 'mappa', g + '.json'), 'w') as f:
            json.dump({'run': run.strftime('%Y-%m-%dT%H:%MZ'), 'time': tempi, 'campi': ['t', 'p', 'c', 'v', 'd', 'g'], 'aree': v}, f, separators=(',', ':'))

def quote_aree(cache, aree, M, A):
    """Quota min/mediana/max dei punti di calcolo, dall'API altimetrica di Open-Meteo (una volta sola)."""
    f = os.path.join(cache, f'quote_{M["modello"]}_{len(M["lat"])}.json')
    if os.path.exists(f):
        Q = json.load(open(f))
        if len(Q) == len(aree): return Q
    lat, lon = M['lat'], M['lon']
    usati = sorted(set(int(j) for ia in A for j in ia))
    el = {}
    for k in range(0, len(usati), 100):
        blocco = usati[k:k + 100]
        try:
            u = ('https://api.open-meteo.com/v1/elevation?latitude=' + ','.join(f'{lat[j]:.4f}' for j in blocco)
                 + '&longitude=' + ','.join(f'{lon[j]:.4f}' for j in blocco))
            E = json.loads(scarica(u))['elevation']
            el.update(zip(blocco, E))
        except Exception as e:
            log('  quote non disponibili:', e); return [None] * len(aree)
        time.sleep(0.2)
    Q = []
    for ia in A:
        z = [el[int(j)] for j in ia if int(j) in el]
        Q.append({'min': round(min(z)), 'med': round(float(np.median(z))), 'max': round(max(z))} if z else None)
    json.dump(Q, open(f, 'w'))
    return Q

# ---------------------------------------------------------------- principale
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sito', required=True); ap.add_argument('--cache', required=True)
    ap.add_argument('--uscita', default=None); ap.add_argument('--prova', default=None)
    ap.add_argument('--forza', action='store_true')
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
    log('run disponibili: ICON-2I', r2i, '· ICON-EU', reu)
    nuovo2i = a.forza or stato.get('icon2i', {}).get('run') != r2i.strftime('%Y-%m-%dT%H:%MZ')
    nuovoeu = a.forza or stato.get('iconeu', {}).get('run') != reu.strftime('%Y-%m-%dT%H:%MZ')
    if not (nuovo2i or nuovoeu):
        log('niente di nuovo'); open(os.path.join(a.cache, 'NIENTE_DI_NUOVO'), 'w').close(); return
    if os.path.exists(os.path.join(a.cache, 'NIENTE_DI_NUOVO')): os.remove(os.path.join(a.cache, 'NIENTE_DI_NUOVO'))

    aree = carica_aree(a.sito)
    impr = impronta_aree(a.sito)
    log('aree', len(aree))
    f_extra = os.path.join(a.cache, f'extra_eu_{impr}.npz')
    adesso = lambda: dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%MZ')

    # ICON-EU: se c'è un run nuovo, oppure se manca il riassunto che serve a ICON-2I
    if nuovoeu or (nuovo2i and not os.path.exists(f_extra)):
        t0 = time.time()
        cart_eu = os.path.join(a.prova, 'iconeu') if a.prova else os.path.join(a.cache, 'grib_eu')
        Meu = carica_eu(cart_eu, reu, teu, prova=bool(a.prova))
        log('ICON-EU letto in %.0f s' % (time.time() - t0))
        Aeu, Neu = appartenenze_in_cache(a.cache, impr, 'iconeu', aree, Meu)
        ris_eu = calcola(Meu, aree, Aeu, Neu)
        q = quote_aree(a.cache, aree, Meu, Aeu) if not a.prova else [None] * len(aree)
        scrivi(dest, Meu, aree, ris_eu, q, [len(x) for x in Aeu])
        # riassunto per ICON-2I: raffiche, zero termico, CAPE e temporali, ora per ora
        tempi = np.array([(reu + dt.timedelta(hours=h)).timestamp() for h in Meu['ore']])
        K = ('wind_gusts_10m', 'freezing_level_height', 'cape', 'thunderstorm_probability')
        X = np.full((len(aree), len(K), len(tempi)), np.nan, np.float32)
        for i2, r in enumerate(ris_eu):
            if r is not None:
                for k2, kk in enumerate(K): X[i2, k2] = r[kk]
        np.savez_compressed(f_extra, tempi=tempi, X=X)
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
        ris2 = calcola(M2, aree, A2, N2, extra)
        q2 = quote_aree(a.cache, aree, M2, A2) if not a.prova else [None] * len(aree)
        scrivi(dest, M2, aree, ris2, q2, [len(x) for x in A2])
        stato['icon2i'] = {'run': r2i.strftime('%Y-%m-%dT%H:%MZ'), 'fatto': adesso()}
        json.dump(stato, open(stato_f, 'w'))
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
