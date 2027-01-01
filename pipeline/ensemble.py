"""Spaghi ensemble elaborati da MeteoL, tutti da dati aperti utilizzabili anche a scopo commerciale:
- ECMWF IFS ENS e AIFS ENS (dati aperti ECMWF, CC BY 4.0): 50 + 51 simulazioni, ogni 6 ore fino a 15 giorni,
  con i run ufficiali IFS HRES (10 giorni) e AIFS Single (15 giorni);
- GEFS (NOAA, pubblico dominio): 31 simulazioni, ogni 6 ore fino a 16 giorni, con il run ufficiale GFS;
- ICON-EU-EPS (DWD, CC BY 4.0): 40 simulazioni, ogni 6 ore fino a 5 giorni, con il run ufficiale ICON-EU.

Dei file GRIB si scaricano solo i campi che servono (byte per byte con gli indici, quando ci sono) e di ogni campo
si tengono solo i punti che servono: uno per ogni quadrato di 0,25° che contiene un comune, municipio o quartiere.
Scrive dati/ens/<ifs|aifs|gefs|icon>/<lat*4>_<lon*4>.json, letto dal sito solo quando si aprono gli spaghi."""
import os, json, time, datetime as dt, urllib.request, urllib.error, concurrent.futures as cf
import numpy as np

UA = {'User-Agent': 'MeteoL (github.com/giaguglielmo/meteoL)'}
NOMI = ('t2', 'msl', 'u10', 'v10', 'tp', 't850', 'gust')
PROCESSI, FILI = 8, 6
MIN_MEMBRI = 10

# ---- ECMWF
ECMWF_COPIE = ['https://storage.googleapis.com/ecmwf-open-data', 'https://data.ecmwf.int/forecasts']
CAMPI_ECMWF = {('2t', 'sfc', None): 't2', ('msl', 'sfc', None): 'msl', ('10u', 'sfc', None): 'u10',
               ('10v', 'sfc', None): 'v10', ('tp', 'sfc', None): 'tp', ('t', 'pl', '850'): 't850'}
PASSI = list(range(0, 361, 6))
MODELLI = {      # modelli ECMWF (nome compatibile con la versione precedente)
    # fattore: IFS dà la pioggia in metri, AIFS già in mm (kg/m²)
    'ifs': {'ens': 'ifs/0p25/enfo', 'det': 'ifs/0p25/oper', 'passi_det': list(range(0, 241, 6)), 'fattore': 1000.0},
    'aifs': {'ens': 'aifs-ens/0p25/enfo', 'det': 'aifs-single/0p25/oper', 'passi_det': PASSI, 'fattore': 1.0},
}
# ---- GEFS / GFS (NOAA su AWS)
GEFS = 'https://noaa-gefs-pds.s3.amazonaws.com'
GFS0 = 'https://noaa-gfs-bdp-pds.s3.amazonaws.com'
CAMPI_NOAA = {'TMP:2 m above ground': 't2', 'UGRD:10 m above ground': 'u10', 'VGRD:10 m above ground': 'v10',
              'APCP:surface': 'tp', 'PRMSL:mean sea level': 'msl', 'TMP:850 mb': 't850'}
PASSI_GEFS = list(range(0, 385, 6))
# ---- ICON-EU-EPS / ICON-EU (DWD)
DWD = 'https://opendata.dwd.de/weather/nwp/v1/m'
# VMAX_10M: raffica massima a 10 m (solo ICON; per gli altri modelli la variabile resta vuota e non viene scritta)
VAR_DWD = {'T_2M': 't2', 'U_10M': 'u10', 'V_10M': 'v10', 'TOT_PREC': 'tp', 'PMSL': 'msl', 'T/lvt1/100/lv1/85000': 't850', 'VMAX_10M': 'gust'}
PASSI_ICON = list(range(0, 121, 6))


def _prendi(url, rng=None, prove=4):
    h = dict(UA)
    if rng: h['Range'] = f'bytes={rng[0]}-' + ('' if rng[1] is None else str(rng[1]))
    for k in range(prove):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=90) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404 or k == prove - 1: raise
        except Exception:
            if k == prove - 1: raise
        time.sleep(3 * (k + 1))


def _esiste(url):
    try:
        urllib.request.urlopen(urllib.request.Request(url, headers=UA, method='HEAD'), timeout=30); return True
    except Exception:
        return False


def _ultimi_run(ore=(12, 0), giorni=3):
    adesso = dt.datetime.now(dt.timezone.utc).replace(minute=0, second=0, microsecond=0)
    for d in range(giorni):
        for hh in ore:
            run = (adesso - dt.timedelta(days=d)).replace(hour=hh)
            if run <= adesso: yield run


# ---------------------------------------------------------------- quale run c'è
def ultimo_run():
    """ultimo run ECMWF ENS (00 o 12) completo: (run, copia da cui scaricarlo)"""
    for run in _ultimi_run():
        for base in ECMWF_COPIE:
            if _esiste(f"{base}/{run:%Y%m%d}/{run:%H}z/{MODELLI['ifs']['ens']}/{run:%Y%m%d%H}0000-{PASSI[-1]}h-enfo-ef.index"):
                return run, base
    raise RuntimeError('nessun run ensemble ECMWF completo')


def ultimo_run_gefs():
    for run in _ultimi_run():
        if (_esiste(f'{GEFS}/gefs.{run:%Y%m%d}/{run:%H}/atmos/pgrb2ap5/gep30.t{run:%H}z.pgrb2a.0p50.f{PASSI_GEFS[-1]:03d}.idx')
                and _esiste(f'{GEFS}/gefs.{run:%Y%m%d}/{run:%H}/atmos/pgrb2ap5/gec00.t{run:%H}z.pgrb2a.0p50.f{PASSI_GEFS[-1]:03d}.idx')):
            return run, GEFS
    raise RuntimeError('nessun run GEFS completo')


def _tag(run): return f'{run:%Y-%m-%dT%H}%3A00'


def ultimo_run_icon():
    for run in _ultimi_run():
        if (_esiste(f'{DWD}/icon-eu-eps/p/T_2M/r/{_tag(run)}/e/40/s/PT{PASSI_ICON[-1]:03d}H00M.grib2')
                and _esiste(f'{DWD}/icon-eu-eps/p/TOT_PREC/r/{_tag(run)}/e/40/s/PT{PASSI_ICON[-1]:03d}H00M.grib2')):
            return run, DWD
    raise RuntimeError('nessun run ICON-EU-EPS completo')


# ---------------------------------------------------------------- lavoro dei processi
# un lavoro è una lista di pezzi (url, inizio, fine, voci); ogni voce (offset, lunghezza, nome, simulazione, passo).
# inizio None = file intero; lunghezza None = fino alla fine del pezzo
_LAT = _LON = None
_GRIGLIA = {}
_VICINI = {}


def _init(lat, lon, vicini):
    global _LAT, _LON, _VICINI
    _LAT, _LON, _VICINI = lat, lon, vicini


def _indici(h, ec):
    g = ec.codes_get(h, 'gridType')
    if g != 'regular_ll':
        n = ec.codes_get(h, 'numberOfDataPoints')
        if n not in _VICINI: raise RuntimeError(f'griglia {g} con {n} punti senza coordinate')
        return _VICINI[n]
    ni, nj = ec.codes_get(h, 'Ni'), ec.codes_get(h, 'Nj')
    la0, lo0 = ec.codes_get(h, 'latitudeOfFirstGridPointInDegrees'), ec.codes_get(h, 'longitudeOfFirstGridPointInDegrees')
    di, dj = ec.codes_get(h, 'iDirectionIncrementInDegrees'), ec.codes_get(h, 'jDirectionIncrementInDegrees')
    k = (ni, nj, la0, lo0, di, dj)
    if k not in _GRIGLIA:
        r = np.clip(np.round((la0 - _LAT) / dj).astype(int), 0, nj - 1)
        c = np.round(((_LON - lo0) % 360) / di).astype(int) % ni
        _GRIGLIA[k] = r * ni + c
    return _GRIGLIA[k]


def _lavora(pezzi):
    import eccodes as ec
    def giu(p):
        url, a, b, _ = p
        try: return _prendi(url, None if a is None else (a, b))
        except urllib.error.HTTPError as e:
            if e.code == 404: return None
            raise
    with cf.ThreadPoolExecutor(FILI) as ex:
        dati = list(ex.map(giu, pezzi))
    out, nbyte = [], 0
    for (url, a, b, voci), d in zip(pezzi, dati):
        if d is None: continue
        nbyte += len(d)
        for o, l, nome, n, passo in voci:
            o0 = o - (a or 0)
            h = ec.codes_new_from_message(d[o0:] if l is None else d[o0:o0 + l])
            try:
                v = ec.codes_get_values(h)
                out.append((nome, n, passo, v[_indici(h, ec)].astype(np.float32)))
            finally:
                ec.codes_release(h)
    return out, nbyte


def _esegui(J, lat, lon, A, ip, membro, vicini=None):
    nbyte = 0
    with cf.ProcessPoolExecutor(PROCESSI, initializer=_init, initargs=(lat, lon, vicini or {})) as ex:
        for out, nb in ex.map(_lavora, J):
            nbyte += nb
            for nome, n, passo, v in out:
                k = membro(n)
                if passo in ip and k is not None: A[nome][k, :, ip[passo]] = v
    return nbyte


def _vuoto(nm, nq, ns): return {v: np.full((nm, nq, ns), np.nan, np.float32) for v in NOMI}


def _blocchi(sel):
    """sel: voci (offset, lunghezza, nome, simulazione, passo); unisce i pezzi contigui"""
    B = []
    for o, l, nome, n, s in sorted(sel, key=lambda x: x[0]):
        fine = None if l is None else o + l - 1
        if B and B[-1][1] is not None and o <= B[-1][1] + 1:
            B[-1][1] = fine if fine is None else max(B[-1][1], fine); B[-1][2].append((o, l, nome, n, s))
        else:
            B.append([o, fine, [(o, l, nome, n, s)]])
    return B


# ---------------------------------------------------------------- ECMWF
def _scegli_ecmwf(testo, passo):
    out = []
    for riga in testo.decode().splitlines():
        j = json.loads(riga)
        nome = CAMPI_ECMWF.get((j.get('param'), j.get('levtype'), j.get('levelist')))
        if nome: out.append((j['_offset'], j['_length'], nome, int(j.get('number', 0)), passo))
    return out


def _lavori_ecmwf(base, run, perc, passi, suffissi):
    rel = f'{base}/{run:%Y%m%d}/{run:%H}z/{perc}/{run:%Y%m%d%H}0000'
    def indice(x):
        s, suf = x
        try: return s, suf, _scegli_ecmwf(_prendi(f'{rel}-{s}h-{suf}.index'), s)
        except urllib.error.HTTPError as e:
            if e.code == 404: return s, suf, None
            raise
    with cf.ThreadPoolExecutor(16) as ex:
        R = list(ex.map(indice, [(s, suf) for s in passi for suf in suffissi]))
    visti, J = set(), []
    for s, suf, sel in R:
        if not sel: continue
        sel = [x for x in sel if (s, x[2], x[3]) not in visti]
        visti.update((s, x[2], x[3]) for x in sel)
        if sel: J.append([(f'{rel}-{s}h-{suf}.grib2', a, b, voci) for a, b, voci in _blocchi(sel)])
    return J, sorted({suf for s, suf, sel in R if sel})


def calcola(run, base, chiavi, log):
    """ECMWF: restituisce {modello: (E, D, passi, fattore pioggia)}"""
    lat, lon = _latlon(chiavi)
    ip = {s: k for k, s in enumerate(PASSI)}
    R = {}
    for mod, M in MODELLI.items():
        t0 = time.time()
        try:
            E = _vuoto(51, len(chiavi), len(PASSI))
            J, suf = _lavori_ecmwf(base, run, M['ens'], PASSI, ('enfo-ef', 'enfo-pf', 'enfo-cf'))
            nb = _esegui(J, lat, lon, E, ip, lambda n: n if 0 <= n < 51 else None)
            D = _vuoto(1, len(chiavi), len(PASSI))
            Jd, _ = _lavori_ecmwf(base, run, M['det'], M['passi_det'], ('oper-fc',))
            nb += _esegui(Jd, lat, lon, D, ip, lambda n: 0)
            nm = _conta(E)
            log(f'  ensemble {mod}: {nm} simulazioni (file {", ".join(suf)}), run ufficiale '
                f'{"sì" if np.isfinite(D["t2"]).any() else "no"} · {nb / 1e9:.1f} GB in {time.time() - t0:.0f} s')
            if nm >= MIN_MEMBRI: R[mod] = (E, D, PASSI, M['fattore'])
        except Exception as e:
            log(f'  ensemble {mod} non elaborato: {e!r}')
    return R


# ---------------------------------------------------------------- GEFS (31 simulazioni) e GFS ufficiale
def _lavori_noaa(urlfile, passi, membro_n):
    """urlfile(s) → url del file GRIB del passo s; si legge l'indice .idx e si scelgono i campi"""
    def indice(s):
        u = urlfile(s)
        try: L = _prendi(u + '.idx').decode().splitlines()
        except urllib.error.HTTPError as e:
            if e.code == 404: return None
            raise
        sel = []
        for k, r in enumerate(L):
            p = r.split(':')
            if len(p) < 6: continue
            nome = CAMPI_NOAA.get(f'{p[3]}:{p[4]}')
            if not nome: continue
            if nome == 'tp' and p[5].replace(' acc fcst', '') != f'{s - 6}-{s} hour': continue   # pioggia delle ultime 6 ore
            ini = int(p[1]); fine = int(L[k + 1].split(':')[1]) if k + 1 < len(L) else None
            sel.append((ini, None if fine is None else fine - ini, nome, membro_n, s))
        return [(u, a, b, voci) for a, b, voci in _blocchi(sel)] if sel else None
    with cf.ThreadPoolExecutor(16) as ex:
        return [x for x in ex.map(indice, passi) if x]


def _cumula(X):
    """pioggia a blocchi di 6 ore → cumulata dall'inizio (come ECMWF e ICON)"""
    p = X['tp']; c = np.nancumsum(np.nan_to_num(p, nan=0.0), axis=-1)
    c[~np.isfinite(p) & (np.arange(p.shape[-1]) > 0)] = np.nan
    c[..., 0] = np.where(np.isfinite(X['t2'][..., 0]), 0, np.nan)
    X['tp'] = c


def calcola_gefs(run, base, chiavi, log):
    lat, lon = _latlon(chiavi)
    ip = {s: k for k, s in enumerate(PASSI_GEFS)}
    t0 = time.time()
    try:
        b = f'{base}/gefs.{run:%Y%m%d}/{run:%H}/atmos/pgrb2ap5'
        membri = ['gec00'] + [f'gep{n:02d}' for n in range(1, 31)]
        J = []
        for k, m in enumerate(membri):
            J += _lavori_noaa(lambda s, m=m: f'{b}/{m}.t{run:%H}z.pgrb2a.0p50.f{s:03d}', PASSI_GEFS, k)
        E = _vuoto(31, len(chiavi), len(PASSI_GEFS))
        nb = _esegui(J, lat, lon, E, ip, lambda n: n)
        D = _vuoto(1, len(chiavi), len(PASSI_GEFS))
        g = f'{GFS0}/gfs.{run:%Y%m%d}/{run:%H}/atmos/gfs.t{run:%H}z.pgrb2.0p25'
        Jd = _lavori_noaa(lambda s: f'{g}.f{s:03d}', PASSI_GEFS, 0)
        nb += _esegui(Jd, lat, lon, D, ip, lambda n: 0)
        _cumula(E); _cumula(D)
        nm = _conta(E)
        log(f'  ensemble gefs: {nm} simulazioni, run ufficiale GFS {"sì" if np.isfinite(D["t2"]).any() else "no"} · '
            f'{nb / 1e9:.1f} GB in {time.time() - t0:.0f} s')
        return {'gefs': (E, D, PASSI_GEFS, 1.0)} if nm >= MIN_MEMBRI else {}
    except Exception as e:
        log(f'  ensemble gefs non elaborato: {e!r}'); return {}


# ---------------------------------------------------------------- ICON-EU-EPS (40 simulazioni) e ICON-EU ufficiale
def _vicini_dwd(url_clat, url_clon, lat, lon):
    import eccodes as ec
    def valori(u):
        d = _prendi(u); h = ec.codes_new_from_message(d)
        try: return np.asarray(ec.codes_get_values(h), np.float64), ec.codes_get(h, 'numberOfDataPoints')
        finally: ec.codes_release(h)
    la, n = valori(url_clat); lo, _ = valori(url_clon)
    if np.nanmax(np.abs(la)) < 3.2: la, lo = np.degrees(la), np.degrees(lo)
    box = np.where((la > lat.min() - 1) & (la < lat.max() + 1) & (lo > lon.min() - 1) & (lo < lon.max() + 1))[0]
    k = np.cos(np.radians(42))
    idx = np.empty(len(lat), np.int64)
    for i in range(0, len(lat), 64):
        d = (la[box][None, :] - lat[i:i + 64, None]) ** 2 + ((lo[box][None, :] - lon[i:i + 64, None]) * k) ** 2
        idx[i:i + 64] = box[np.argmin(d, axis=1)]
    return n, idx


def calcola_icon(run, base, chiavi, log):
    lat, lon = _latlon(chiavi)
    ip = {s: k for k, s in enumerate(PASSI_ICON)}
    t0 = time.time()
    try:
        tg = _tag(run)
        vic = {}
        n, i = _vicini_dwd(f'{base}/icon-eu-eps/p/CLAT/r/{tg}/e/01/s/PT000H00M.grib2', f'{base}/icon-eu-eps/p/CLON/r/{tg}/e/01/s/PT000H00M.grib2', lat, lon)
        vic[n] = i
        try:
            n, i = _vicini_dwd(f'{base}/icon-eu/p/CLAT/r/{tg}/s/PT000H00M.grib2', f'{base}/icon-eu/p/CLON/r/{tg}/s/PT000H00M.grib2', lat, lon)
            vic[n] = i
        except Exception as e:
            log('  ICON-EU ufficiale: coordinate non disponibili', e)
        J = []
        for m in range(1, 41):
            for var, nome in VAR_DWD.items():
                J.append([(f'{base}/icon-eu-eps/p/{var}/r/{tg}/e/{m:02d}/s/PT{s:03d}H00M.grib2', None, None, [(0, None, nome, m, s)]) for s in PASSI_ICON])
        E = _vuoto(41, len(chiavi), len(PASSI_ICON))          # la posizione 0 (controllo) resta vuota
        nb = _esegui(J, lat, lon, E, ip, lambda n: n, vic)
        D = _vuoto(1, len(chiavi), len(PASSI_ICON))
        Jd = [[(f'{base}/icon-eu/p/{var}/r/{tg}/s/PT{s:03d}H00M.grib2', None, None, [(0, None, nome, 0, s)]) for s in PASSI_ICON] for var, nome in VAR_DWD.items()]
        try: nb += _esegui(Jd, lat, lon, D, ip, lambda n: 0, vic)
        except Exception as e: log('  ICON-EU ufficiale non letto:', e)
        nm = _conta(E)
        log(f'  ensemble icon: {nm} simulazioni, run ufficiale ICON-EU {"sì" if np.isfinite(D["t2"]).any() else "no"} · '
            f'{nb / 1e9:.1f} GB in {time.time() - t0:.0f} s')
        return {'icon': (E, D, PASSI_ICON, 1.0)} if nm >= MIN_MEMBRI else {}
    except Exception as e:
        log(f'  ensemble icon non elaborato: {e!r}'); return {}


# ---------------------------------------------------------------- comune
FONTI = {   # fonte → (ultimo run, calcolo, modelli che produce)
    'ens': (ultimo_run, calcola, tuple(MODELLI)),
    'ens_gefs': (ultimo_run_gefs, calcola_gefs, ('gefs',)),
    'ens_icon': (ultimo_run_icon, calcola_icon, ('icon',)),
}


def _latlon(chiavi):
    return (np.array([i / 4 for i, j in chiavi], np.float64), np.array([j / 4 for i, j in chiavi], np.float64))


def _conta(E): return int(np.isfinite(E['t2'][:, 0, :]).any(axis=1).sum())


def punti(aree, centro):
    return sorted({(int(round(la * 4)), int(round(lo * 4))) for la, lo in (centro(a) for a in aree)})


def _converti(X, fattore):
    t2 = X['t2'] - 273.15; t850 = X['t850'] - 273.15; msl = X['msl'] / 100
    ws = np.hypot(X['u10'], X['v10']) * 3.6
    tp = X['tp'] * fattore                             # cumulata dall'inizio → mm ogni 6 ore
    pr = np.clip(np.diff(tp, axis=-1, prepend=tp[..., :1]), 0, None)
    pr[..., 0] = np.where(np.isfinite(tp[..., 0]), 0, np.nan)
    return {'temperature_2m': (t2, 1), 'temperature_850hPa': (t850, 1), 'precipitation': (pr, 1),
            'wind_speed_10m': (ws, 0), 'pressure_msl': (msl, 1), 'wind_gusts_10m': (X['gust'] * 3.6, 0)}


def _lista(a, nd):
    return [None if not np.isfinite(x) else (round(float(x), nd) if nd else int(round(float(x)))) for x in a]


def scrivi(dest, run, chiavi, R, log):
    for mod, val in R.items():
        E, D = val[0], val[1]
        passi = val[2] if len(val) > 2 else PASSI
        fattore = val[3] if len(val) > 3 else 1000.0
        tempi = [(run + dt.timedelta(hours=h)).strftime('%Y-%m-%dT%H:%MZ') for h in passi]
        cart = os.path.join(dest, 'ens', mod); os.makedirs(cart, exist_ok=True)
        for x in os.listdir(cart):
            if x.endswith('.json'): os.remove(os.path.join(cart, x))
        CE, CD = _converti(E, fattore), _converti(D, fattore)
        for v in [v for v, (a, nd) in CE.items() if not np.isfinite(a).any()]:
            log(f'  ensemble {mod}: manca {v}'); del CE[v]
        CD = {v: x for v, x in CD.items() if v in CE}
        nm, nf = E['t2'].shape[0], 0
        for q, (i, j) in enumerate(chiavi):
            if not np.isfinite(E['t2'][:, q, :]).any(): continue
            m = {v: [_lista(a[k, q], nd) for k in range(nm)] for v, (a, nd) in CE.items()}
            d = {v: _lista(a[0, q], nd) for v, (a, nd) in CD.items()} if np.isfinite(D['t2'][0, q]).any() else None
            doc = {'run': run.strftime('%Y-%m-%dT%H:%MZ'), 'lat': i / 4, 'lon': j / 4, 'time': tempi, 'm': m, 'det': d}
            json.dump(doc, open(os.path.join(cart, f'{i}_{j}.json'), 'w'), separators=(',', ':'))
            nf += 1
        log(f'  ensemble {mod} scritto: {nf} file')
