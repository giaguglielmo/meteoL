"""Spaghi ensemble ECMWF dai dati aperti ECMWF (CC BY 4.0): IFS ENS e AIFS ENS, 51 simulazioni ciascuno,
un passo ogni 6 ore fino a 15 giorni, più i run ufficiali (IFS HRES fino a 10 giorni, AIFS Single fino a 15).

Si scaricano solo i 6 campi che servono (byte per byte, grazie agli indici) dalla copia di Google Cloud,
che da GitHub è circa 10 volte più veloce del server ECMWF; se Google non risponde si usa ECMWF.
Ogni campo viene letto appena arriva e se ne tengono solo i punti della griglia 0,25° che servono:
un punto per ogni quadrato che contiene almeno un comune, municipio o quartiere.
Scrive dati/ens/<ifs|aifs>/<lat*4>_<lon*4>.json, letto dal sito solo quando si aprono gli spaghi."""
import os, json, time, datetime as dt, urllib.request, urllib.error, concurrent.futures as cf
import numpy as np

COPIE = ['https://storage.googleapis.com/ecmwf-open-data', 'https://data.ecmwf.int/forecasts']
UA = {'User-Agent': 'MeteoL (github.com/giaguglielmo/meteoL)'}
PASSI = list(range(0, 361, 6))
CAMPI = {('2t', 'sfc', None): 't2', ('msl', 'sfc', None): 'msl', ('10u', 'sfc', None): 'u10',
         ('10v', 'sfc', None): 'v10', ('tp', 'sfc', None): 'tp', ('t', 'pl', '850'): 't850'}
MODELLI = {
    'ifs': {'ens': 'ifs/0p25/enfo', 'det': 'ifs/0p25/oper', 'passi_det': list(range(0, 241, 6))},
    'aifs': {'ens': 'aifs-ens/0p25/enfo', 'det': 'aifs-single/0p25/oper', 'passi_det': PASSI},
}
N_MEMBRI = 51
PROCESSI, FILI = 8, 6
MIN_MEMBRI = 10


def _prendi(url, rng=None, prove=4):
    h = dict(UA)
    if rng: h['Range'] = f'bytes={rng[0]}-{rng[1]}'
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


def ultimo_run():
    """ultimo run 00 o 12 completo per IFS ENS; restituisce (run, copia da cui scaricarlo)"""
    ora = dt.datetime.now(dt.timezone.utc).replace(minute=0, second=0, microsecond=0)
    for d in range(3):
        for hh in (12, 0):
            run = (ora - dt.timedelta(days=d)).replace(hour=hh)
            if run > ora: continue
            for base in COPIE:
                u = f"{base}/{run:%Y%m%d}/{run:%H}z/{MODELLI['ifs']['ens']}/{run:%Y%m%d%H}0000-{PASSI[-1]}h-enfo-ef.index"
                if _esiste(u): return run, base
    raise RuntimeError('nessun run ensemble ECMWF completo')


def _scegli(testo):
    out = []
    for riga in testo.decode().splitlines():
        j = json.loads(riga)
        nome = CAMPI.get((j.get('param'), j.get('levtype'), j.get('levelist')))
        if nome: out.append((j['_offset'], j['_length'], nome, int(j.get('number', 0))))
    return out


def _blocchi(sel):
    sel = sorted(sel)
    B = []
    for o, l, nome, n in sel:
        if B and o <= B[-1][1] + 1:
            B[-1][1] = max(B[-1][1], o + l - 1); B[-1][2].append((o, l, nome, n))
        else:
            B.append([o, o + l - 1, [(o, l, nome, n)]])
    return B


# ---- lavoro dei processi: scarica un file (solo i pezzi scelti), legge i campi, tiene i punti ----
_LAT = _LON = None
_GRIGLIA = {}


def _init(lat, lon):
    global _LAT, _LON
    _LAT, _LON = lat, lon


def _indici(h, ec):
    ni, nj = ec.codes_get(h, 'Ni'), ec.codes_get(h, 'Nj')
    la0, lo0 = ec.codes_get(h, 'latitudeOfFirstGridPointInDegrees'), ec.codes_get(h, 'longitudeOfFirstGridPointInDegrees')
    di, dj = ec.codes_get(h, 'iDirectionIncrementInDegrees'), ec.codes_get(h, 'jDirectionIncrementInDegrees')
    k = (ni, nj, la0, lo0, di, dj)
    if k not in _GRIGLIA:
        r = np.clip(np.round((la0 - _LAT) / dj).astype(int), 0, nj - 1)
        c = np.round(((_LON - lo0) % 360) / di).astype(int) % ni
        _GRIGLIA[k] = r * ni + c
    return _GRIGLIA[k]


def _lavora(job):
    import eccodes as ec
    url, passo, blocchi = job
    with cf.ThreadPoolExecutor(FILI) as ex:
        dati = list(ex.map(lambda b: _prendi(url, (b[0], b[1])), blocchi))
    out, nbyte = [], 0
    for (a, b, voci), d in zip(blocchi, dati):
        nbyte += len(d)
        for o, l, nome, n in voci:
            h = ec.codes_new_from_message(d[o - a:o - a + l])
            try:
                v = ec.codes_get_values(h)
                out.append((nome, n, passo, v[_indici(h, ec)].astype(np.float32)))
            finally:
                ec.codes_release(h)
    return out, nbyte


def _lavori(base, run, perc, passi, suffissi, log):
    """per ogni passo e ogni file (simulazioni / controllo / ufficiale) i pezzi da scaricare"""
    rel = f'{base}/{run:%Y%m%d}/{run:%H}z/{perc}/{run:%Y%m%d%H}0000'
    def indice(x):
        s, suf = x
        try: return s, suf, _scegli(_prendi(f'{rel}-{s}h-{suf}.index'))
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
        if sel: J.append((f'{rel}-{s}h-{suf}.grib2', s, _blocchi(sel)))
    presenti = sorted({suf for s, suf, sel in R if sel})
    return J, presenti


def _esegui(J, lat, lon, A, ip, membro):
    nbyte = 0
    with cf.ProcessPoolExecutor(PROCESSI, initializer=_init, initargs=(lat, lon)) as ex:
        for out, nb in ex.map(_lavora, J):
            nbyte += nb
            for nome, n, passo, v in out:
                if passo in ip: A[nome][membro(n), :, ip[passo]] = v
    return nbyte


def punti(aree, centro):
    return sorted({(int(round(la * 4)), int(round(lo * 4))) for la, lo in (centro(a) for a in aree)})


def calcola(run, base, chiavi, log):
    lat = np.array([i / 4 for i, j in chiavi], np.float64); lon = np.array([j / 4 for i, j in chiavi], np.float64)
    ip = {s: k for k, s in enumerate(PASSI)}
    R = {}
    for mod, M in MODELLI.items():
        t0 = time.time()
        try:
            E = {v: np.full((N_MEMBRI, len(chiavi), len(PASSI)), np.nan, np.float32) for v in CAMPI.values()}
            J, suf = _lavori(base, run, M['ens'], PASSI, ('enfo-ef', 'enfo-pf', 'enfo-cf'), log)
            nb = _esegui(J, lat, lon, E, ip, lambda n: n if 0 <= n < N_MEMBRI else 0)
            # run ufficiale
            D = {v: np.full((1, len(chiavi), len(PASSI)), np.nan, np.float32) for v in CAMPI.values()}
            Jd, _ = _lavori(base, run, M['det'], M['passi_det'], ('oper-fc',), log)
            nb += _esegui(Jd, lat, lon, D, ip, lambda n: 0)
            nmemb = int(np.isfinite(E['t2'][:, 0, :]).any(axis=1).sum())
            log(f'  ensemble {mod}: {nmemb} simulazioni (file {", ".join(suf)}), run ufficiale '
                f'{"sì" if np.isfinite(D["t2"]).any() else "no"} · {nb / 1e9:.1f} GB in {time.time() - t0:.0f} s')
            if nmemb >= MIN_MEMBRI: R[mod] = (E, D)
        except Exception as e:
            log(f'  ensemble {mod} non elaborato: {e!r}')
    return R


def _converti(X):
    t2 = X['t2'] - 273.15; t850 = X['t850'] - 273.15; msl = X['msl'] / 100
    ws = np.hypot(X['u10'], X['v10']) * 3.6
    tp = X['tp'] * 1000                                # metri cumulati dall'inizio → mm ogni 6 ore
    pr = np.clip(np.diff(tp, axis=-1, prepend=tp[..., :1]), 0, None)
    pr[..., 0] = np.where(np.isfinite(tp[..., 0]), 0, np.nan)
    return {'temperature_2m': (t2, 1), 'temperature_850hPa': (t850, 1), 'precipitation': (pr, 1),
            'wind_speed_10m': (ws, 0), 'pressure_msl': (msl, 1)}


def _lista(a, nd):
    return [None if not np.isfinite(x) else (round(float(x), nd) if nd else int(round(float(x)))) for x in a]


def scrivi(dest, run, chiavi, R, log):
    tempi = [(run + dt.timedelta(hours=h)).strftime('%Y-%m-%dT%H:%MZ') for h in PASSI]
    for mod, (E, D) in R.items():
        cart = os.path.join(dest, 'ens', mod); os.makedirs(cart, exist_ok=True)
        for x in os.listdir(cart):
            if x.endswith('.json'): os.remove(os.path.join(cart, x))
        CE, CD = _converti(E), _converti(D)
        for v in [v for v, (a, nd) in CE.items() if not np.isfinite(a).any()]:
            log(f'  ensemble {mod}: manca {v}'); del CE[v]
        CD = {v: x for v, x in CD.items() if v in CE}
        nf = 0
        for q, (i, j) in enumerate(chiavi):
            if not np.isfinite(E['t2'][:, q, :]).any(): continue
            m = {v: [_lista(a[k, q], nd) for k in range(N_MEMBRI)] for v, (a, nd) in CE.items()}
            d = {v: _lista(a[0, q], nd) for v, (a, nd) in CD.items()} if np.isfinite(D['t2'][0, q]).any() else None
            doc = {'run': run.strftime('%Y-%m-%dT%H:%MZ'), 'lat': i / 4, 'lon': j / 4, 'time': tempi, 'm': m, 'det': d}
            json.dump(doc, open(os.path.join(cart, f'{i}_{j}.json'), 'w'), separators=(',', ':'))
            nf += 1
        log(f'  ensemble {mod} scritto: {nf} file')
