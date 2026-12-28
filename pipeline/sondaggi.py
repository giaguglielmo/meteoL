"""MeteoL – radiosondaggio previsto sui livelli interni di ICON-2I (Meteo-Hub, dataset ICON_2I_MODEL_LEVELS).

Circa 30 dei 65 livelli del modello, dal suolo a circa 200 hPa (fitti vicino al suolo), ogni 6 ore fino a +72 h:
temperatura, umidità specifica, pressione, vento, acqua e ghiaccio delle nubi. Lo spazio dell'account Meteo-Hub
è di circa 1 GB, quindi i dati si chiedono in 4 estrazioni da 3 passi, una alla volta (chiedi, scarica, cancella).
Ogni file si riduce subito alla media sui quadrati di 0,25° (circa 25 km) che contengono almeno un'area del sito,
e si scrive un file piccolo per quadrato: dati/sond/<lat*4>_<lon*4>.json, letto dall'app solo in Mappe e grafici.
"""
import datetime as dt, json, math, os, time
import numpy as np

DS = 'ICON_2I_MODEL_LEVELS'
PASSI = list(range(6, 73, 6))
GRUPPI = [PASSI[k:k + 3] for k in range(0, len(PASSI), 3)]          # 4 estrazioni da 3 passi
NOMI = {'Temperature (K)': 'T', 'Specific humidity (kg/kg)': 'QV', 'Cloud mixing ratio (kg/kg)': 'QC',
        'Cloud ice mixing-ratio (kg/kg)': 'QI', 'u-component of wind (m/s)': 'U', 'v-component of wind (m/s)': 'V', 'Pressure (Pa)': 'P'}
P_TOP = 195.0            # hPa: livelli fino a qui
N_LIV = 30
P_FITTI = 850.0          # sotto questa pressione si tengono tutti i livelli


def _ore(tr):
    u = tr.get('step_unit'); s = tr.get('step_len')
    if s is None: return None
    return 0 if u == 13 else s / 60 if u == 0 else s if u == 1 else None


def campi(mh, run):
    import urllib.parse
    u = f'/api/fields?datasets={DS}&onlySummaryStats=false&q=' + urllib.parse.quote(f'reftime:={run:%Y-%m-%d %H:%M}')
    return json.loads(mh._http('GET', u)).get('items', {})


def estrai(mh, run, nome, prodotti, livelli, passi, cartella, log):
    """una estrazione completa: chiedi, aspetta, scarica, cancella. Restituisce il percorso del GRIB."""
    it = campi(mh, run)
    P = [p for p in it.get('product', []) if p.get('desc') in prodotti]
    # i livelli interni compaiono come strati (livello N, N+1): il numero è il primo
    L = [{kk: vv for kk, vv in l.items() if vv is not None} for l in it.get('level', [])
         if (l.get('style') == 'GRIB2S' and l.get('level_type') == 150 and l.get('value') in livelli)
         or (l.get('style') == 'GRIB2D' and l.get('l1') == 150 and l.get('value1') in livelli)]
    T = [t for t in it.get('timerange', []) if t.get('stat_type') == 254 and _ore(t) in passi]
    if not P or not L or not T: raise RuntimeError(f'livelli del modello non ancora disponibili ({nome})')
    corpo = {'request_name': f'meteol-{nome}-{run:%Y%m%d%H}', 'dataset_names': [DS],
             'reftime': {'from': run.strftime('%Y-%m-%dT%H:%M:00.000Z'), 'to': run.strftime('%Y-%m-%dT%H:%M:00.000Z')},
             'filters': {'product': P, 'level': L, 'timerange': T}, 'only_reliable': False}
    rid = json.loads(mh._http('POST', '/api/data', corpo))['request_id']
    try:
        f, dim = mh.attendi(rid)
        t0 = time.time(); p = mh.scarica(f, os.path.join(cartella, f'{nome}.grib'))
        log(f'  livelli: {nome} {(dim or 0) / 1e6:.0f} MB in {time.time() - t0:.0f} s')
        return p
    finally:
        mh.cancella(rid)


def leggi(path, sel):
    """(nome, ore, livello, valori sull'Italia) dei messaggi sui livelli del modello."""
    import eccodes
    cod = {(0, 0, 0): 'T', (0, 1, 0): 'QV', (0, 1, 22): 'QC', (0, 1, 82): 'QI', (0, 2, 2): 'U', (0, 2, 3): 'V', (0, 3, 0): 'P'}
    with open(path, 'rb') as f:
        while True:
            h = eccodes.codes_grib_new_from_file(f)
            if h is None: break
            try:
                gi = lambda k: eccodes.codes_get(h, k, ktype=int)
                k = (gi('discipline'), gi('parameterCategory'), gi('parameterNumber'))
                if k not in cod or gi('typeOfFirstFixedSurface') not in (150, 105): continue          # 105 solo nei dati di prova
                passo = gi('forecastTime'); u = gi('indicatorOfUnitOfTimeRange')
                passo = passo / 60 if u == 0 else float(passo)
                yield cod[k], int(round(passo)), gi('scaledValueOfFirstFixedSurface'), eccodes.codes_get_values(h).astype(np.float32)[sel]
            finally:
                eccodes.codes_release(h)


def scegli_livelli(mh, run, sel, cache, cartella, log, prova=None):
    """una volta sola: pressione media di ogni livello sull'Italia → circa 30 livelli dal suolo a 200 hPa."""
    f = os.path.join(cache, 'livelli_icon2i.json')
    if os.path.exists(f): return json.load(open(f))['livelli']
    if prova: g = os.path.join(prova, 'mh_livelli_cal.grib')
    else: g = estrai(mh, run, 'livelli-cal', {'Pressure (Pa)'}, set(range(1, 66)), {1}, cartella, log)
    pm = {}
    for nome, h, liv, v in leggi(g, sel):
        if nome == 'P': pm[liv] = float(np.nanmean(v)) / 100
    if not prova: os.remove(g)
    ok = sorted([l for l, p in pm.items() if p >= P_TOP], key=lambda l: -pm[l])          # dal basso verso l'alto
    bassi = [l for l in ok if pm[l] >= P_FITTI]; alti = [l for l in ok if pm[l] < P_FITTI]
    n = max(0, N_LIV - len(bassi))
    if len(alti) > n: alti = [alti[int(round(k))] for k in np.linspace(0, len(alti) - 1, n)] if n else []
    scelti = bassi + alti
    json.dump({'livelli': scelti, 'pressione_media': {str(l): round(pm[l], 1) for l in scelti}}, open(f, 'w'))
    log(f'  livelli scelti: {len(scelti)} (da {pm[scelti[0]]:.0f} a {pm[scelti[-1]]:.0f} hPa)')
    return scelti


def quadrati(aree, M2, centro):
    """quadrati di 0,25° che contengono almeno un'area; per ciascuno le celle ICON-2I dentro."""
    chiavi = sorted({(int(round(la * 4)), int(round(lo * 4))) for la, lo in (centro(a) for a in aree)})
    ci = np.round(M2['lat'] * 4).astype(int); cj = np.round(M2['lon'] * 4).astype(int)
    idx = {}
    for n, k in enumerate(zip(ci.tolist(), cj.tolist())): idx.setdefault(k, []).append(n)
    Q = [(k, np.array(idx[k], np.int64)) for k in chiavi if k in idx]
    return [k for k, _ in Q], [c for _, c in Q]


def quota_t(TL, PL, p0):
    """temperatura alla pressione p0 (Pa), interpolando in ln p tra i livelli (TL, PL: livelli × celle).
    Dove la pressione p0 è sotto il suolo (850 hPa sulle Alpi) si usa la temperatura al suolo
    (il livello più basso del modello, il primo di TL)."""
    out = np.full(TL.shape[1], np.nan, np.float32); lp0 = math.log(p0); lp = np.log(np.maximum(PL, 1.0))
    for k in range(len(TL) - 1):
        a, b = lp[k], lp[k + 1]
        m = ((a - lp0) * (b - lp0) <= 0) & np.isnan(out) & (a != b)
        if not m.any(): continue
        w = (lp0 - a[m]) / (b[m] - a[m])
        out[m] = TL[k][m] + w * (TL[k + 1][m] - TL[k][m])
    m = np.isnan(out) & (PL[0] < p0) & np.isfinite(TL[0])
    out[m] = TL[0][m]
    return out


# temperatura a 850 e 500 hPa su tutte le celle di ICON-2I, ogni 6 ore (per le mappe della sezione Modelli)
QUOTA = None


def calcola(mh, run, M2, aree, centro, cache, cartella, log, prova=None):
    """scarica i livelli e restituisce le medie per quadrato: dict variabile → array (quadrati, passi, livelli)."""
    from meteohub import medie_aree
    os.makedirs(cartella, exist_ok=True)
    sel = M2['sel']
    LIV = scegli_livelli(mh, run, sel, cache, cartella, log, prova)
    il = {l: k for k, l in enumerate(LIV)}; ip = {h: k for k, h in enumerate(PASSI)}
    chiavi, celle = quadrati(aree, M2, centro)
    media = medie_aree(celle)
    S = {v: np.full((len(chiavi), len(PASSI), len(LIV)), np.nan, np.float32) for v in ('T', 'QV', 'QC', 'QI', 'U', 'V', 'P')}
    global QUOTA
    try:
        pm = {int(k): v for k, v in json.load(open(os.path.join(cache, 'livelli_icon2i.json')))['pressione_media'].items()}
    except Exception: pm = {}
    VIC = sorted([l for l in LIV if 400 <= pm.get(l, 0) <= 1050], key=lambda l: -pm[l])      # dal suolo verso l'alto
    QUOTA = {'t850': np.full((len(PASSI), len(sel)), np.nan, np.float32), 't500': np.full((len(PASSI), len(sel)), np.nan, np.float32), 'passi': PASSI}
    for k, gruppo in enumerate(GRUPPI):
        g = os.path.join(prova, f'mh_livelli_{k}.grib') if prova else estrai(mh, run, f'livelli{k}', set(NOMI), set(LIV), set(gruppo), cartella, log)
        buf = {}
        for nome, h, liv, v in leggi(g, sel):
            if h in ip and liv in il: S[nome][:, ip[h], il[liv]] = media(v)
            if nome in ('T', 'P') and h in ip and liv in VIC: buf.setdefault(h, {}).setdefault(nome, {})[liv] = v
        for h, d in buf.items():
            try:
                L2 = [l for l in VIC if l in d.get('T', {}) and l in d.get('P', {})]
                if len(L2) < 2: continue
                TL = np.stack([d['T'][l] for l in L2]); PL = np.stack([d['P'][l] for l in L2])
                QUOTA['t850'][ip[h]] = quota_t(TL, PL, 85000.0); QUOTA['t500'][ip[h]] = quota_t(TL, PL, 50000.0)
            except Exception as e: log('  temperatura in quota non calcolata:', h, e)
        del buf
        if not prova: os.remove(g)
    log(f'  radiosondaggi: {len(chiavi)} quadrati di 0,25°, {len(LIV)} livelli')
    return chiavi, S


def scrivi(dest, run, chiavi, S, log):
    base = os.path.join(dest, 'sond'); os.makedirs(base, exist_ok=True)
    for x in os.listdir(base):
        if x.endswith('.json'): os.remove(os.path.join(base, x))
    p = S['P'] / 100; t = S['T'] - 273.15; q = np.clip(S['QV'], 1e-7, None)
    e = q * p / (0.622 + 0.378 * q); g = np.log(e / 6.112); td = np.minimum(243.5 * g / (17.67 - g), t)
    ws = np.hypot(S['U'], S['V']) * 3.6; wd = (np.degrees(np.arctan2(-S['U'], -S['V'])) + 360) % 360
    qc = (np.nan_to_num(S['QC']) + np.nan_to_num(S['QI'])) * 1000
    R = lambda X, nd: [[None if not np.isfinite(v) else (round(float(v), nd) if nd else int(round(float(v)))) for v in riga] for riga in X]
    tempi = [(run + dt.timedelta(hours=h)).strftime('%Y-%m-%dT%H:%MZ') for h in PASSI]
    for n, (i, j) in enumerate(chiavi):
        if not np.isfinite(t[n]).any(): continue
        doc = {'run': run.strftime('%Y-%m-%dT%H:%MZ'), 'lat': i / 4, 'lon': j / 4, 'time': tempi,
               'p': R(p[n], 1), 't': R(t[n], 1), 'td': R(td[n], 1), 'ws': R(ws[n], 0), 'wd': R(wd[n], 0), 'qc': R(qc[n], 2)}
        json.dump(doc, open(os.path.join(base, f'{i}_{j}.json'), 'w'), separators=(',', ':'))
    log(f'  radiosondaggi scritti: {len(chiavi)} file')
