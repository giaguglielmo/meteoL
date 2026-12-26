"""MeteoL – campi in più di ICON-2I da Meteo-Hub (ItaliaMeteo, licenza CC BY 4.0).

I dati aperti di ICON-2I hanno solo 8 grandezze. Con l'account Meteo-Hub si chiede un'estrazione
(POST /api/data), si aspetta che sia pronta, si scarica il GRIB e si cancella la richiesta
(lo spazio dell'account è di circa 1 GB). Tre richieste per run:
  orari     raffiche, codice del tempo, indice di fulminazione           ogni ora fino a +72 h
  triorari  CAPE, quota neve, zero termico, nubi per strato, radiazione   ogni 3 ore
  quota     temperatura, umidità e vento a 1000…250 hPa (radiosondaggio)  ogni 6 ore
Le credenziali arrivano dai segreti METEOHUB_USER e METEOHUB_PASSWORD.
"""
import datetime as dt, json, os, time, urllib.error, urllib.parse, urllib.request
import numpy as np

MH = 'https://meteohub.agenziaitaliameteo.it'
DS = 'ICON_2I_SURFACE_PRESSURE_LEVELS'
UA = {'User-Agent': 'MeteoL (github.com/giaguglielmo/meteoL) meteohub.py'}
LIV_PA = [100000, 92500, 85000, 70000, 50000, 25000]

# prodotto (disciplina, categoria, numero) → nome; 'liv' sceglie i livelli tra quelli offerti
RICHIESTE = {
    'orari': {'passi': list(range(1, 73)), 'prodotti': {
        (0, 2, 22): 'gust', (0, 19, 25): 'ww', (0, 17, 192): 'lpi'}},
    'triorari': {'passi': list(range(3, 73, 3)), 'prodotti': {
        (0, 7, 6): 'cape', (0, 1, 204): 'snowlim', (0, 3, 6): 'hzero', (0, 6, 22): 'clc',
        (0, 4, 198): 'rdir', (0, 4, 199): 'rdif', (0, 0, 0): 'tg'}},                # tg: temperatura della superficie (sul mare: l'acqua)
    'quota': {'passi': list(range(6, 73, 6)), 'prodotti': {
        (0, 0, 0): 'T', (0, 1, 1): 'RH', (0, 2, 2): 'U', (0, 2, 3): 'V'}},
}

def _livello_ok(nome, l):
    d = l.get('desc', '')
    if nome == 'cape': return d == 'Mean layer'                       # CAPE "mixed layer", come ICON-EU
    if nome == 'hzero': return d.startswith('4 Level of 0 degree')
    if nome == 'tg': return l.get('style') == 'GRIB2S' and l.get('level_type') == 1
    if nome in ('T', 'RH', 'U', 'V'):
        return l.get('style') == 'GRIB2S' and l.get('level_type') == 100 and l.get('value') in LIV_PA
    return True

def _ore(tr):
    """passo di previsione (fine dell'intervallo) in ore."""
    u = tr.get('step_unit'); s = tr.get('step_len')
    if s is None: return None
    return s / 60 if u == 0 else s if u == 1 else None


class MeteoHub:
    def __init__(self, utente, password, log=print):
        self.log = log
        r = self._http('POST', '/auth/login', {'username': utente, 'password': password}, auth=False)
        t = json.loads(r)
        self.token = t if isinstance(t, str) else (t.get('token') or t.get('access_token'))
        if not self.token: raise RuntimeError('accesso a Meteo-Hub non riuscito')

    def _http(self, metodo, percorso, corpo=None, auth=True, dest=None, timeout=120, tentativi=3):
        h = dict(UA)
        if auth: h['Authorization'] = 'Bearer ' + self.token
        dati = None
        if corpo is not None:
            dati = json.dumps(corpo).encode(); h['Content-Type'] = 'application/json'
        for k in range(tentativi):
            try:
                req = urllib.request.Request(MH + percorso, data=dati, headers=h, method=metodo)
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    if dest:
                        with open(dest + '.tmp', 'wb') as f:
                            while True:
                                b = r.read(1 << 20)
                                if not b: break
                                f.write(b)
                        os.replace(dest + '.tmp', dest); return dest
                    return r.read()
            except urllib.error.HTTPError as e:
                testo = e.read()[:300]
                if e.code in (400, 401, 403, 404) or k == tentativi - 1:
                    raise RuntimeError(f'Meteo-Hub {metodo} {percorso.split("?")[0]}: {e.code} {testo!r}')
            except Exception as e:
                if k == tentativi - 1: raise
            time.sleep(5 * (k + 1))

    def campi(self, q):
        u = f'/api/fields?datasets={DS}&onlySummaryStats=false&q=' + urllib.parse.quote(q)
        return json.loads(self._http('GET', u)).get('items', {})

    def richieste(self):
        return json.loads(self._http('GET', '/api/requests?get_total=false&page=1&size=50'))

    def cancella(self, rid):
        try: self._http('DELETE', f'/api/requests/{rid}')
        except Exception as e: self.log('  Meteo-Hub: richiesta non cancellata', rid, e)

    def pulisci(self):
        """cancella le richieste MeteoL rimaste da giri precedenti (occupano spazio)."""
        for r in self.richieste():
            if str(r.get('name', '')).startswith('meteol-'): self.cancella(r['id'])

    def filtri(self, run, chiave):
        """costruisce i filtri dell'estrazione chiedendo a Meteo-Hub cosa c'è per quel run."""
        R = RICHIESTE[chiave]; passi = set(R['passi'])
        prodotti, livelli, tempi, uniche = [], [], [], set()
        def aggiungi(L, x):
            k = json.dumps(x, sort_keys=True)
            if k not in uniche: uniche.add(k); L.append(x)
        for (d, c, n), nome in R['prodotti'].items():
            it = self.campi(f'reftime:={run:%Y-%m-%d %H:%M}; product:GRIB2,80,{d},{c},{n}')
            P = [p for p in it.get('product', []) if (p.get('discipline'), p.get('category'), p.get('number')) == (d, c, n)]
            if not P: continue
            L = [l for l in it.get('level', []) if _livello_ok(nome, l)]
            T = [t for t in it.get('timerange', []) if _ore(t) in passi]
            if not L or not T: continue
            aggiungi(prodotti, P[0]); [aggiungi(livelli, l) for l in L]; [aggiungi(tempi, t) for t in T]
        if not prodotti: return None
        return {'product': prodotti, 'level': livelli, 'timerange': tempi}

    def chiedi(self, run, chiave):
        f = self.filtri(run, chiave)
        if f is None: raise RuntimeError(f'run {run:%Y-%m-%d %H} non ancora in Meteo-Hub ({chiave})')
        corpo = {'request_name': f'meteol-{chiave}-{run:%Y%m%d%H}', 'dataset_names': [DS],
                 'reftime': {'from': run.strftime('%Y-%m-%dT%H:%M:00.000Z'), 'to': run.strftime('%Y-%m-%dT%H:%M:00.000Z')},
                 'filters': f, 'only_reliable': False}
        r = json.loads(self._http('POST', '/api/data', corpo))
        return r['request_id']

    def attendi(self, rid, massimo=1500):
        t0 = time.time()
        while time.time() - t0 < massimo:
            for r in self.richieste():
                if r.get('id') == rid:
                    st = r.get('status')
                    if st == 'SUCCESS' and r.get('fileoutput'): return r['fileoutput'], r.get('filesize')
                    if st in ('FAILURE', 'REVOKED'): raise RuntimeError(f'estrazione {rid} fallita: {r.get("error_message", st)}')
            time.sleep(15)
        raise RuntimeError(f'estrazione {rid} non pronta dopo {massimo} s')

    def scarica(self, nome, dest):
        return self._http('GET', f'/api/data/{urllib.parse.quote(nome)}', dest=dest, timeout=600)


def leggi(path, sel, chiave=None):
    """(nome, ore, livello, valori sull'Italia) per ogni messaggio del GRIB estratto."""
    import eccodes
    nomi = RICHIESTE[chiave]['prodotti'] if chiave else {k: v for R in RICHIESTE.values() for k, v in R['prodotti'].items()}
    with open(path, 'rb') as f:
        while True:
            h = eccodes.codes_grib_new_from_file(f)
            if h is None: break
            try:
                gi = lambda k: eccodes.codes_get(h, k, ktype=int)
                k = (gi('discipline'), gi('parameterCategory'), gi('parameterNumber'))
                if k not in nomi: continue
                passo = gi('forecastTime'); u = gi('indicatorOfUnitOfTimeRange')
                passo = passo / 60 if u == 0 else float(passo)
                if gi('productDefinitionTemplateNumber') in (8, 11):
                    d = gi('lengthOfTimeRange'); ud = gi('indicatorOfUnitForTimeRange')
                    passo += d / 60 if ud == 0 else float(d)
                tl = gi('typeOfFirstFixedSurface')
                try:
                    sv, sf = gi('scaledValueOfFirstFixedSurface'), gi('scaleFactorOfFirstFixedSurface')
                    liv = (tl, round(sv / 10 ** sf) if sf not in (None, 255) and sv is not None else 0)
                except Exception: liv = (tl, 0)
                yield nomi[k], int(round(passo)), liv, eccodes.codes_get_values(h).astype(np.float32)[sel]
            finally:
                eccodes.codes_release(h)


def a_ore(X, passi, ore):
    """da valori ogni 3 ore a valori orari, per interpolazione lineare (prima del primo passo: costante)."""
    passi = np.asarray(passi, float); out = np.empty((len(ore), X.shape[1]), np.float32)
    for k, h in enumerate(ore):
        j = np.searchsorted(passi, h)
        if j == 0: out[k] = X[0]
        elif j >= len(passi): out[k] = X[-1]
        else:
            w = (h - passi[j - 1]) / (passi[j] - passi[j - 1]); out[k] = X[j - 1] * (1 - w) + X[j] * w
    return out


def medie_aree(A):
    """prepara medie veloci su tutte le aree (np.add.reduceat)."""
    piene = [i for i, a in enumerate(A) if len(a)]
    ordine = np.concatenate([np.asarray(A[i], np.int64) for i in piene]) if piene else np.zeros(0, np.int64)
    inizi = np.cumsum([0] + [len(A[i]) for i in piene])[:-1]
    cont = np.array([len(A[i]) for i in piene], np.float32)
    def media(v):
        out = np.full(len(A), np.nan, np.float32)
        if piene: out[piene] = np.add.reduceat(v[ordine], inizi) / cont
        return out
    return media


def carica(mh, run, sel, ore, A, cartella, log=print, prova=None):
    """Scarica le tre estrazioni del run e restituisce
       F: campi orari sulle celle in Italia (gust, ww, lpi, cape, snowlim, hzero, clc_l/m/h, ghi3)
       S: radiosondaggio medio per area {'passi', 'T','RH','U','V': array (aree, passi, livelli)}"""
    os.makedirs(cartella, exist_ok=True)
    file = {}
    if prova:
        for k in RICHIESTE: file[k] = os.path.join(prova, f'mh_{k}.grib')
    else:
        mh.pulisci()
        rid = {}
        for k in RICHIESTE:
            rid[k] = mh.chiedi(run, k); log(f'  Meteo-Hub: chiesto {k} (richiesta {rid[k]})')
        for k in RICHIESTE:
            try:
                nome, dim = mh.attendi(rid[k])
                t0 = time.time(); file[k] = mh.scarica(nome, os.path.join(cartella, f'mh_{k}.grib'))
                log(f'  Meteo-Hub: scaricato {k}, {(dim or 0) / 1e6:.0f} MB in {time.time() - t0:.0f} s')
            finally:
                mh.cancella(rid[k])
    n = len(sel); nan = np.full(n, np.nan, np.float32); T = len(ore)
    pos_ore = {h: i for i, h in enumerate(ore)}
    F = {}
    # orari
    for nome in ('gust', 'ww', 'lpi'): F[nome] = np.full((T, n), np.nan, np.float32)
    for nome, h, liv, v in leggi(file['orari'], sel, 'orari'):
        if nome in F and h in pos_ore: F[nome][pos_ore[h]] = v
    # triorari
    P3 = RICHIESTE['triorari']['passi']; i3 = {h: i for i, h in enumerate(P3)}
    G = {k: np.full((len(P3), n), np.nan, np.float32) for k in ('cape', 'snowlim', 'hzero', 'clc_h', 'clc_m', 'clc_l', 'rdir', 'rdif', 'tg')}
    strato = {0: 'clc_h', 40000: 'clc_m', 80000: 'clc_l'}
    conta = {}
    for nome, h, liv, v in leggi(file['triorari'], sel, 'triorari'):
        conta[nome] = conta.get(nome, 0) + 1
        if nome == 'snowlim': v = np.where(v > 8000, np.nan, v)          # valore mancante dove non c'è un limite della neve
        if h not in i3: continue
        if nome == 'clc':
            if liv[1] in strato: G[strato[liv[1]]][i3[h]] = v
        elif nome == 'tg':
            if liv[0] == 1: G['tg'][i3[h]] = v
        elif nome in G: G[nome][i3[h]] = v
    for k in ('cape', 'snowlim', 'hzero', 'clc_h', 'clc_m', 'clc_l', 'tg'):
        F[k] = a_ore(G[k], P3, ore)
    log('  Meteo-Hub: campi letti ' + ', '.join(f'{k} {v}' for k, v in sorted(conta.items())) +
        f" · quota neve valida nel {np.isfinite(G['snowlim']).mean() * 100:.0f}% dei punti")
    # radiazione: Meteo-Hub dà la media dall'inizio del run → media di ogni intervallo di 3 ore
    tot = G['rdir'] + G['rdif']; prec = np.zeros(n, np.float32); hp = 0
    ghi3 = np.full((T, n), np.nan, np.float32)
    for j, h in enumerate(P3):
        m = np.clip((h * tot[j] - hp * prec) / (h - hp), 0, None)
        for hh in range(hp + 1, h + 1):
            if hh in pos_ore: ghi3[pos_ore[hh]] = m
        prec, hp = tot[j], h
    F['ghi3'] = ghi3
    # in quota: media per area, subito (sono tanti campi)
    media = medie_aree(A)
    PQ = RICHIESTE['quota']['passi']; iq = {h: i for i, h in enumerate(PQ)}; il = {p: i for i, p in enumerate(LIV_PA)}
    S = {'passi': PQ, 'livelli': LIV_PA}
    for k in ('T', 'RH', 'U', 'V'): S[k] = np.full((len(A), len(PQ), len(LIV_PA)), np.nan, np.float32)
    for nome, h, liv, v in leggi(file['quota'], sel, 'quota'):
        if nome in S and h in iq and liv[0] == 100 and liv[1] in il:
            S[nome][:, iq[h], il[liv[1]]] = media(v)
    if not prova:
        for p in file.values():
            try: os.remove(p)
            except OSError: pass
    return F, S


# ---------------------------------------------------------------- grandezze derivate per area
def coseno_zenit(lat, lon, tempi_utc):
    """coseno dell'angolo zenitale del Sole (formula NOAA semplificata) per ogni istante."""
    out = []
    for t in tempi_utc:
        g = 2 * np.pi / 365 * (t.timetuple().tm_yday - 1 + (t.hour + t.minute / 60 - 12) / 24)
        dec = 0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g)
        eq = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
        tst = t.hour * 60 + t.minute + eq + 4 * lon
        ha = np.radians(tst / 4 - 180)
        la = np.radians(lat)
        out.append(np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(ha))
    return np.array(out)

def radiazione_uv_et0(lat, lon, quota, run, ore, ghi3, t2, td, vento_kmh):
    """Radiazione globale oraria, indice UV ed evapotraspirazione FAO-56 per un'area.
    ghi3: media su 3 ore della radiazione del modello; la forma dentro le 3 ore viene dal cielo sereno."""
    mezz = [run + dt.timedelta(hours=h - 0.5) for h in ore]
    cz = np.clip(coseno_zenit(lat, lon, mezz), 0, None)
    sereno = np.where(cz > 0.02, 1098 * cz * np.exp(-0.057 / np.maximum(cz, 0.02)), 0.0)
    T = len(ore); kc = np.full(T, np.nan)
    for a in range(0, T, 3):                      # rapporto tra modello e cielo sereno in ogni blocco di 3 ore
        b = min(T, a + 3); s = sereno[a:b].mean()
        if s > 5 and np.isfinite(ghi3[a]): kc[a:b] = np.clip(ghi3[a] / s, 0, 1.1)
    ghi = np.where(sereno > 0, np.nan_to_num(kc, nan=0.6) * sereno, 0.0)
    z_km = max(0.0, (quota or 0) / 1000)
    uv_sereno = 11.0 * cz ** 2.42 * (1 + 0.06 * z_km)
    uv = np.where(cz > 0.02, uv_sereno * np.clip(np.nan_to_num(kc, nan=0.6), 0, 1) ** 0.7, 0.0)
    # FAO-56, passo orario
    es = lambda x: 0.6108 * np.exp(17.27 * x / (x + 237.3))
    ea = es(np.minimum(td, t2)); D = 4098 * es(t2) / (t2 + 237.3) ** 2
    P = 101.3 * ((293 - 0.0065 * (quota or 0)) / 293) ** 5.26; gam = 0.000665 * P
    u2 = vento_kmh / 3.6 * 0.748
    Rs = ghi * 0.0036                                                   # MJ m-2 h-1
    giorno = sereno > 5
    fcd = np.where(giorno, np.clip(1.35 * np.nan_to_num(kc, nan=0.6) - 0.35, 0.05, 1), 0.7)
    Rnl = 2.043e-10 * (t2 + 273.16) ** 4 * (0.34 - 0.14 * np.sqrt(np.maximum(ea, 0))) * fcd
    Rn = 0.77 * Rs - Rnl
    Gs = np.where(giorno, 0.1, 0.5) * Rn
    et0 = (0.408 * D * (Rn - Gs) + gam * 37 / (t2 + 273) * u2 * (es(t2) - ea)) / (D + gam * (1 + 0.34 * u2))
    return ghi, uv, np.clip(et0, 0, None)


def sondaggio(S, i, run):
    """radiosondaggio previsto di un'area, pronto per il JSON."""
    t = S['T'][i] - 273.15; rh = np.clip(S['RH'][i], 1, 100); u, v = S['U'][i], S['V'][i]
    if not np.isfinite(t).any(): return None
    a, b = 17.625, 243.04
    g = np.log(rh / 100) + a * t / (b + t); td = b * g / (a - g)
    ws = np.hypot(u, v) * 3.6; wd = (np.degrees(np.arctan2(-u, -v)) + 360) % 360
    r = lambda X, nd: [[None if not np.isfinite(x) else round(float(x), nd) if nd else int(round(float(x))) for x in riga] for riga in X]
    return {'time': [(run + dt.timedelta(hours=h)).strftime('%Y-%m-%dT%H:%MZ') for h in S['passi']], 'p': [p // 100 for p in S['livelli']],
            't': r(t, 1), 'td': r(td, 1), 'ws': r(ws, 0), 'wd': r(wd, 0)}
