"""MeteoL – mare dal modello WW3 MEDITA di ItaliaMeteo-ARPAE (Meteo-Hub ARCO, licenza CC BY 4.0).

Archivio Zarr v2 su griglia non strutturata (circa 220 000 nodi nel Mediterraneo), una corsa al giorno
alle 00 UTC, passi orari da -23 a +72 ore. Si legge direttamente con HTTP (autenticazione Basic con
email e chiave ARCO) e numcodecs, senza xarray: per ogni variabile servono 16 pezzi da circa 4 MB.
Per ogni area costiera: nodi di mare entro pochi km dal confine → mediana dell'altezza d'onda, direzione
media (vettoriale), mediana del periodo di picco. La temperatura dell'acqua viene da ICON-2I (temperatura
della superficie, Meteo-Hub) sugli stessi punti.
"""
import base64, datetime as dt, json, math, os, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np

BASE = 'https://meteohub.agenziaitaliameteo.it/api/arco/ww3.zarr/'
COSTA_KM = 5.0          # un'area è costiera se il mare è entro questa distanza dal confine
FASCIA_KM = 6.0         # nodi presi: fino a questa distanza oltre il più vicino
MAX_NODI = 400


class WW3:
    def __init__(self, utente, chiave, log=print):
        self.tok = base64.b64encode(f'{utente}:{chiave}'.encode()).decode(); self.log = log
        self.M = json.loads(self.get('.zmetadata'))['metadata']

    def get(self, p, tentativi=3):
        for k in range(tentativi):
            try:
                req = urllib.request.Request(BASE + p, headers={'Authorization': 'Basic ' + self.tok, 'User-Agent': 'MeteoL ww3.py'})
                with urllib.request.urlopen(req, timeout=120) as r: return r.read()
            except Exception as e:
                if k == tentativi - 1: raise
                time.sleep(4 * (k + 1))

    def pezzo(self, nome, idx):
        import numcodecs
        a = self.M[nome + '/.zarray']; sep = a.get('dimension_separator') or '.'
        b = self.get(nome + '/' + sep.join(map(str, idx)))
        c = numcodecs.get_codec(a['compressor']) if a.get('compressor') else None
        x = np.frombuffer(c.decode(b) if c else b, dtype=a['dtype']).reshape(a['chunks'])
        return x

    def ultima_corsa(self):
        n = self.M['forecast_reference_time/.zarray']['shape'][0]
        frt = int(self.pezzo('forecast_reference_time', [n - 1])[0])
        return n - 1, dt.datetime.fromtimestamp(frt, dt.timezone.utc)

    def passi(self):
        a = self.M['time/.zarray']; nch = -(-a['shape'][0] // a['chunks'][0])
        return np.concatenate([self.pezzo('time', [i]) for i in range(nch)])[:a['shape'][0]]

    def nodi(self):
        return self.pezzo('latitude', [0]).astype(np.float64), self.pezzo('longitude', [0]).astype(np.float64)

    def serie(self, ir, var, nodi):
        """valori (passi, nodi scelti) di una variabile per la corsa ir."""
        a = self.M[var + '/.zarray']; ct = a['chunks'][1]; nt = a['shape'][1]
        idx = list(range(-(-nt // ct)))
        def uno(j): return j, self.pezzo(var, [ir, j, 0])[0][:, nodi]
        out = np.full((nt, len(nodi)), np.nan, np.float32)
        with ThreadPoolExecutor(6) as ex:
            for j, x in ex.map(uno, idx): out[j * ct:j * ct + x.shape[0]] = x
        return out


def km(la1, lo1, la2, lo2):
    k = math.cos(math.radians(42))
    return np.hypot((la2 - la1) * 111.2, (lo2 - lo1) * 111.2 * k)


def nodi_costieri(aree, lat, lon, log=print):
    """per ogni area: indici dei nodi di mare vicini (lista vuota se l'area non è sulla costa) e distanza minima."""
    it = np.where((lat > 35) & (lat < 47.6) & (lon > 6) & (lon < 19.6))[0]
    la, lo = lat[it], lon[it]
    G = {}
    for i, (y, x) in enumerate(zip(np.floor(la / .05).astype(int), np.floor(lo / .05).astype(int))): G.setdefault((y, x), []).append(i)
    G = {k: np.array(v) for k, v in G.items()}
    out = []; t0 = time.time(); nc = 0
    for a in aree:
        P = [p for poly in a['poly'] for p in poly[0]]
        if not P: out.append(([], None)); continue
        P = np.array(P[::max(1, len(P) // 250)], np.float64)
        x0, y0 = P[:, 0].min() - .1, P[:, 1].min() - .1; x1, y1 = P[:, 0].max() + .1, P[:, 1].max() + .1
        cand = [G[(y, x)] for y in range(int(math.floor(y0 / .05)), int(math.floor(y1 / .05)) + 1)
                for x in range(int(math.floor(x0 / .05)), int(math.floor(x1 / .05)) + 1) if (y, x) in G]
        if not cand: out.append(([], None)); continue
        c = np.concatenate(cand)
        D = km(P[:, 1][:, None], P[:, 0][:, None], la[c][None, :], lo[c][None, :]).min(axis=0)   # distanza di ogni nodo dal confine
        dmin = float(D.min())
        if dmin > COSTA_KM: out.append(([], None)); continue
        sel = c[D <= dmin + FASCIA_KM]
        if len(sel) > MAX_NODI: sel = sel[np.linspace(0, len(sel) - 1, MAX_NODI).astype(int)]
        out.append((it[sel].tolist(), round(dmin, 1))); nc += 1
    log(f'  WW3: {nc} aree costiere su {len(aree)} in {time.time() - t0:.0f} s')
    return out


def nodi_in_cache(cache, impr, aree, cl, log=print):
    f = os.path.join(cache, f'mare_nodi_{impr}.json')
    if os.path.exists(f):
        Z = json.load(open(f))
        if len(Z['nodi']) == len(aree): return Z
    lat, lon = cl.nodi()
    N = nodi_costieri(aree, lat, lon, log)
    usati = sorted({n for nn, _ in N for n in nn})
    Z = {'nodi': [nn for nn, _ in N], 'km': [d for _, d in N], 'lat': [float(lat[n]) for n in usati], 'lon': [float(lon[n]) for n in usati], 'usati': usati}
    json.dump(Z, open(f, 'w'))
    return Z


def calcola(cl, cache, impr, aree, log=print):
    """legge l'ultima corsa e restituisce le serie per area costiera, salvate anche nella cache."""
    ir, run = cl.ultima_corsa()
    Z = nodi_in_cache(cache, impr, aree, cl, log)
    usati = np.array(Z['usati'], np.int64)
    if not len(usati): raise RuntimeError('nessun nodo costiero')
    pos = {n: k for k, n in enumerate(Z['usati'])}
    t0 = time.time()
    passi = cl.passi()
    V = {v: cl.serie(ir, v, usati) for v in ('hs', 'dir', 'fp')}
    log(f'  WW3: corsa {run:%Y-%m-%d %H} letta in {time.time() - t0:.0f} s ({len(usati)} nodi)')
    tempi = np.array([int((run + dt.timedelta(hours=float(h))).timestamp()) for h in passi])
    R = {}
    for i, a in enumerate(aree):
        nn = Z['nodi'][i]
        if not nn: continue
        k = [pos[n] for n in nn]
        hs = V['hs'][:, k]; d = np.radians(V['dir'][:, k]); fp = V['fp'][:, k]
        with np.errstate(all='ignore'):
            h = np.nanmedian(hs, axis=1)
            w = np.nan_to_num(hs, nan=0)
            dd = (np.degrees(np.arctan2((np.sin(d) * w).sum(1), (np.cos(d) * w).sum(1))) + 360) % 360
            tp = np.nanmedian(np.where(fp > 0.03, 1 / fp, np.nan), axis=1)
        R[a['id']] = {'hs': h, 'dir': dd, 'tp': tp, 'km': Z['km'][i]}
    np.savez_compressed(os.path.join(cache, 'mare_serie.npz'), run=run.strftime('%Y-%m-%dT%H:%MZ'), tempi=tempi,
                        ids=np.array(list(R)), hs=np.stack([r['hs'] for r in R.values()]), dir=np.stack([r['dir'] for r in R.values()]),
                        tp=np.stack([r['tp'] for r in R.values()]), km=np.array([r['km'] for r in R.values()], np.float32))
    return run


def sst_da_icon(cache, impr, aree, M2, tg, run2i, log=print):
    """temperatura dell'acqua per area costiera: temperatura della superficie di ICON-2I sulle celle dei nodi WW3."""
    f = os.path.join(cache, f'mare_nodi_{impr}.json')
    if not os.path.exists(f): return False
    Z = json.load(open(f))
    if len(Z['nodi']) != len(aree): return False
    chiave = {(int(round(y / .02)), int(round(x / .02))): i for i, (y, x) in enumerate(zip(M2['lat'], M2['lon']))}
    cella = {n: chiave.get((int(round(y / .02)), int(round(x / .02)))) for n, y, x in zip(Z['usati'], Z['lat'], Z['lon'])}
    ids, S = [], []
    for i, a in enumerate(aree):
        cc = [cella[n] for n in Z['nodi'][i] if cella.get(n) is not None]
        if not cc: continue
        with np.errstate(all='ignore'): s = np.nanmedian(tg[:, cc], axis=1) - 273.15
        s = np.where((s > -2) & (s < 35), s, np.nan)
        ids.append(a['id']); S.append(s)
    if not ids: return False
    tempi = np.array([int((run2i + dt.timedelta(hours=h)).timestamp()) for h in M2['ore']])
    np.savez_compressed(os.path.join(cache, 'mare_sst.npz'), tempi=tempi, ids=np.array(ids), sst=np.stack(S).astype(np.float32))
    log(f'  temperatura dell\'acqua per {len(ids)} aree costiere')
    return True


def scrivi(cache, dest, roma, log=print):
    """file dati/mare/a/<id>.json per ogni area costiera (onde da WW3, acqua da ICON-2I se disponibile)."""
    f = os.path.join(cache, 'mare_serie.npz')
    if not os.path.exists(f): return 0
    z = np.load(f); tempi = z['tempi']; ids = list(z['ids'])
    SST = {}
    fs = os.path.join(cache, 'mare_sst.npz')
    if os.path.exists(fs):
        s = np.load(fs); pos = {int(t): k for k, t in enumerate(s['tempi'])}
        idx = np.array([pos.get(int(t), -1) for t in tempi])
        for k, i in enumerate(s['ids']):
            v = s['sst'][k]; SST[str(i)] = np.where(idx >= 0, v[np.clip(idx, 0, None)], np.nan)
    tl = [dt.datetime.fromtimestamp(int(t), dt.timezone.utc).astimezone(roma).strftime('%Y-%m-%dT%H:%M') for t in tempi]
    base = os.path.join(dest, 'mare', 'a'); os.makedirs(base, exist_ok=True)
    L = lambda x, nd: [None if not np.isfinite(v) else (round(float(v), nd) if nd else int(round(float(v)))) for v in x]
    for k, i in enumerate(ids):
        doc = {'run': str(z['run']), 'fonte': 'WW3 MEDITA (ItaliaMeteo-ARPAE)', 'km': round(float(z['km'][k]), 1), 'time': tl,
               'hs': L(z['hs'][k], 2), 'dir': L(z['dir'][k], 0), 'tp': L(z['tp'][k], 1)}
        if str(i) in SST and np.isfinite(SST[str(i)]).any(): doc['sst'] = L(SST[str(i)], 1)
        json.dump(doc, open(os.path.join(base, f'{i}.json'), 'w'), separators=(',', ':'))
    log(f'  mare scritto per {len(ids)} aree costiere')
    return len(ids)
