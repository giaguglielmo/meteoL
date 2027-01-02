"""MeteoL – numeri per il bollettino della home "Italia", dai campi di ICON-2I su tutto il territorio.

Non si usano singole città: l'Italia è divisa in grandi zone e per ognuna si guardano tutti i punti del modello
che vi cadono (circa 2 km). Il testo lo scrive il sito; qui si prepara dati/icon2i/bollettino.json.

Per ogni giorno e per ogni finestra che va dalle 0, 3, 6 … 21 a mezzanotte (così durante il giorno si guardano
solo le ore che restano), ogni zona ha questi valori:
  0 f    quota di territorio con almeno 1 mm
  1 q2   dove piove, quota con precipitazioni almeno moderate
  2 q3   dove piove, quota con precipitazioni almeno forti
  3 m    pioggia media sulla zona (mm): serve per capire quando piove
  4 sn   dove piove, quota in cui cade soprattutto neve
  5 qn   quota neve (m), mediana
  6 tem  quota di territorio con temporali
  7 c    nuvolosità media (%), nelle ore di luce se ce ne sono
  8 neb  quota di territorio con almeno 3 ore di nebbia
  9 g50  raffica massima: valore tipico della zona (km/h)
 10 g95  raffica massima: valore nei punti più esposti
 11 dir  direzione media del vento (gradi)
Per le temperature (chiave "t"): massime (20°, 80° percentile), minime (20°, 80°), massima nei punti più caldi (95°), minima mediana;
chiave "a": scarto della temperatura a 850 hPa dalla media 1991-2020 del periodo e posizione rispetto al 10° e 90° percentile.
Le soglie debole/moderata/forte sono le stesse dei simboli del sito (totale e ora più intensa insieme).
"""
import datetime as dt, glob, hashlib, json, os
import numpy as np

PROV = {'a': 'AO VB', 'b': 'TO CN AT AL BI NO VC', 'c': 'MI MB LO PV CR MN BS BG CO LC VA', 'd': 'SO BZ TN BL', 'e': 'VE PD RO VI VR TV',
        'f': 'UD PN GO TS', 'g': 'GE SV IM SP', 'h': 'PC PR RE MO BO FE RA FC RN', 'j': 'FI LI GR AR LU PI PO PT SI MS', 'k': 'PG TR',
        'l': 'PU AN MC FM AP', 'm': 'RM VT RI FR LT', 'n': 'AQ PE CH TE', 'u': 'CA SU SS NU OR', 'o': 'CB IS', 'p': 'NA CE AV SA BN',
        'q': 'BA BT FG TA BR LE', 'r': 'PZ MT', 's': 'CS CZ RC KR VV', 't': 'PA TP AG CL EN CT ME SR RG'}
# parti alpine delle province che hanno anche pianura
ALPI = {'TO': ('a', lambda la, lo: lo < 7.35), 'CN': ('a', lambda la, lo: (lo < 7.25) | (la < 44.28)), 'BI': ('a', lambda la, lo: la > 45.68),
        'VC': ('a', lambda la, lo: la > 45.70), 'BG': ('d', lambda la, lo: la > 45.85), 'BS': ('d', lambda la, lo: la > 45.80),
        'CO': ('d', lambda la, lo: la > 46.0), 'LC': ('d', lambda la, lo: la > 45.95), 'VI': ('d', lambda la, lo: la > 45.80),
        'VR': ('d', lambda la, lo: la > 45.60), 'PN': ('d', lambda la, lo: la > 46.15), 'UD': ('d', lambda la, lo: la > 46.25)}

def zone(sito, cache, lat, lon):
    """zona (lettera) → indici delle celle; il risultato resta in cache finché non cambia la griglia."""
    import shapely
    k = hashlib.md5(np.round(np.array([len(lat), lat.min(), lat.max(), lon.min(), lon.max()], float), 3).tobytes() + open(__file__, 'rb').read()).hexdigest()[:10]
    f = os.path.join(cache, f'zone_bollettino_{k}.npz')
    if os.path.exists(f):
        with np.load(f) as Z: return {n: Z[n] for n in Z.files}
    for v in glob.glob(os.path.join(cache, 'zone_bollettino_*.npz')): os.remove(v)
    di = {s: z for z, L in PROV.items() for s in L.split()}
    chi = np.full(len(lat), '', dtype='<U1')
    for r in sorted(glob.glob(os.path.join(sito, 'regioni', '*.json'))):
        for s, comuni in json.load(open(r, encoding='utf-8')).items():
            if s not in di: continue
            P = shapely.union_all([shapely.make_valid(shapely.Polygon(p[0], p[1:])) for c in comuni for p in c[3] if len(p[0]) >= 4])
            x0, y0, x1, y1 = P.bounds
            i = np.where((lon >= x0) & (lon <= x1) & (lat >= y0) & (lat <= y1))[0]
            shapely.prepare(P); i = i[shapely.contains_xy(P, lon[i], lat[i])]
            chi[i] = di[s]
            if s in ALPI: z, dove = ALPI[s]; chi[i[dove(lat[i], lon[i])]] = z
    Z = {z: np.where(chi == z)[0] for z in PROV}
    np.savez_compressed(f, **Z)
    return Z

def riempi(X):
    """ore mancanti nel file del modello: media tra l'ora prima e quella dopo."""
    ok = np.where(np.isfinite(X).any(1))[0]
    if len(ok) in (0, len(X)): return X
    X = X.copy()
    for i in range(len(X)):
        if i in ok: continue
        a, b = ok[ok < i], ok[ok > i]
        if len(a) and len(b): X[i] = (X[a[-1]] + X[b[0]]) / 2
        elif len(a) or len(b): X[i] = X[a[-1] if len(a) else b[0]]
    return X

def livelli(tot, picco):
    """1 debole, 2 moderata, 3 forte o più: come livPeriodo(livTotG, livPicco) nel sito."""
    a = np.digitize(tot, [10, 20, 50, 100]) + 1; b = np.digitize(picco, [3, 8, 15, 30]) + 1
    return np.where(b > a, (a + b + 1) // 2, (a + b) // 2)

def anomalie(quota, run, tz, tutte, lat, lon, fette):
    """scarto della temperatura a 850 hPa dalla media del periodo: giorno → zona → [°C, -1/0/1 fuori dai percentili 10-90]."""
    C = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'clima_t850.json')))
    la, lo = np.array(C['lat']), np.array(C['lon']); y, x = lat[tutte], lon[tutte]
    j = np.clip(((la[0] - y) / 2.5).astype(int), 0, len(la) - 2); i = np.clip(((x - lo[0]) / 2.5).astype(int), 0, len(lo) - 2)
    fy = (la[0] - y) / 2.5 - j; fx = (x - lo[0]) / 2.5 - i
    def punto(k, g):
        A = np.array(C[k][min(g.timetuple().tm_yday, 365) - 1], float) / 10
        return (A[j, i] * (1 - fx) + A[j, i + 1] * fx) * (1 - fy) + (A[j + 1, i] * (1 - fx) + A[j + 1, i + 1] * fx) * fy
    P = {}
    for n, h in enumerate(quota['passi']):
        T = quota['t850'][n][tutte] - 273.15
        if np.isfinite(T).any(): P.setdefault((run + dt.timedelta(hours=int(h))).astimezone(tz).date(), []).append(T)
    out = {}
    for g, L in P.items():
        T = np.nanmean(np.stack(L), 0); m, a, b = punto('media', g), punto('p10', g), punto('p90', g); out[g.isoformat()] = {}
        for z, s in fette.items():
            t = float(np.nanmean(T[s])); out[g.isoformat()][z] = [round(t - float(m[s].mean()), 1), -1 if t < a[s].mean() else 1 if t > b[s].mean() else 0]
    return out

def scrivi(dest, M, Fmh, sito, cache, tz, liscia, bulbo_umido, log=print, quota=None):
    F, run = M['F'], M['run']; lat, lon = np.asarray(M['lat']), np.asarray(M['lon'])
    Z = zone(sito, cache, lat, lon)
    tutte = np.concatenate([Z[z] for z in PROV]); inizio = np.cumsum([0] + [len(Z[z]) for z in PROV])
    fette = {z: slice(inizio[i], inizio[i + 1]) for i, z in enumerate(PROV)}
    di = lambda X: riempi(np.asarray(X[:, tutte], np.float32))
    mancano = len(M.get('stimate') or [])
    t2 = di(F['t2m']) - 273.15; td = di(F['td2m']) - 273.15
    P = np.clip(di(liscia(np.clip(F['tp'], 0, None), lat, lon)), 0, None)
    N = P * np.clip(1.5 - bulbo_umido(t2, np.minimum(td, t2)), 0, 1)
    C, U, V = di(F['tcc']), di(F['u10']), di(F['v10'])
    mh = Fmh or {}
    G = di(mh['gust']) * 3.6 if 'gust' in mh else np.hypot(U, V) * 3.6 * 1.5
    W = np.nan_to_num(mh['ww'][:, tutte]) if 'ww' in mh else np.zeros_like(P)
    L = np.nan_to_num(mh['lpi'][:, tutte]) if 'lpi' in mh else np.zeros_like(P)
    Q = mh['snowlim'][:, tutte] if 'snowlim' in mh else np.full_like(P, np.nan)
    if 'hzero' in mh: Q = np.where(np.isfinite(Q), Q, mh['hzero'][:, tutte] - 300)
    fine = [(run + dt.timedelta(hours=int(h))).astimezone(tz) for h in M['ore']]      # ogni valore orario finisce a quest'ora
    ini = [t - dt.timedelta(hours=1) for t in fine]
    giorni = {}
    for g in sorted({t.date() for t in ini}):
        D = [i for i, t in enumerate(ini) if t.date() == g]
        if ini[D[-1]].hour != 23: continue                              # il modello non arriva a mezzanotte
        o = {'t': {}, 'f': []}
        if len(D) >= 12:
            for z, s in fette.items():
                mx, mn = t2[D][:, s].max(0), t2[D][:, s].min(0)
                o['t'][z] = [int(round(float(np.percentile(a, p)))) for a, p in ((mx, 20), (mx, 80), (mn, 20), (mn, 80), (mx, 95), (mn, 50))]
        for h0 in range(0, 24, 3):
            I = [i for i in D if ini[i].hour >= h0]
            if ini[I[0]].hour > h0 + 2: o['f'].append(None); continue    # la corsa comincia più tardi
            R = {}
            luce = [i for i in I if 7 <= ini[i].hour < 18] or I
            for z, s in fette.items():
                p, n = P[I][:, s], N[I][:, s]; tot = p.sum(0); b = tot >= 1; nb = max(int(b.sum()), 1)
                lv = livelli(tot, p.max(0))[b]
                q = Q[I][:, s][(p >= .2)]; q = q[np.isfinite(q)]
                g1 = G[I][:, s]; gm = g1.max(0); u, v = U[I][:, s], V[I][:, s]; peso = np.hypot(u, v)
                R[z] = [round(float(b.mean()), 2), round(float((lv >= 2).sum() / nb), 2), round(float((lv >= 3).sum() / nb), 2), round(float(tot.mean()), 1),
                        round(float((n.sum(0) >= tot * .5)[b].sum() / nb), 2), int(round(float(np.median(q)), -1)) if len(q) > 20 else None,
                        round(float(((W[I][:, s] >= 95) | (L[I][:, s] >= 5)).any(0).mean()), 2), int(round(float(np.nanmean(C[luce][:, s])))),
                        round(float((np.isin(W[I][:, s], (45, 48)).sum(0) >= 3).mean()), 2), int(np.percentile(gm, 50)), int(np.percentile(gm, 95)),
                        int(round(float(np.degrees(np.arctan2(-(u * peso).sum(), -(v * peso).sum())) % 360)))]
            o['f'].append(R)
        giorni[g.isoformat()] = o
    try:
        for g, v in (anomalie(quota, run, tz, tutte, lat, lon, fette) if quota else {}).items():
            if g in giorni: giorni[g]['a'] = v
    except Exception as e: log('  anomalie della temperatura non calcolate:', e)
    # temperature di ieri, e di oggi se la corsa comincia a giornata avviata: dalla corsa precedente
    try:
        V = json.load(open(os.path.join(dest, 'icon2i', 'bollettino.json')))['giorni']; primo = min(giorni)
        ieri = (dt.date.fromisoformat(primo) - dt.timedelta(days=1)).isoformat()
        if V.get(ieri, {}).get('t'): giorni[ieri] = {'t': V[ieri]['t'], 'f': []}
        if not giorni[primo]['t'] and V.get(primo, {}).get('t'): giorni[primo]['t'] = V[primo]['t']
    except Exception: pass
    os.makedirs(os.path.join(dest, 'icon2i'), exist_ok=True)
    with open(os.path.join(dest, 'icon2i', 'bollettino.json'), 'w') as f:
        json.dump({'run': run.strftime('%Y-%m-%dT%H:%MZ'), 'aggiornato': dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%MZ'), 'mancano': mancano, 'giorni': giorni}, f, separators=(',', ':'))
    log(f'  bollettino: {len(tutte)} punti in {len(PROV)} zone, giorni {", ".join(giorni)}' + (f', {mancano} ore stimate' if mancano else ''))
