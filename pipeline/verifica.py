"""MeteoL – verifica delle previsioni di pioggia con il radar della Protezione Civile.

Ogni volta che gira (qualche volta al giorno, da GitHub Actions):
  1. osservato: per ogni giorno (UTC) degli ultimi 7 non ancora salvato, somma le 24 cumulate
     orarie del radar (prodotto SRT1, GeoTIFF) su una griglia comune di 0,1° (circa 10 km);
     una cella vale solo se il radar l'ha coperta in almeno 22 ore su 24;
  2. previsto: per ogni modello pubblicato dal sito (ICON-2I, ICON-EU, ECMWF, GFS), se c'è una corsa
     delle 00 o delle 12 UTC non ancora archiviata, salva la pioggia prevista giorno per giorno
     sulla stessa griglia;
  3. punteggi: confronta ogni giorno osservato con ogni previsione archiviata che lo copriva,
     separando i giorni di anticipo (giorno 1 = le prime 24 ore dopo la corsa, giorno 2, …).

Tutto finisce nella cartella verifica/ del repository:
  verifica/oss/AAAA-MM-GG.npz        pioggia osservata (codice √mm×18, 255 = non valido) e ore coperte
  verifica/prev/<modello>/AAAAMMGGHH.npz  pioggia prevista per ogni giorno della corsa
  verifica/punteggi.json             una riga per giorno, modello, corsa
  verifica/mappe.npz                 somme cella per cella, per le mappe di dove ogni modello sbaglia

Avvertenze sul radar: oltre le montagne, lontano dalle antenne e con la neve sottostima; ci sono echi
fissi che sembrano pioggia. Per questo si usano solo le celle coperte quasi tutto il giorno e, quando ci
saranno abbastanza giorni, una maschera delle celle sospette (pioggia in giorni quasi asciutti ovunque).
"""
import datetime as dt, io, json, os, sys, time, urllib.request
import numpy as np

SITO = os.environ.get('METEOL_SITO', 'https://giaguglielmo.github.io/meteoL')
RADAR = 'https://radar-api.protezionecivile.it'
BASE = os.environ.get('METEOL_VERIFICA', 'verifica')
MODELLI = ['icon2i', 'iconeu', 'ecmwf', 'gfs']
# griglia comune: centri da 47,5 °N a 36,0 °N e da 6,0 °E a 19,0 °E, ogni 0,1°
RIS, NORD, OVEST, NY, NX = 0.1, 47.5, 6.0, 116, 131
SOGLIE = (1, 10, 30)
GIORNI_RADAR = 7          # quanti giorni indietro si prova a recuperare il radar
TIENI = 150               # giorni di archivio conservati
UA = {'User-Agent': 'MeteoL verifica (github.com/giaguglielmo/meteoL)'}

def log(*a): print(*a, flush=True)

def leggi(url, dati=None, tentativi=3, tipo=None):
    for k in range(tentativi):
        try:
            h = dict(UA)
            if tipo: h['Content-Type'] = tipo
            with urllib.request.urlopen(urllib.request.Request(url, data=dati, headers=h), timeout=90) as r:
                return r.read()
        except Exception as e:
            if k == tentativi - 1: raise
            time.sleep(3 * (k + 1))

def codifica(p):
    ok = np.isfinite(p)
    c = np.clip(np.rint(np.sqrt(np.clip(np.where(ok, p, 0), 0, None)) * 18), 0, 254).astype(np.uint8)
    c[~ok] = 255
    return c

def decodifica(c):
    p = (c.astype(np.float32) / 18) ** 2
    p[c == 255] = np.nan
    return p

def giorno(s): return dt.datetime.strptime(s, '%Y-%m-%d').replace(tzinfo=dt.timezone.utc)

# ------------------------------------------------------------------ osservato (radar)
def radar_ora(t):
    """cumulata dell'ora che finisce a t (UTC) sulla griglia comune, e frazione di celle coperte."""
    import rasterio
    from rasterio.warp import reproject, Resampling
    from rasterio.transform import from_origin
    j = json.loads(leggi(f'{RADAR}/downloadProduct', json.dumps({'productType': 'SRT1', 'productDate': int(t.timestamp() * 1000)}).encode(), tipo='application/json'))
    if not j.get('url'): return None
    b = leggi(j['url'])
    dst_t = from_origin(OVEST - RIS / 2, NORD + RIS / 2, RIS, RIS)
    with rasterio.MemoryFile(b) as mf, mf.open() as ds:
        x = ds.read(1).astype(np.float32)
        nd = ds.nodata
        ok = np.isfinite(x) & (x >= 0)
        if nd is not None: ok &= x != nd
        x[~ok] = np.nan
        out = np.full((NY, NX), np.nan, np.float32); fr = np.zeros((NY, NX), np.float32)
        reproject(x, out, src_transform=ds.transform, src_crs=ds.crs, dst_transform=dst_t, dst_crs='EPSG:4326',
                  src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.average)
        reproject(ok.astype(np.float32), fr, src_transform=ds.transform, src_crs=ds.crs, dst_transform=dst_t, dst_crs='EPSG:4326',
                  resampling=Resampling.average)
    out[fr < 0.7] = np.nan
    return out

def osservato(d):
    f = os.path.join(BASE, 'oss', d.strftime('%Y-%m-%d') + '.npz')
    if os.path.exists(f): return False
    tot = np.zeros((NY, NX), np.float32); ore = np.zeros((NY, NX), np.uint8); lette = 0
    for h in range(1, 25):
        t = d + dt.timedelta(hours=h)
        try:
            x = radar_ora(t)
        except Exception as e:
            log('   radar', t.strftime('%d/%m %H:%M'), 'non letto:', e); x = None
        if x is None: continue
        lette += 1; v = np.isfinite(x); tot[v] += x[v]; ore[v] += 1
    if lette < 20:
        log('  radar', d.date(), f'solo {lette} ore su 24: giorno non salvato (si riprova al prossimo giro)'); return False
    p = np.where(ore >= 22, tot * 24 / np.maximum(ore, 1), np.nan).astype(np.float32)
    os.makedirs(os.path.dirname(f), exist_ok=True)
    np.savez_compressed(f, p=codifica(p), ore=ore)
    log('  radar', d.date(), f'{lette} ore lette, celle valide {int(np.isfinite(p).sum())}, media {np.nanmean(p):.1f} mm')
    return True

# ------------------------------------------------------------------ previsto (campi pubblicati dal sito)
def sulla_griglia(val, I):
    """porta un campo del modello (griglia regolare nord→sud) sulla griglia comune, con la media delle celle."""
    ny, nx = val.shape
    la = I['nord'] - np.arange(ny) * I['ris']; lo = I['ovest'] + np.arange(nx) * I['ris']
    LO, LA = np.meshgrid(lo, la)
    r = np.rint((NORD - LA) / RIS).astype(int); c = np.rint((LO - OVEST) / RIS).astype(int)
    ok = (r >= 0) & (r < NY) & (c >= 0) & (c < NX) & np.isfinite(val)
    k = (r * NX + c)[ok]
    s = np.bincount(k, val[ok], NY * NX); n = np.bincount(k, None, NY * NX)
    out = np.where(n > 0, s / np.maximum(n, 1), np.nan).reshape(NY, NX).astype(np.float32)
    # celle più piccole della griglia del modello (GFS ed ECMWF a 0,25°): si riempiono dai vicini
    if I['ris'] > RIS:
        from scipy.ndimage import generic_filter
        vuote = ~np.isfinite(out)
        if vuote.any():
            piena = generic_filter(out, np.nanmean, size=3, mode='nearest')
            out[vuote] = piena[vuote]
    return out

def png(b):
    import imagecodecs
    return imagecodecs.png_decode(b)

def previsto(m):
    try:
        I = json.loads(leggi(f'{SITO}/dati/{m}/campi/indice.json'))
    except Exception as e:
        log('  ', m, 'indice non letto:', e); return False
    run = dt.datetime.strptime(I['run'], '%Y-%m-%dT%H:%MZ').replace(tzinfo=dt.timezone.utc)
    if run.hour not in (0, 6, 12, 18) or 'p' not in I.get('strati', []): return False
    f = os.path.join(BASE, 'prev', m, run.strftime('%Y%m%d%H') + '.npz')
    if os.path.exists(f): return False
    passi = I['passi']; ps = I.get('ps', {}).get('p', passi)
    per_giorno = {}
    for h in passi:
        if h not in ps: continue
        t = run + dt.timedelta(hours=h)                  # fine del passo di 3 ore
        g = (t - dt.timedelta(seconds=1)).strftime('%Y-%m-%d')
        try:
            c = png(leggi(f'{SITO}/dati/{m}/campi/{h:03d}/p.png'))
        except Exception as e:
            log('   ', m, h, 'non letto:', e); continue
        if c.ndim == 3: c = c[..., 0]
        x = sulla_griglia(decodifica(c), I)
        s, n = per_giorno.get(g, (np.zeros((NY, NX), np.float32), 0))
        per_giorno[g] = (s + np.nan_to_num(x), n + 1) if np.isfinite(x).any() else (s, n)
    salva = {}
    for g, (s, n) in per_giorno.items():
        d0 = giorno(g)
        if d0 < run: continue                             # giorno già cominciato prima della corsa
        if n < 8: continue                                # servono tutti gli 8 passi di 3 ore del giorno
        salva['g' + g] = codifica(s)
    if not salva: return False
    os.makedirs(os.path.dirname(f), exist_ok=True)
    np.savez_compressed(f, **salva)
    log('  ', m, run.strftime('%d/%m %H UTC'), 'giorni salvati:', ', '.join(sorted(k[1:] for k in salva)))
    return True

# ------------------------------------------------------------------ punteggi
def fss(f, o, soglia, lato=5):
    """Fractions Skill Score: confronta la frazione di celle sopra soglia in finestre di lato×lato celle."""
    from scipy.ndimage import uniform_filter
    v = np.isfinite(f) & np.isfinite(o)
    if v.sum() < 50: return None
    F = uniform_filter(((f >= soglia) & v).astype(float), lato, mode='constant')
    O = uniform_filter(((o >= soglia) & v).astype(float), lato, mode='constant')
    W = uniform_filter(v.astype(float), lato, mode='constant')
    k = W > .5
    F, O = F[k] / W[k], O[k] / W[k]
    den = np.sum(F ** 2) + np.sum(O ** 2)
    if den == 0: return None
    return round(float(1 - np.sum((F - O) ** 2) / den), 3)

def maschera_sospette(oss):
    """celle che danno pioggia anche nei giorni quasi asciutti ovunque: echi fissi o disturbi."""
    asciutti = [p for p in oss.values() if np.nanmean(p) < 0.3]
    if len(asciutti) < 10: return np.zeros((NY, NX), bool)
    A = np.stack(asciutti)
    return np.nanmean(A >= 1, 0) > 0.3

def punteggi():
    fo = os.path.join(BASE, 'punteggi.json')
    P = json.load(open(fo)) if os.path.exists(fo) else {'righe': []}
    fatti = {(r['d'], r['m'], r['r']) for r in P['righe']}
    oss = {}
    for n in sorted(os.listdir(os.path.join(BASE, 'oss'))) if os.path.isdir(os.path.join(BASE, 'oss')) else []:
        with np.load(os.path.join(BASE, 'oss', n)) as z: oss[n[:10]] = decodifica(z['p'])
    if not oss: return 0
    sosp = maschera_sospette(oss)
    fm = os.path.join(BASE, 'mappe.npz')
    M = dict(np.load(fm)) if os.path.exists(fm) else {}
    nuovi = 0
    for m in MODELLI:
        cart = os.path.join(BASE, 'prev', m)
        if not os.path.isdir(cart): continue
        for n in sorted(os.listdir(cart)):
            run = dt.datetime.strptime(n[:10], '%Y%m%d%H').replace(tzinfo=dt.timezone.utc)
            with np.load(os.path.join(cart, n)) as z: G = {k[1:]: decodifica(z[k]) for k in z.files}
            for g, f in G.items():
                if g not in oss or (g, m, n[:10]) in fatti: continue
                o = oss[g].copy(); o[sosp] = np.nan
                v = np.isfinite(o) & np.isfinite(f)
                if v.sum() < 200: continue
                lead = int(((giorno(g) - run).total_seconds() / 3600) // 24) + 1
                r = {'d': g, 'm': m, 'r': n[:10], 'g': lead, 'n': int(v.sum()),
                     'sf': round(float(f[v].sum()), 1), 'so': round(float(o[v].sum()), 1),
                     'mae': round(float(np.abs(f[v] - o[v]).mean()), 2)}
                for s in SOGLIE:
                    F, O = f[v] >= s, o[v] >= s
                    r[f's{s}'] = [int((F & O).sum()), int((F & ~O).sum()), int((~F & O).sum()), int((~F & ~O).sum())]
                r['fss1'] = fss(np.where(v, f, np.nan), np.where(v, o, np.nan), 1)
                r['fss10'] = fss(np.where(v, f, np.nan), np.where(v, o, np.nan), 10)
                P['righe'].append(r); fatti.add((g, m, n[:10])); nuovi += 1
                # somme cella per cella, per anticipo 1 e 3
                if lead in (1, 3):
                    k = f'{m}_{lead}'
                    for nome, x in (('n', v), ('f', np.where(v, f, 0)), ('o', np.where(v, o, 0)),
                                    ('a', v & (f >= 10) & (o >= 10)), ('b', v & (f >= 10) & (o < 10)), ('c', v & (f < 10) & (o >= 10))):
                        kk = f'{k}_{nome}'
                        M[kk] = M.get(kk, np.zeros((NY, NX), np.float32)) + x.astype(np.float32)
    giorni_tenuti = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=400)).strftime('%Y-%m-%d')
    P['righe'] = sorted([r for r in P['righe'] if r['d'] >= giorni_tenuti], key=lambda r: (r['d'], r['m'], r['r']))
    P.update({'aggiornato': dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%MZ'),
              'griglia': {'ris': RIS, 'nord': NORD, 'ovest': OVEST, 'nx': NX, 'ny': NY},
              'soglie': list(SOGLIE), 'celle_sospette': int(sosp.sum()),
              'nota': 'Pioggia in 24 ore (giorno UTC), griglia di 0,1°. Osservato: radar DPC (SRT1), celle coperte almeno 22 ore su 24. '
                      'Giorno 1 = prime 24 ore dopo la corsa. s1/s10/s30 = [colpiti, falsi allarmi, mancati, negativi corretti].'})
    json.dump(P, open(fo, 'w'), separators=(',', ':'))
    if M: np.savez_compressed(fm, **M)
    return nuovi

def pulisci():
    lim = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=TIENI)
    for radice, _, files in os.walk(BASE):
        for n in files:
            if not n.endswith('.npz') or n == 'mappe.npz': continue
            s = n[:-4].replace('-', '')
            try: t = dt.datetime.strptime(s[:8], '%Y%m%d').replace(tzinfo=dt.timezone.utc)
            except ValueError: continue
            if t < lim: os.remove(os.path.join(radice, n))

def main():
    os.makedirs(BASE, exist_ok=True)
    oggi = dt.datetime.now(dt.timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    log('Previsioni dei modelli')
    for m in MODELLI:
        try: previsto(m)
        except Exception as e: log('  ', m, 'errore:', e)
    log('Radar (pioggia osservata)')
    for k in range(1, GIORNI_RADAR + 1):
        try: osservato(oggi - dt.timedelta(days=k))
        except Exception as e: log('  radar errore:', e)
    log('Punteggi')
    log('  righe nuove:', punteggi())
    pulisci()

if __name__ == '__main__':
    main()
