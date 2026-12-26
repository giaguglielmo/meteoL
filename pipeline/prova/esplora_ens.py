"""Prova una tantum: quanto pesa scaricare gli ensemble ECMWF (IFS ENS e AIFS ENS) dai dati aperti
e ricavarne le serie per punto. Non scrive nulla nel sito: stampa solo misure nel log."""
import json, time, urllib.request, concurrent.futures as cf, datetime as dt, os, tempfile
import numpy as np
import eccodes as ec

BASE = 'https://data.ecmwf.int/forecasts'
UA = {'User-Agent': 'meteoL-prova (github.com/giaguglielmo/meteoL)'}
CAMPI = {('2t', 'sfc', None), ('msl', 'sfc', None), ('10u', 'sfc', None), ('10v', 'sfc', None),
         ('tp', 'sfc', None), ('t', 'pl', '850')}
MODELLI = {'IFS ENS': 'ifs/0p25/enfo', 'AIFS ENS': 'aifs-ens/0p25/enfo'}


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def prendi(url, rng=None, prove=4):
    h = dict(UA)
    if rng: h['Range'] = f'bytes={rng[0]}-{rng[1]}'
    for k in range(prove):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=90) as r:
                return r.read()
        except Exception as e:
            if k == prove - 1: raise
            time.sleep(3 * (k + 1))


def esiste(url):
    try:
        urllib.request.urlopen(urllib.request.Request(url, headers=UA, method='HEAD'), timeout=30); return True
    except Exception:
        return False


def ultimo_run(perc):
    oggi = dt.datetime.utcnow().date()
    for d in range(4):
        g = oggi - dt.timedelta(days=d)
        for hh in ('12', '00'):
            s = g.strftime('%Y%m%d')
            u = f'{BASE}/{s}/{hh}z/{perc}/{s}{hh}0000-360h-enfo-ef.index'
            if esiste(u): return s, hh
    return None, None


def passi(perc):
    if perc.startswith('aifs'): return list(range(0, 361, 6))
    return list(range(0, 145, 3)) + list(range(150, 361, 6))


def scegli(indice):
    out = []
    for riga in indice.decode().splitlines():
        j = json.loads(riga)
        if (j.get('param'), j.get('levtype'), j.get('levelist')) in CAMPI:
            out.append(j)
    return out


def blocchi(sel):
    """unisce gli intervalli di byte contigui per fare meno richieste"""
    sel = sorted(sel, key=lambda j: j['_offset'])
    B = []
    for j in sel:
        a, b = j['_offset'], j['_offset'] + j['_length'] - 1
        if B and a <= B[-1][1] + 1: B[-1][1] = max(B[-1][1], b)
        else: B.append([a, b])
    return B


def prova(nome, perc):
    data, hh = ultimo_run(perc)
    if not data:
        log(nome, ': nessun run trovato'); return
    P = passi(perc)
    base = f'{BASE}/{data}/{hh}z/{perc}/{data}{hh}0000'
    log(f'{nome}: run {data} {hh}Z, {len(P)} passi')
    t0 = time.time()
    with cf.ThreadPoolExecutor(8) as ex:
        idx = dict(zip(P, ex.map(lambda s: prendi(f'{base}-{s}h-enfo-ef.index'), P)))
    sel = {s: scegli(idx[s]) for s in P}
    ncampi = sum(len(v) for v in sel.values())
    tot = sum(j['_length'] for v in sel.values() for j in v)
    nblocchi = sum(len(blocchi(v)) for v in sel.values())
    membri = sorted({int(j.get('number', 0)) for v in sel.values() for j in v})
    log(f'  indici in {time.time() - t0:.0f} s · {ncampi} campi · {tot / 1e9:.2f} GB da scaricare · '
        f'{nblocchi} richieste · membri {membri[0]}..{membri[-1]} ({len(membri)})')
    # misura reale su 4 passi: velocità di scaricamento e di lettura
    campione = [P[1], P[len(P) // 3], P[2 * len(P) // 3], P[-1]]
    t0 = time.time(); scaricati = 0; tlettura = 0; pezzi = []
    for s in campione:
        for a, b in blocchi(sel[s]):
            pezzi.append((s, a, b))
    def giu(p):
        s, a, b = p
        return s, prendi(f'{base}-{s}h-enfo-ef.grib2', (a, b))
    with cf.ThreadPoolExecutor(8) as ex:
        dati = list(ex.map(giu, pezzi))
    tdown = time.time() - t0
    scaricati = sum(len(d) for _, d in dati)
    # lettura: estrae i punti della griglia 0,25° sull'Italia
    t1 = time.time(); nmsg = 0; npunti = None
    with tempfile.NamedTemporaryFile(delete=False) as f:
        for _, d in dati: f.write(d)
        nome_f = f.name
    with open(nome_f, 'rb') as f:
        while True:
            h = ec.codes_grib_new_from_file(f)
            if h is None: break
            v = ec.codes_get_values(h)
            if npunti is None:
                ni, nj = ec.codes_get(h, 'Ni'), ec.codes_get(h, 'Nj')
                la0, lo0 = ec.codes_get(h, 'latitudeOfFirstGridPointInDegrees'), ec.codes_get(h, 'longitudeOfFirstGridPointInDegrees')
                lat = la0 - 0.25 * np.arange(nj); lon = (lo0 + 0.25 * np.arange(ni) + 180) % 360 - 180
                mi = (lat >= 36) & (lat <= 47.5); mo = (lon >= 6) & (lon <= 19)
                I = np.ix_(np.where(mi)[0], np.where(mo)[0]); npunti = int(mi.sum() * mo.sum())
                log(f'  griglia {ni}x{nj}, riquadro Italia {npunti} punti')
            _ = v.reshape(nj, ni)[I]
            ec.codes_release(h); nmsg += 1
    os.unlink(nome_f)
    tlettura = time.time() - t1
    vel = scaricati / tdown / 1e6
    frac = scaricati / sum(j['_length'] for s in campione for j in sel[s])
    log(f'  campione: {scaricati / 1e6:.0f} MB in {tdown:.0f} s ({vel:.1f} MB/s) · {nmsg} campi letti in {tlettura:.1f} s')
    stima = tot / 1e6 / vel
    stima_l = tlettura / max(nmsg, 1) * ncampi
    log(f'  STIMA run completo: scaricamento {stima / 60:.1f} min + lettura {stima_l / 60:.1f} min (con 8 connessioni)')
    # peso del file per un punto: membri × passi × 5 variabili, 1 decimale
    n = len(membri) * len(P) * 5
    log(f'  file per punto: circa {n * 5 / 1e3:.0f} kB in JSON ({n} numeri), ~{n * 5 / 1e3 / 4:.0f} kB compresso')


if __name__ == '__main__':
    for nome, perc in MODELLI.items():
        try:
            prova(nome, perc)
        except Exception as e:
            log(nome, 'ERRORE', repr(e))
