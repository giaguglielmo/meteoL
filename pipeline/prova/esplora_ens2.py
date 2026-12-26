"""Prova una tantum: GEFS (NOAA) e ICON-EPS (DWD) per gli spaghi. Stampa solo misure nel log."""
import re, time, json, tempfile, os, urllib.request, concurrent.futures as cf, datetime as dt
import eccodes as ec

UA = {'User-Agent': 'MeteoL-prova (github.com/giaguglielmo/meteoL)'}
GEFS = 'https://noaa-gefs-pds.s3.amazonaws.com'
NOMADS = 'https://nomads.ncep.noaa.gov/pub/data/nccf/com/gens/prod'
DWD = 'https://opendata.dwd.de/weather/nwp/v1/m'
VOGLIO = ['TMP:2 m above ground', 'UGRD:10 m above ground', 'VGRD:10 m above ground', 'APCP:surface', 'PRMSL:mean sea level', 'TMP:850 mb']


def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)


def prendi(url, rng=None, prove=3):
    h = dict(UA)
    if rng: h['Range'] = f'bytes={rng[0]}-{rng[1]}'
    for k in range(prove):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=90) as r: return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404 or k == prove - 1: raise
        except Exception:
            if k == prove - 1: raise
        time.sleep(2 * (k + 1))


def esiste(u):
    try: urllib.request.urlopen(urllib.request.Request(u, headers=UA, method='HEAD'), timeout=30); return True
    except Exception: return False


def elenco(u):
    try: return sorted(set(re.findall(r'href="([^"?/][^"]*)"', prendi(u).decode('utf-8', 'replace'))))
    except Exception as e: return [f'errore {e}']


def gefs():
    ora = dt.datetime.now(dt.timezone.utc).replace(minute=0, second=0, microsecond=0)
    run = None
    for k in range(8):
        r = (ora - dt.timedelta(hours=6 * k)); r = r.replace(hour=r.hour // 6 * 6)
        if esiste(f'{GEFS}/gefs.{r:%Y%m%d}/{r:%H}/atmos/pgrb2ap5/gep30.t{r:%H}z.pgrb2a.0p50.f384.idx'): run = r; break
    log('GEFS run completo:', run)
    if not run: return
    base = f'{GEFS}/gefs.{run:%Y%m%d}/{run:%H}/atmos/pgrb2ap5'
    idx = prendi(f'{base}/gep01.t{run:%H}z.pgrb2a.0p50.f006.idx').decode().splitlines()
    log('  righe indice f006:', len(idx))
    for r in idx:
        p = r.split(':')
        if f'{p[3]}:{p[4]}' in VOGLIO: log('   ', r)
    for f in ('f003', 'f012', 'f246', 'f384'):
        try:
            L = prendi(f'{base}/gep01.t{run:%H}z.pgrb2a.0p50.{f}.idx').decode().splitlines()
            log(f'  {f}:', [r for r in L if 'APCP' in r or 'PRMSL' in r])
        except Exception as e: log(f'  {f}: {e}')
    # campione: 31 simulazioni × 2 passi × 6 campi
    passi = [60, 240]
    def lavori(m, s):
        u = f'{base}/{m}.t{run:%H}z.pgrb2a.0p50.f{s:03d}'
        L = prendi(u + '.idx').decode().splitlines(); out = []
        for k, r in enumerate(L):
            p = r.split(':')
            if f'{p[3]}:{p[4]}' in VOGLIO:
                a = int(p[1]); b = int(L[k + 1].split(':')[1]) - 1 if k + 1 < len(L) else None
                out.append((u, a, b))
        return out
    membri = ['gec00'] + [f'gep{n:02d}' for n in range(1, 31)]
    t0 = time.time()
    with cf.ThreadPoolExecutor(16) as ex:
        J = [x for L in ex.map(lambda ms: lavori(*ms), [(m, s) for m in membri for s in passi]) for x in L]
    log(f'  indici campione in {time.time() - t0:.0f} s, {len(J)} pezzi')
    t0 = time.time()
    with cf.ThreadPoolExecutor(16) as ex:
        dati = list(ex.map(lambda x: prendi(x[0], (x[1], x[2])), J))
    n = sum(len(d) for d in dati); t = time.time() - t0
    log(f'  AWS: {n / 1e6:.0f} MB in {t:.0f} s = {n / t / 1e6:.1f} MB/s · per run (64 passi): circa {n / 2 * 64 / 1e9:.2f} GB, {n / 2 * 64 / (n / t) / 60:.1f} min')
    h = ec.codes_new_from_message(dati[0]); log('  griglia', ec.codes_get(h, 'Ni'), ec.codes_get(h, 'Nj'), ec.codes_get(h, 'latitudeOfFirstGridPointInDegrees'), ec.codes_get(h, 'longitudeOfFirstGridPointInDegrees')); ec.codes_release(h)
    # GFS ufficiale 0,25°
    gfs = f'https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{run:%Y%m%d}/{run:%H}/atmos/gfs.t{run:%H}z.pgrb2.0p25.f384.idx'
    log('  GFS ufficiale stesso run fino a 384 h:', esiste(gfs))


def dwd():
    log('DWD v1 modelli:', elenco(f'{DWD}/'))
    for mod in ('icon-eps', 'icon-eu-eps'):
        u = f'{DWD}/{mod}/p/'
        V = elenco(u); log(f'{mod} variabili ({len(V)}):', V[:60])
        if not V or V[0].startswith('errore'): continue
        T = next((v for v in V if v.rstrip('/') in ('T_2M',)), None)
        if not T: continue
        runs = [r for r in elenco(u + T + 'r/') if r[:2] == '20']; log('  run T_2M:', runs[-4:])
        if not runs: continue
        S = []
        for r in reversed(runs):
            S = [x for x in elenco(u + T + 'r/' + r + 's/') if x.startswith('PT')]
            if S: break
        log(f'  run {r}, passi ({len(S)}):', S[:3], '…', S[-3:])
        if not S: continue
        f = next((s for s in S if 'PT024H' in s), S[0])
        t0 = time.time(); d = prendi(u + T + 'r/' + r + 's/' + f); log(f'  file {f}: {len(d) / 1e6:.1f} MB in {time.time() - t0:.1f} s')
        with tempfile.NamedTemporaryFile(delete=False) as fh: fh.write(d); nome = fh.name
        n = 0; info = None
        with open(nome, 'rb') as fh:
            while True:
                h = ec.codes_grib_new_from_file(fh)
                if h is None: break
                if info is None:
                    info = {k: ec.codes_get(h, k) for k in ('gridType', 'numberOfDataPoints', 'shortName', 'stepRange')}
                    try: info['numero'] = ec.codes_get(h, 'perturbationNumber')
                    except Exception: pass
                n += 1; ec.codes_release(h)
        os.unlink(nome); log(f'  messaggi nel file: {n}, primo: {info}')
        cl = [x for x in elenco(u + 'CLAT/r/' + r + 's/') if x.startswith('PT')] if any(x.rstrip('/') == 'CLAT' for x in V) else []
        log('  CLAT:', cl[:2])
        for v in ('TOT_PREC', 'U_10M', 'V_10M', 'PMSL', 'T', 'CLAT', 'CLON'):
            log(f'  {v}:', any(x.rstrip('/') == v for x in V))


if __name__ == '__main__':
    for f in (dwd,):
        try: f()
        except Exception as e: log(f.__name__, 'ERRORE', repr(e))
