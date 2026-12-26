"""Prova una tantum (2): velocità degli ensemble ECMWF dalle copie su AWS, Azure e Google
rispetto al server ECMWF, e percorso giusto di AIFS ENS. Non scrive nulla nel sito."""
import json, re, time, urllib.request, concurrent.futures as cf, datetime as dt

ECMWF = 'https://data.ecmwf.int/forecasts'
COPIE = {
    'AWS': 'https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com',
    'Azure': 'https://ai4edataeuwest.blob.core.windows.net/ecmwf',
    'Google': 'https://storage.googleapis.com/ecmwf-open-data',
    'ECMWF': ECMWF,
}
UA = {'User-Agent': 'meteoL-prova (github.com/giaguglielmo/meteoL)'}
CAMPI = {('2t', 'sfc', None), ('msl', 'sfc', None), ('10u', 'sfc', None), ('10v', 'sfc', None),
         ('tp', 'sfc', None), ('t', 'pl', '850')}
FILI = 16


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def prendi(url, rng=None, prove=3, timeout=90):
    h = dict(UA)
    if rng: h['Range'] = f'bytes={rng[0]}-{rng[1]}'
    for k in range(prove):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=timeout) as r:
                return r.read()
        except Exception:
            if k == prove - 1: raise
            time.sleep(2 * (k + 1))


def esiste(url):
    try:
        urllib.request.urlopen(urllib.request.Request(url, headers=UA, method='HEAD'), timeout=30); return True
    except Exception:
        return False


def token_azure():
    try:
        j = json.loads(prendi('https://planetarycomputer.microsoft.com/api/sas/v1/token/ai4edataeuwest/ecmwf'))
        return '?' + j['token']
    except Exception as e:
        log('  token Azure non ottenuto:', e); return ''


def elenco(url):
    """nomi nell'elenco HTML di una cartella del server ECMWF"""
    try:
        html = prendi(url).decode('utf-8', 'replace')
        return sorted(set(re.findall(r'href="[^"]*?/([^/"]+/?)"', html)))
    except Exception as e:
        return [f'errore {e}']


def scegli(indice):
    out = []
    for riga in indice.decode().splitlines():
        j = json.loads(riga)
        if (j.get('param'), j.get('levtype'), j.get('levelist')) in CAMPI:
            out.append(j)
    return out


def blocchi(sel):
    sel = sorted(sel, key=lambda j: j['_offset'])
    B = []
    for j in sel:
        a, b = j['_offset'], j['_offset'] + j['_length'] - 1
        if B and a <= B[-1][1] + 1: B[-1][1] = max(B[-1][1], b)
        else: B.append([a, b])
    return B


def misura(nome, url_file, pezzi, coda=''):
    t0 = time.time()
    try:
        with cf.ThreadPoolExecutor(FILI) as ex:
            n = sum(len(d) for d in ex.map(lambda p: prendi(url_file(p[0]) + coda, (p[1], p[2])), pezzi))
    except Exception as e:
        log(f'  {nome}: ERRORE {e!r}'); return None
    t = time.time() - t0
    log(f'  {nome}: {n / 1e6:.0f} MB in {t:.0f} s = {n / t / 1e6:.1f} MB/s')
    return n / t / 1e6


def prova_modello(nome, perc, P, data, hh, tok):
    rel = f'{data}/{hh}z/{perc}/{data}{hh}0000'
    # indici: prima dalla copia AWS (più veloce), se no da ECMWF
    t0 = time.time()
    for fonte in ('AWS', 'ECMWF'):
        try:
            with cf.ThreadPoolExecutor(FILI) as ex:
                idx = dict(zip(P, ex.map(lambda s: prendi(f'{COPIE[fonte]}/{rel}-{s}h-enfo-ef.index'), P)))
            break
        except Exception as e:
            log(f'  indici da {fonte} non riusciti: {e!r}')
    else:
        return
    sel = {s: scegli(idx[s]) for s in P}
    tot = sum(j['_length'] for v in sel.values() for j in v)
    ncampi = sum(len(v) for v in sel.values())
    tipi = sorted({j.get('type') for v in sel.values() for j in v})
    membri = {int(j.get('number', 0)) for v in sel.values() for j in v}
    log(f'{nome}: run {data} {hh}Z · {len(P)} passi ogni 6 h · indici da {fonte} in {time.time() - t0:.0f} s · '
        f'{ncampi} campi ({len(membri)} membri, tipi {tipi}) · {tot / 1e9:.2f} GB per run')
    campione = [P[len(P) // 4], P[3 * len(P) // 4]]
    pezzi = [(s, a, b) for s in campione for a, b in blocchi(sel[s])]
    MBc = sum(b - a + 1 for _, a, b in pezzi) / 1e6
    log(f'  campione: 2 passi, {len(pezzi)} richieste, {MBc:.0f} MB')
    for c, base in COPIE.items():
        v = misura(c, lambda s: f'{base}/{rel}-{s}h-enfo-ef.grib2', pezzi, tok if c == 'Azure' else '')
        if v: log(f'    → run completo da {c}: circa {tot / 1e6 / v / 60:.1f} min')


if __name__ == '__main__':
    oggi = dt.datetime.utcnow().date()
    data, hh = None, None
    for d in range(3):
        s = (oggi - dt.timedelta(days=d)).strftime('%Y%m%d')
        if esiste(f'{ECMWF}/{s}/00z/ifs/0p25/enfo/{s}000000-360h-enfo-ef.index'):
            data, hh = s, '00'; break
    log('run trovato:', data, hh)
    log('cartella 00z:', elenco(f'{ECMWF}/{data}/00z/'))
    tok = token_azure()
    P6 = list(range(0, 361, 6))
    prova_modello('IFS ENS', 'ifs/0p25/enfo', P6, data, hh, tok)
    # AIFS ENS: cerca la cartella e il nome dei file
    for d in elenco(f'{ECMWF}/{data}/00z/'):
        if 'aifs' in d:
            sub = f'{ECMWF}/{data}/00z/{d}'
            log(f'cartella {d}:', elenco(sub))
            for d2 in elenco(sub):
                if d2.endswith('/'):
                    for d3 in elenco(sub + d2):
                        nomi = elenco(sub + d2 + d3) if d3.endswith('/') else [d3]
                        log(f'  {d}{d2}{d3}: {len(nomi)} file, es. {nomi[:3]} … {nomi[-2:]}')
    for perc in ('aifs-ens/0p25/enfo', 'aifs-ens/0p25/pf'):
        ok = esiste(f'{ECMWF}/{data}/00z/{perc}/{data}000000-360h-enfo-ef.index')
        log(f'prova {perc}: {"presente" if ok else "no"}')
        if ok:
            prova_modello('AIFS ENS', perc, P6, data, hh, tok)
