"""Clima della temperatura a 850 hPa sull'Italia, 1991-2020, per ogni giorno dell'anno.

Fonte: rianalisi NCEP/NCAR R1 della NOAA PSL, medie giornaliere a 2,5° (pubblico dominio;
si chiede di citare NOAA PSL). Si calcola una volta sola e si salva in pipeline/clima_t850.json:
per ogni punto di griglia e giorno dell'anno la media e i percentili 10 e 90, su una finestra
di ±7 giorni attorno a quel giorno.

Uso: python pipeline/clima_t850.py [--cartella DIR] [--prova DIR_CON_FILE_air.YYYY.nc]
"""
import argparse, json, os, time, urllib.request
import numpy as np

URL = 'https://downloads.psl.noaa.gov/Datasets/ncep.reanalysis.dailyavgs/pressure/air.{y}.nc'
ANNI = range(1991, 2021)
LAT = (35.0, 47.5)
LON = (5.0, 20.0)
FINESTRA = 7


def scarica(url, dest, tentativi=4):
    for k in range(tentativi):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'MeteoL/1.0 (clima T850)'})
            with urllib.request.urlopen(req, timeout=300) as r, open(dest + '.tmp', 'wb') as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
            os.replace(dest + '.tmp', dest)
            return dest
        except Exception as e:
            if k == tentativi - 1:
                raise
            print('  riprovo', url, e, flush=True)
            time.sleep(10 * (k + 1))


def leggi_anno(path):
    import netCDF4
    with netCDF4.Dataset(path) as nc:
        lev = np.array(nc.variables['level'][:])
        lat = np.array(nc.variables['lat'][:])
        lon = np.array(nc.variables['lon'][:])
        il = int(np.argmin(np.abs(lev - 850)))
        ia = np.where((lat >= LAT[0]) & (lat <= LAT[1]))[0]
        io = np.where((lon >= LON[0]) & (lon <= LON[1]))[0]
        t = nc.variables['time']
        date = netCDF4.num2date(t[:], t.units, only_use_cftime_datetimes=False, only_use_python_datetimes=True)
        air = np.array(nc.variables['air'][:, il, ia.min():ia.max() + 1, io.min():io.max() + 1], dtype=np.float32)
        return date, lat[ia.min():ia.max() + 1], lon[io.min():io.max() + 1], air - 273.15


def giorno_365(d):
    """Giorno dell'anno su calendario di 365 giorni: il 29 febbraio va con il 28."""
    gg = d.timetuple().tm_yday - 1
    bis = d.year % 4 == 0 and (d.year % 100 != 0 or d.year % 400 == 0)
    if bis and gg >= 59:
        gg -= 1
    return gg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cartella', default='cache/clima')
    ap.add_argument('--prova', default=None)
    ap.add_argument('--uscita', default='pipeline/clima_t850.json')
    a = ap.parse_args()
    os.makedirs(a.cartella, exist_ok=True)
    per_giorno = [[] for _ in range(365)]
    lat = lon = None
    anni = sorted(int(f[4:8]) for f in os.listdir(a.prova) if f.startswith('air.')) if a.prova else list(ANNI)
    for y in anni:
        p = os.path.join(a.prova, f'air.{y}.nc') if a.prova else os.path.join(a.cartella, f'air.{y}.nc')
        if not a.prova and not os.path.exists(p):
            t0 = time.time()
            scarica(URL.format(y=y), p)
            print(f'{y}: scaricato in {time.time() - t0:.0f} s', flush=True)
        date, lat, lon, air = leggi_anno(p)
        for d, campo in zip(date, air):
            per_giorno[giorno_365(d)].append(campo)
        if not a.prova:
            os.remove(p)        # ogni anno pesa decine di MB: si tiene solo ciò che serve
    media, p10, p90 = [], [], []
    for g in range(365):
        X = np.stack([c for k in range(-FINESTRA, FINESTRA + 1) for c in per_giorno[(g + k) % 365]])
        X = X.astype(np.float64)
        media.append(np.rint(X.mean(0) * 10).astype(int))
        p10.append(np.rint(np.percentile(X, 10, axis=0) * 10).astype(int))
        p90.append(np.rint(np.percentile(X, 90, axis=0) * 10).astype(int))
    out = {'fonte': 'NCEP/NCAR Reanalysis 1, NOAA PSL (pubblico dominio)', 'periodo': f'{anni[0]}-{anni[-1]}',
           'variabile': 'temperatura a 850 hPa, media giornaliera', 'unita': 'decimi di °C', 'indici': '[giorno 0-364][lat][lon]', 'finestra_giorni': FINESTRA,
           'lat': [float(x) for x in lat], 'lon': [float(x) for x in lon],
           'media': np.array(media).tolist(), 'p10': np.array(p10).tolist(), 'p90': np.array(p90).tolist()}
    os.makedirs(os.path.dirname(a.uscita) or '.', exist_ok=True)
    with open(a.uscita, 'w') as f:
        json.dump(out, f, separators=(',', ':'))
    print('scritto', a.uscita, os.path.getsize(a.uscita), 'byte;', len(lat), '×', len(lon), 'punti')


if __name__ == '__main__':
    main()
