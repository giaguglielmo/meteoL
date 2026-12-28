"""MeteoL – campi dei modelli su tutta Italia, per la sezione "Modelli" del sito.

Per ogni modello e ogni passo di 3 ore si scrive un'immagine PNG per grandezza, con i valori
codificati in 0…254 (255 = nessun dato) su una griglia regolare in latitudine e longitudine.
Il sito legge i pixel, li colora e li disegna sulla mappa: così si può toccare un punto e leggere il valore.

  t  temperatura a 2 m (°C)         codice = (t + 40) × 3
  p  precipitazione nelle 3 ore (mm) codice = √p × 18
  n  neve nelle 3 ore (cm)           codice = √n × 18
  c  nuvolosità totale (%)           codice = c × 2,5
  w  vento a 10 m (km/h), RGB        rosso = u + 127, verde = v + 127
  m  pressione al livello del mare   codice = (hPa − 950) × 2
  g  raffica più forte nelle 3 ore    codice = km/h
  t8 temperatura a 850 hPa (°C)      codice = (t + 45) × 3
  t5 temperatura a 500 hPa (°C)      codice = (t + 60) × 4
  z5 geopotenziale a 500 hPa (dam)   codice = (dam − 470) × 2
"""
import datetime as dt, json, os, shutil
import numpy as np

PASSO = 3

def codifica(nome, X):
    with np.errstate(invalid='ignore'):
        if nome == 't': c = (X + 40) * 3
        elif nome in ('p', 'n'): c = np.sqrt(np.clip(X, 0, None)) * 18
        elif nome == 'c': c = np.clip(X, 0, 100) * 2.5
        elif nome == 'm': c = (X - 950) * 2
        elif nome == 'g': c = X
        elif nome == 't8': c = (X + 45) * 3
        elif nome == 't5': c = (X + 60) * 4
        elif nome == 'z5': c = (X - 470) * 2
        else: c = X + 127
        out = np.clip(np.rint(c), 0, 254)
    out[~np.isfinite(X)] = 255
    return out.astype(np.uint8)

class Griglia:
    """Porta i punti del modello (regolari o no) su una griglia regolare, nord in alto."""
    def __init__(self, lat, lon, ris):
        self.ris = ris
        self.n, self.o = float(np.max(lat)), float(np.min(lon))
        self.ny = int(round((self.n - float(np.min(lat))) / ris)) + 1
        self.nx = int(round((float(np.max(lon)) - self.o) / ris)) + 1
        r = np.clip(np.rint((self.n - lat) / ris).astype(int), 0, self.ny - 1)
        c = np.clip(np.rint((lon - self.o) / ris).astype(int), 0, self.nx - 1)
        self.k = r * self.nx + c
        self.N = self.ny * self.nx

    def porta(self, x):
        ok = np.isfinite(x)
        s = np.bincount(self.k[ok], x[ok], self.N); n = np.bincount(self.k[ok], minlength=self.N)
        with np.errstate(invalid='ignore', divide='ignore'): g = (s / n).reshape(self.ny, self.nx)
        # buchi (griglie non regolari): media dei vicini, due giri
        for _ in range(2):
            b = ~np.isfinite(g)
            if not b.any(): break
            P = np.pad(g, 1, constant_values=np.nan)
            V = np.stack([P[1 + dy:1 + dy + self.ny, 1 + dx:1 + dx + self.nx] for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx])
            C = np.isfinite(V).sum(0)
            with np.errstate(invalid='ignore', divide='ignore'): m = np.nansum(V, 0) / C
            g = np.where(b & (C > 0), m, g)
        return g

def risoluzione(lat, lon, ris=None):
    if ris: return ris
    u = np.unique(np.round(lat, 4)); d = np.diff(u)
    return round(float(np.median(d[d > 1e-4])), 4) if len(d) else 0.25

def scrivi(dest, M, strati, ris=None, log=print):
    """strati: nome → (serie oraria T×punti, 'somma', 'massimo' o 'istante'); 'w' vuole una coppia (u, v) in km/h."""
    m, run, ore = M['modello'], M['run'], list(M['ore'])
    base = os.path.join(dest, m, 'campi')
    fi = os.path.join(base, 'indice.json')
    rs = run.strftime('%Y-%m-%dT%H:%MZ')
    try:
        V = json.load(open(fi))
        if V.get('run') == rs and V.get('chiesti') == sorted(strati): return False       # già scritti per questo run
    except Exception: pass
    import imagecodecs
    G = Griglia(M['lat'], M['lon'], risoluzione(M['lat'], M['lon'], ris))
    pos = {h: i for i, h in enumerate(ore)}
    passi = [h for h in range(PASSO, ore[-1] + 1, PASSO) if h in pos]
    nuovo = base + '.nuovo'; shutil.rmtree(nuovo, ignore_errors=True)
    presenti = set(); byte = 0; ps = {}
    for h in passi:
        i = pos[h]; d = os.path.join(nuovo, f'{h:03d}'); os.makedirs(d, exist_ok=True)
        for nome, (X, modo) in strati.items():
            if nome == 'w':
                U, V = X
                g = np.stack([codifica('w', G.porta(U[i])), codifica('w', G.porta(V[i])), np.zeros((G.ny, G.nx), np.uint8)], -1)
                g[..., 2] = np.where(g[..., 0] == 255, 255, 0)
                if (g[..., 0] == 255).all(): continue
            else:
                if modo in ('somma', 'massimo'):
                    j = [pos[k] for k in range(h - PASSO + 1, h + 1) if k in pos]
                    with np.errstate(invalid='ignore'): x = np.sum(X[j], axis=0) if modo == 'somma' else np.fmax.reduce(X[j], axis=0)
                else: x = X[i]
                if not np.isfinite(x).any(): continue
                g = codifica(nome, G.porta(x))
            b = imagecodecs.png_encode(g, level=9)
            open(os.path.join(d, nome + '.png'), 'wb').write(b); byte += len(b)
            presenti.add(nome); ps.setdefault(nome, []).append(h)
    tempi = [(run + dt.timedelta(hours=h)).strftime('%Y-%m-%dT%H:%MZ') for h in passi]
    json.dump({'run': rs, 'modello': m, 'ris': G.ris, 'nord': round(G.n, 4), 'ovest': round(G.o, 4), 'nx': G.nx, 'ny': G.ny,
               'passi': passi, 'tempi': tempi, 'strati': sorted(presenti), 'chiesti': sorted(strati),
               'ps': {k: v for k, v in ps.items() if len(v) < len(passi)}},     # strati che non ci sono a ogni passo
              open(os.path.join(nuovo, 'indice.json'), 'w'), separators=(',', ':'))
    shutil.rmtree(base, ignore_errors=True); os.rename(nuovo, base)
    log(f'  campi {m}: {len(passi)} passi, {sorted(presenti)}, griglia {G.nx}×{G.ny} a {G.ris}°, {byte / 1e6:.1f} MB')
    return True
