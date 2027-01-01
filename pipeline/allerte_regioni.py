#!/usr/bin/env python3
"""Allerte regionali (vento, neve e simili): quelle che il bollettino nazionale della Protezione Civile non riporta.
Legge le fonti ufficiali delle Regioni e scrive regioni.json, che MeteoL e MeteoRoma leggono dal ramo "allerte-dati".

Livelli: 0 verde, 1 gialla, 2 arancione, 3 rossa. Se un dato manca non si scrive, non si inventa un verde:
  - null        non ancora emesso (per domani, prima delle 16)
  - "verifica"  avviso presente ma non letto con certezza: il sito rimanda al documento ufficiale
Le zone hanno gli stessi nomi del bollettino nazionale.
"""
import argparse, datetime as dt, html, io, json, re, ssl, sys, time, unicodedata, urllib.parse, urllib.request
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo

ROMA = ZoneInfo('Europe/Rome')
UA = {'User-Agent': 'MeteoL/1.0 (+https://giaguglielmo.github.io/meteoL/)'}
COL = {'green': 0, 'yellow': 1, 'orange': 2, 'red': 3}
LIV = {'GIALLA': 1, 'ARANCIONE': 2, 'ROSSA': 3}


CONTESTI = {}


def catena(host):
    """alcuni server (Marche) non mandano il certificato intermedio: lo si scarica dall'indirizzo scritto nel loro certificato,
    come fanno i browser. La verifica resta completa, fino a un'autorità riconosciuta."""
    from cryptography import x509
    from cryptography.x509.oid import AuthorityInformationAccessOID
    from cryptography.hazmat.primitives.serialization import Encoding, pkcs7
    ctx, c = ssl.create_default_context(), x509.load_pem_x509_certificate(ssl.get_server_certificate((host, 443), timeout=30).encode())
    ctx.verify_flags &= ~ssl.VERIFY_X509_PARTIAL_CHAIN
    for _ in range(3):
        try:
            A = c.extensions.get_extension_for_class(x509.AuthorityInformationAccess).value
        except x509.ExtensionNotFound:
            break
        u = next((a.access_location.value for a in A if a.access_method == AuthorityInformationAccessOID.CA_ISSUERS), None)
        if not u:
            break
        with urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=30) as r:
            b = r.read()
        try:
            c = x509.load_der_x509_certificate(b)
        except ValueError:
            c = x509.load_pem_x509_certificate(b) if b'BEGIN CERT' in b else pkcs7.load_der_pkcs7_certificates(b)[0]
        if c.issuer == c.subject:
            break
        ctx.load_verify_locations(cadata=c.public_bytes(Encoding.PEM).decode())
    return ctx


def leggi(url, prove=3):
    host = urllib.parse.urlsplit(url).hostname
    for k in range(prove):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40, context=CONTESTI.get(host)) as r:
                return r.read()
        except Exception as e:
            if 'unable to get local issuer' in str(e) and host not in CONTESTI:
                CONTESTI[host] = catena(host)
                continue
            if k == prove - 1:
                raise
            time.sleep(4 * (k + 1))


# ---------------------------------------------------------------- Lazio: avvisi in PDF
LAZIO = 'https://www.regione.lazio.it/protezione-civile/centro-funzionale-regionale/bollettini-allertamenti'
ZONE_LAZIO = {'A': 'Bacini Costieri Nord', 'B': 'Bacino Medio Tevere', 'C': 'Appennino di Rieti', 'D': 'Bacini di Roma',
              'E': 'Aniene', 'F': 'Bacini Costieri Sud', 'G': 'Bacino del Liri'}
MESI = 'GENNAIO FEBBRAIO MARZO APRILE MAGGIO GIUGNO LUGLIO AGOSTO SETTEMBRE OTTOBRE NOVEMBRE DICEMBRE'.split()
# dalla più specifica alla più generica
INIZIO = [('PRIMEORE', 0), ('TARDAMATTIN', 11), ('PRIMOMATTIN', 6), ('MATTIN', 6), ('PRIMOPOMERIGGIO', 13), ('TARDOPOMERIGGIO', 17),
          ('POMERIGGIO', 14), ('TARDASERA', 21), ('SERA', 18), ('NOTTE', 0)]
TIPI_LAZIO = {'vento': ('VENTO', r'VENT[IO]|BURRASCA|TEMPESTA|RAFFICHE'), 'neve': ('NEVE', r'NEV')}


def compatta(t):
    """maiuscolo, senza accenti né spazi: i PDF spezzano le parole in punti diversi"""
    t = unicodedata.normalize('NFKD', unicodedata.normalize('NFKC', t))
    t = ''.join(c for c in t if not unicodedata.combining(c)).upper()
    return re.sub(r'\s+', '', t.replace('\u2013', '-').replace('\u2014', '-'))


def periodi(c):
    """[(inizio, fine, testo che segue)] dei periodi di validità"""
    out = []
    rx = re.compile(r'DAL(?:LE|LA|L)?([A-Z-]{3,40}?)DI(?:OGGI|DOMANI|DOPODOMANI),?[A-Z]*?(\d{1,2})[./-]?(\d{2}|' + '|'.join(MESI)
                    + r')[./-]?(\d{4}),?EPERLESUCCESSIVE(\d{1,2})(?:-(\d{1,2}))?ORE')
    M = list(rx.finditer(c))
    for i, m in enumerate(M):
        ora = next((h for k, h in INIZIO if k in m[1]), None)
        if ora is None:
            continue
        mese = int(m[3]) if m[3].isdigit() else MESI.index(m[3]) + 1
        da = dt.datetime(int(m[4]), mese, int(m[2]), ora)
        fine = M[i + 1].start() if i + 1 < len(M) else len(c)
        out.append((da, da + dt.timedelta(hours=int(m[6] or m[5])), re.split(r'TENUTOCONTO|SIINVITANO', c[m.end():fine])[0]))
    return out


def giorni_di(da, a):
    """giorni toccati per almeno 3 ore"""
    G, g = [], da.date()
    while dt.datetime.combine(g, dt.time()) < a:
        i = dt.datetime.combine(g, dt.time())
        if (min(a, i + dt.timedelta(days=1)) - max(da, i)).total_seconds() >= 3 * 3600:
            G.append(g.isoformat())
        g += dt.timedelta(days=1)
    return G


def leggi_avviso(testo):
    """{tipo: {'giorni': [...], 'zone': {nome: livello}}} oppure {tipo: {'verifica': motivo}}"""
    c, R = compatta(testo), {}
    m = re.search(r'PERISEGUENTIRISCHI:(.*?)SICOMUNICA', c)
    rischi = m[1] if m else c[:1500]
    P = periodi(c)
    for tipo, (nome, rx) in TIPI_LAZIO.items():
        blocco = re.search('ALLERTAPER' + nome + r'(?=ALLERTA)(.*?)(?=ALLERTAPER(?!OGNI)|PAG\.\d|PEROGNIEMERGENZA|VALUTAZIONIPER|$)', c)
        if not blocco:
            if nome in rischi:
                R[tipo] = {'verifica': 'livello non trovato nel testo'}
            continue
        Z, resto = {}, blocco[1]
        for liv, tutte, el in re.findall(r'ALLERTA(GIALLA|ARANCIONE|ROSSA)(?:(SUTUTTELEZONEDIALLERTA)|SULL[AE]SEGUENT[IE]ZON[AE]DIALLERTA:?(.*?)(?=ALLERTA(?:GIALLA|ARANCIONE|ROSSA)|$))', resto):
            lettere = ZONE_LAZIO if tutte else re.findall(r'(?:^|,|;|(?<=[A-Z])E)([A-G])-(?=BACIN|APPENN|ANIENE)', el)
            for z in lettere:
                Z[ZONE_LAZIO[z]] = max(Z.get(ZONE_LAZIO[z], 0), LIV[liv])
        # ogni colore nominato deve essere stato capito, altrimenti si rimanda al documento
        if not Z or len(re.findall(r'ALLERTA(?:GIALLA|ARANCIONE|ROSSA)', resto)) != len(re.findall(r'ALLERTA(?:GIALLA|ARANCIONE|ROSSA)S', resto)):
            R[tipo] = {'verifica': 'zone o livello non riconosciuti'}
            continue
        mie = [p for p in P if re.search(rx, p[2])] or P
        if not mie:
            R[tipo] = {'verifica': 'periodo di validità non riconosciuto'}
            continue
        R[tipo] = {'giorni': sorted({g for p in mie for g in giorni_di(p[0], p[1])}), 'zone': Z}
    if re.search(r'REVOCA|ANNULLA(?!T)|RETTIFICA', c[:4000]):
        for t in TIPI_LAZIO:
            R[t] = {'verifica': 'revoca o rettifica'}
    return R


def testo_pdf(b):
    from pypdf import PdfReader
    return ' '.join((p.extract_text() or '') for p in PdfReader(io.BytesIO(b)).pages)


def elenco_lazio(pagina=1):
    h = leggi(LAZIO + (f'?pagina={pagina}' if pagina > 1 else '')).decode('utf-8', 'replace')
    A = []
    for u, t in re.findall(r'<a\b[^>]*href="([^"]+?\.pdf)"[^>]*>(.*?)</a>', h, re.S | re.I):
        t = re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', ' ', t))).strip()
        m = re.match(r'Allertamento\b.*?(\d{1,2})/(\d{1,2})/(\d{4})', t, re.I)
        if m:
            A.append((dt.date(int(m[3]), int(m[2]), int(m[1])), t, urllib.parse.urljoin(LAZIO, urllib.parse.quote(html.unescape(u), safe='/:%?=&()'))))
    if not A:
        raise RuntimeError('elenco degli avvisi vuoto: la pagina è cambiata?')
    return A


def lazio(oggi, giorni):
    zone = {z: {g: {t: 0 for t in TIPI_LAZIO} for g in giorni} for z in ZONE_LAZIO.values()}
    fatti, emesso, doc = set(), None, None
    # dal più recente: per ogni tipo e giorno vale l'ultimo avviso che ne parla
    for data, tit, url in elenco_lazio():
        if (oggi - data).days > 3:
            continue
        try:
            R = leggi_avviso(testo_pdf(leggi(url)))
        except Exception as e:
            R = {t: {'verifica': f'PDF non leggibile ({type(e).__name__})'} for t in TIPI_LAZIO}
        for t, r in R.items():
            G = r.get('giorni') or [data.isoformat(), (data + dt.timedelta(days=1)).isoformat()]
            for g in G:
                if g not in giorni or (t, g) in fatti:
                    continue
                fatti.add((t, g))
                for z in zone:
                    zone[z][g][t] = 'verifica' if 'verifica' in r else r['zone'].get(z, 0)
                if doc is None:
                    emesso, doc = data.isoformat(), url
            if 'verifica' in r:
                print(f'  Lazio, {tit}, {t}: {r["verifica"]}')
    return {'fonte': 'Centro Funzionale Regione Lazio', 'link': doc or LAZIO, 'pagina': LAZIO, 'emesso': emesso, 'zone': zone}


# ---------------------------------------------------------------- piattaforma Allerta Meteo (Emilia-Romagna, Marche, Umbria)
PIATT = {
    'Emilia-Romagna': ('https://allertameteo.regione.emilia-romagna.it', 'Allerta Meteo Emilia-Romagna', {
        'A1': 'Montagna romagnola', 'A2': 'Alta collina romagnola', 'B1': 'Bassa collina e pianura romagnola', 'B2': 'Costa romagnola',
        'C1': 'Montagna bolognese', 'C2': 'Collina bolognese', 'D1': 'Pianura bolognese', 'D2': 'Costa ferrarese', 'D3': 'Pianura ferrarese',
        'E1': 'Montagna emiliana centrale', 'E2': 'Collina emiliana centrale', 'F1': 'Pianura modenese', 'F2': 'Pianura reggiana', 'F3': 'Pianura reggiana di Po',
        'G1': 'Alta collina piacentino-parmense', 'G2': 'Montagna piacentino-parmense', 'H1': 'Bassa collina piacentino-parmense', 'H2': 'Pianura piacentino-parmense'}),
    'Marche': ('https://allertameteo.regione.marche.it', 'Allerta Meteo Marche', {str(i): f'Marc-{i}' for i in range(1, 7)}),
    'Umbria': ('https://cfumbria.regione.umbria.it', 'Centro Funzionale Umbria', {
        'A': 'Alto Tevere', 'B': 'Medio Tevere', 'C': 'Chiascio - Topino', 'D': 'Nera - Corno', 'E': 'Trasimeno - Nestore', 'F': 'Chiani - Paglia'}),
}
# idraulica, idrogeologica e temporali arrivano già dal bollettino nazionale
TIPI_PIATT = {'vento': 'vento', 'neve': 'neve', 'ghiaccio-pioggia-gela': 'ghiaccio', 'mareggiate': 'mareggiate', 'stato-mare': 'mare', 'temperature-estreme': 'temperature'}


def piattaforma(reg, giorni):
    base, nome, Z = PIATT[reg]
    zone = {z: {} for z in Z.values()}
    for g, fine in zip(giorni, ('', '-domani')):
        L = json.loads(leggi(f'{base}/o/api/allerta/get-stato-allerta{fine}'))
        visti = set()
        for x in L:
            z = Z.get(x['area'])
            if not z:
                continue
            visti.add(z)
            ev = dict(e.split(':') for e in (x.get('eventi') or '').split(',') if ':' in e)
            zone[z][g] = {t: COL[ev[k]] for k, t in TIPI_PIATT.items() if ev.get(k) in COL}
        if g == giorni[0] and len(visti) != len(Z):
            raise RuntimeError(f'zone trovate {len(visti)} su {len(Z)}')
    return {'fonte': nome, 'link': base, 'pagina': base, 'emesso': None, 'zone': zone}


# ---------------------------------------------------------------- Lombardia: livelli ora per ora
LOMB = 'https://www.allertalom.regione.lombardia.it'
ZONE_LOMB = {f'IM-{i + 1:02d}': n for i, n in enumerate([
    'Valchiavenna', 'Media-bassa Valtellina', 'Alta Valtellina', 'Laghi e Prealpi Varesine', 'Lario e Prealpi occidentali', 'Orobie bergamasche',
    'Valcamonica', 'Laghi e Prealpi orientali', 'Nodo Idraulico di Milano', 'Pianura centrale', 'Alta pianura orientale', 'Bassa pianura occidentale',
    'Bassa pianura centro-occidentale', 'Bassa pianura centro-orientale', 'Bassa pianura orientale', 'Appennino pavese'])}


def lombardia(giorni):
    T = json.loads(leggi(f'{LOMB}/espcom/tipologie-mappa'))
    v = next(x for x in T if 'VENTO' in x['LABEL'].upper())
    R = ET.fromstring(leggi(f'{LOMB}/espcom/lista-zone?cdTipologiaGis={v["CD_TIPOLOGIA_GIS"]}&cdIstatComune='))
    zone, ore = {z: {} for z in ZONE_LOMB.values()}, {}
    for x in R.iter('item'):
        z, l = ZONE_LOMB.get(x.findtext('codiceZonaOmogenea')), int(x.findtext('cdLivello') or -1)
        if not z or l < 0:
            continue
        g = dt.datetime.fromtimestamp(int(x.findtext('dtPrevisione')) / 1000, ROMA).date().isoformat()
        if g in giorni:
            zone[z].setdefault(g, {'vento': 0})
            zone[z][g]['vento'] = max(zone[z][g]['vento'], l)
            ore[(z, g)] = ore.get((z, g), 0) + 1
    if not any(zone.values()):
        raise RuntimeError('nessun livello')
    # un verde su metà giornata non basta: per domani servono almeno 20 ore di previsione
    for (z, g), n in ore.items():
        if g != giorni[0] and n < 20 and zone[z][g]['vento'] == 0:
            zone[z][g]['vento'] = None
    em = v.get('DT_EMISSIONE')
    return {'fonte': 'allertaLOM, Regione Lombardia', 'link': LOMB, 'pagina': LOMB, 'zone': zone,
            'emesso': dt.datetime.fromtimestamp(em / 1000, ROMA).isoformat(timespec='minutes') if em else None}


# ----------------------------------------------------------------
def raccogli(ora, prima):
    oggi, giorni = ora.date(), [(ora.date() + dt.timedelta(days=k)).isoformat() for k in (0, 1)]
    fonti = {'Lazio': lambda: lazio(oggi, giorni), 'Lombardia': lambda: lombardia(giorni), **{r: (lambda r=r: piattaforma(r, giorni)) for r in PIATT}}
    out = {'aggiornato': ora.isoformat(timespec='minutes'), 'regioni': {}}
    for reg, f in fonti.items():
        try:
            R = f()
            # prima delle 16 un verde per domani non è definitivo: l'avviso può ancora uscire
            if ora.hour < 16:
                for z in R['zone'].values():
                    for t, l in z.get(giorni[1], {}).items():
                        if l == 0:
                            z[giorni[1]][t] = None
            R['letto'] = ora.isoformat(timespec='minutes')
            mx = {g: {t: max((l for z in R['zone'].values() for l in [z.get(g, {}).get(t)] if isinstance(l, int)), default=None) for t in {t for z in R['zone'].values() for t in z.get(g, {})}} for g in giorni}
            print(f'{reg}: ok', mx)
        except Exception as e:
            print(f'{reg}: ERRORE {type(e).__name__}: {e}')
            # si tiene la lettura precedente con la sua ora: il sito vede da solo se è vecchia
            R = (prima.get('regioni') or {}).get(reg)
            if R:
                R['errore'] = str(e)[:200]
        if R:
            out['regioni'][reg] = R
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--uscita', default='regioni.json')
    ap.add_argument('--prima', help='file della lettura precedente')
    ap.add_argument('--prova', type=int, default=0, help='rilegge le ultime N pagine di avvisi del Lazio e stampa che cosa ha capito')
    a = ap.parse_args()
    if a.prova:
        for p in range(1, a.prova + 1):
            for data, tit, url in elenco_lazio(p):
                try:
                    R = leggi_avviso(testo_pdf(leggi(url)))
                except Exception as e:
                    R = {'errore': repr(e)}
                if R:
                    print(tit, '|', json.dumps({t: (r if 'verifica' in r else [r['giorni'], {z[:12]: l for z, l in r['zone'].items()}]) for t, r in R.items()} if 'errore' not in R else R, ensure_ascii=False))
        return
    try:
        prima = json.load(open(a.prima, encoding='utf-8')) if a.prima else {}
    except Exception:
        prima = {}
    out = raccogli(dt.datetime.now(ROMA), prima)
    if not out['regioni']:
        sys.exit('nessuna regione letta')
    json.dump(out, open(a.uscita, 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))


if __name__ == '__main__':
    main()
