// MeteoL: tiene in memoria la pagina, le icone e le librerie, così l'app si apre subito.
// I dati meteo, le allerte e il radar non passano dalla memoria: arrivano sempre aggiornati dalla rete.
const CACHE='meteol-2026-12-28-1';
const BASE=["./", "index.html", "manifest.webmanifest", "icone/icona-192.png", "icone/icona-512.png", "icone/apple-touch-icon.png", "icone/favicon-32.png", "comuni.min.json", "zone/indice.json"];
const LIBRERIE=['cdnjs.cloudflare.com','fonts.googleapis.com','fonts.gstatic.com'];
self.addEventListener('install',e=>{e.waitUntil(caches.open(CACHE).then(c=>c.addAll(BASE)).then(()=>self.skipWaiting()))});
self.addEventListener('activate',e=>{e.waitUntil(caches.keys().then(K=>Promise.all(K.filter(k=>k.startsWith('meteol-')&&k!==CACHE).map(k=>caches.delete(k)))).then(()=>self.clients.claim()))});
self.addEventListener('fetch',e=>{
  const r=e.request;if(r.method!=='GET')return;
  const u=new URL(r.url);
  if(r.mode==='navigate'&&u.origin===location.origin){
    // la pagina: prima la rete (così gli aggiornamenti arrivano subito), senza rete la copia salvata
    e.respondWith(fetch(r).then(x=>{if(x.ok){const y=x.clone();caches.open(CACHE).then(c=>c.put('index.html',y))}return x})
      .catch(()=>caches.match('index.html').then(x=>x||caches.match('./'))));return}
  const nostro=u.origin===location.origin&&u.pathname.startsWith(new URL('./',self.registration.scope).pathname);
  if(nostro&&u.pathname.includes('/dati/')){
    // previsioni elaborate: sempre la versione più recente, la copia salvata solo senza rete
    e.respondWith(fetch(r).then(x=>{if(x.ok){const y=x.clone();caches.open(CACHE).then(c=>c.put(r,y))}return x}).catch(()=>caches.match(r)));return}
  if(nostro||LIBRERIE.includes(u.hostname)){
    // icone, elenco comuni, font e Leaflet: copia salvata subito, aggiornata in sottofondo
    e.respondWith(caches.open(CACHE).then(c=>c.match(r).then(m=>{
      const f=fetch(r).then(x=>{if(x.ok||x.type==='opaque')c.put(r,x.clone());return x}).catch(()=>m);
      return m||f})))}
});
// MeteoL: tiene in memoria la pagina, le icone e le librerie, così l'app si apre subito.
// I dati meteo, le allerte e il radar non passano dalla memoria: arrivano sempre aggiornati dalla rete.
const CACHE='meteol-2026-12-27-2';
const BASE=["./", "index.html", "manifest.webmanifest", "icone/icona-192.png", "icone/icona-512.png", "icone/apple-touch-icon.png", "icone/favicon-32.png", "comuni.min.json", "zone/indice.json"];
const LIBRERIE=['cdnjs.cloudflare.com','fonts.googleapis.com','fonts.gstatic.com'];
self.addEventListener('install',e=>{e.waitUntil(caches.open(CACHE).then(c=>c.addAll(BASE)).then(()=>self.skipWaiting()))});
self.addEventListener('activate',e=>{e.waitUntil(caches.keys().then(K=>Promise.all(K.filter(k=>k.startsWith('meteol-')&&k!==CACHE).map(k=>caches.delete(k)))).then(()=>self.clients.claim()))});
self.addEventListener('fetch',e=>{
  const r=e.request;if(r.method!=='GET')return;
  const u=new URL(r.url);
  if(r.mode==='navigate'&&u.origin===location.origin){
    // la pagina: prima la rete (così gli aggiornamenti arrivano subito), senza rete la copia salvata
    e.respondWith(fetch(r).then(x=>{if(x.ok){const y=x.clone();caches.open(CACHE).then(c=>c.put('index.html',y))}return x})
      .catch(()=>caches.match('index.html').then(x=>x||caches.match('./'))));return}
  const nostro=u.origin===location.origin&&u.pathname.startsWith(new URL('./',self.registration.scope).pathname);
  if(nostro&&u.pathname.includes('/dati/')){
    // previsioni elaborate: sempre la versione più recente, la copia salvata solo senza rete
    e.respondWith(fetch(r).then(x=>{if(x.ok){const y=x.clone();caches.open(CACHE).then(c=>c.put(r,y))}return x}).catch(()=>caches.match(r)));return}
  if(nostro||LIBRERIE.includes(u.hostname)){
    // icone, elenco comuni, font e Leaflet: copia salvata subito, aggiornata in sottofondo
    e.respondWith(caches.open(CACHE).then(c=>c.match(r).then(m=>{
      const f=fetch(r).then(x=>{if(x.ok||x.type==='opaque')c.put(r,x.clone());return x}).catch(()=>m);
      return m||f})))}
});
