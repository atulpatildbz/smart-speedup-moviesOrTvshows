/*
 * coi-serviceworker.js — Enables Cross-Origin Isolation (COOP/COEP) on static hosts
 * like GitHub Pages so WebAssembly pthreads (SharedArrayBuffer) run multi-threaded
 * on both desktop and mobile browsers.
 */
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', event => event.waitUntil(self.clients.claim()));

self.addEventListener('fetch', event => {
  const req = event.request;
  if (req.cache === 'only-if-cached' && req.mode !== 'same-origin') return;
  const url = new URL(req.url);
  // Only rewrite same-origin responses; let cross-origin API/media requests pass straight through
  if (url.origin !== self.location.origin) return;
  if (url.pathname.startsWith('/api/')) return;
  event.respondWith(
    fetch(req)
      .then(res => {
        if (res.status === 0) return res;
        const headers = new Headers(res.headers);
        headers.set('Cross-Origin-Embedder-Policy', 'require-corp');
        headers.set('Cross-Origin-Opener-Policy', 'same-origin');
        return new Response(res.body, {
          status: res.status,
          statusText: res.statusText,
          headers,
        });
      })
      .catch(err => {
        throw err;
      })
  );
});
