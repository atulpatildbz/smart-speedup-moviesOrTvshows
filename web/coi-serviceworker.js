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
