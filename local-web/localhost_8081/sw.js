// Offline cache for the Meeting Minutes Recorder PWA.
// The app itself, the vendored Whisper library and the ONNX runtime are cached
// here. Whisper model weights are cached separately by the library in OPFS.
const CACHE = 'eyewear-v8';
const ASSETS = [
  './',
  './index.html',
  './manifest.webmanifest',
  './icon-192.png',
  './icon-512.png',
  './vendor/lamejs.min.js'
];

// Only cache the inference runtime from these hosts. Hugging Face model files
// are deliberately excluded: the library stores those in OPFS already.
const RUNTIME_HOSTS = ['cdn.jsdelivr.net', 'unpkg.com'];
const ORT_PATH = /^\/npm\/onnxruntime-web@[^/]+\/dist\/(ort-wasm-simd-threaded\.asyncify\.(?:mjs|wasm))$/;

self.addEventListener('install', (e) => {
  e.waitUntil(
    caches.open(CACHE)
      .then((c) => c.addAll(ASSETS))
      .then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', (e) => {
  e.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

async function cacheFirst(request) {
  const cache = await caches.open(CACHE);
  const hit = await cache.match(request);
  if (hit) return hit;
  const resp = await fetch(request);
  if (resp && (resp.ok || resp.type === 'opaque')) {
    cache.put(request, resp.clone()).catch(() => {});
  }
  return resp;
}

async function networkFirst(request) {
  const cache = await caches.open(CACHE);
  try {
    const resp = await fetch(request);
    if (resp && resp.ok) cache.put(request, resp.clone()).catch(() => {});
    return resp;
  } catch (e) {
    const hit = await cache.match(request);
    if (hit) return hit;
    throw e;
  }
}

self.addEventListener('fetch', (e) => {
  const req = e.request;
  if (req.method !== 'GET') return;

  const url = new URL(req.url);

  if (url.origin !== location.origin) {
    // Serve the vendored ONNX runtime when the library asks the CDN for it.
    if (url.hostname === 'cdn.jsdelivr.net') {
      const m = url.pathname.match(ORT_PATH);
      if (m) {
        e.respondWith(
          caches.match('./vendor/ort/' + m[1]).then((hit) => hit || fetch(req))
        );
        return;
      }
    }
    if (RUNTIME_HOSTS.includes(url.hostname)) {
      e.respondWith(cacheFirst(req).catch(() => Response.error()));
    }
    return;
  }

  if (req.mode === 'navigate') {
    e.respondWith(
      networkFirst(req).catch(() => caches.match('./index.html'))
    );
    return;
  }

  e.respondWith(
    networkFirst(req).catch(() => Response.error())
  );
});
