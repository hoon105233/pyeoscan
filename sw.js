/* 오프라인 지원: 처음 방문할 때 전부 저장해 두고, 이후에는 저장본을 사용 */
const CACHE = 'pyeoscan-v6';   // 파일을 고치면 v2, v3… 으로 올려야 새 버전이 적용됨
// 모델의 입력 크기를 바꿀 때는 파일 이름도 바꿔야 함 (화면에 남은 예전 코드가 새 모델을 읽지 않도록)
const FILES = [
  './', 'index.html', 'app.js', 'worker.js', 'manifest.json', 'icon-192.png', 'icon-512.png',
  'vendor/jspdf.umd.min.js', 'vendor/ort.wasm.min.js', 'vendor/ort-wasm-simd-threaded.mjs',
  'vendor/ort-wasm-simd-threaded.wasm', 'models/uvdoc.onnx', 'models/page.onnx'
];
self.addEventListener('install', e => e.waitUntil(
  caches.open(CACHE)
    .then(c => c.addAll(FILES.map(f => new Request(f, { cache: 'reload' }))))
    .then(() => self.skipWaiting())));
self.addEventListener('activate', e => e.waitUntil(
  caches.keys()
    .then(k => Promise.all(k.filter(n => n.startsWith('pyeoscan-') && n !== CACHE).map(n => caches.delete(n))))
    .then(() => self.clients.claim())));
self.addEventListener('fetch', e => {
  if (e.request.method !== 'GET' || new URL(e.request.url).origin !== location.origin) return;
  e.respondWith(caches.open(CACHE)
    .then(c => c.match(e.request, { ignoreSearch: true }))
    .then(hit => hit || fetch(e.request)));
});
