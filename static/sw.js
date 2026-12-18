// Service worker tối giản: cache giao diện tĩnh, trang HTML luôn lấy mới (mạng trước), mất mạng thì báo offline.
const CACHE = "cineai-v1";
self.addEventListener("install", (e) => { self.skipWaiting(); });
self.addEventListener("activate", (e) => {
  e.waitUntil(caches.keys().then((ks) => Promise.all(ks.filter((k) => k !== CACHE).map((k) => caches.delete(k)))));
  self.clients.claim();
});
self.addEventListener("fetch", (e) => {
  const req = e.request;
  if (req.method !== "GET") return;
  const url = new URL(req.url);
  if (url.origin !== location.origin) return;           // không đụng tới video/ảnh CDN
  if (url.pathname.startsWith("/admin") || url.pathname.startsWith("/api")) return;
  if (req.mode === "navigate") {
    e.respondWith(fetch(req).catch(() => new Response(
      "<meta charset=utf-8><meta name=viewport content='width=device-width'><body style='background:#07090e;color:#f3f6fb;font-family:system-ui;text-align:center;padding:60px 20px'><h2>Mất kết nối mạng</h2><p>Hãy kiểm tra Wi-Fi/4G rồi tải lại trang.</p></body>",
      { headers: { "Content-Type": "text/html; charset=utf-8" } })));
    return;
  }
  if (url.pathname.startsWith("/static/") || url.pathname.startsWith("/icons/")) {
    e.respondWith(caches.open(CACHE).then(async (c) => {
      const hit = await c.match(req);
      if (hit) return hit;
      const res = await fetch(req);
      if (res.ok) c.put(req, res.clone());
      return res;
    }));
  }
});
