/* 이미지 처리 전담 워커: 펴기(UVDoc) → 손가락 제거 → 배경 흰색 */
importScripts('./vendor/ort.wasm.min.js');
ort.env.wasm.wasmPaths = new URL('./vendor/', self.location.href).href;
ort.env.wasm.numThreads = 1;

const MAX_SIDE = 2400;
let session = null;

async function getSession() {
  if (!session) {
    session = ort.InferenceSession.create('./models/uvdoc.onnx', { executionProviders: ['wasm'] });
    session.catch(() => { session = null; });
  }
  return session;
}

/* ---------- float16 ---------- */
const f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer);
function toHalf(v) {
  f32[0] = v;
  const x = u32[0], s = (x >>> 16) & 0x8000, e = ((x >>> 23) & 0xff) - 112, m = x & 0x7fffff;
  if (e <= 0) return e < -10 ? s : s | (((m | 0x800000) >> (14 - e)));
  if (e >= 31) return s | 0x7c00;
  return s | (e << 10) | (m >> 13);
}
function fromHalf(h) {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
  if (e === 0) return s * m * Math.pow(2, -24);
  if (e === 31) return m ? NaN : s * Infinity;
  return s * (1 + m / 1024) * Math.pow(2, e - 15);
}

/* ---------- 공통 ---------- */
function ctxOf(w, h) {
  const c = new OffscreenCanvas(w, h);
  return [c, c.getContext('2d', { willReadFrequently: true })];
}
async function decode(blob, rotate = 0) {
  const bmp = await createImageBitmap(blob, { imageOrientation: 'from-image' });
  const k = Math.min(1, MAX_SIDE / Math.max(bmp.width, bmp.height));
  const w = Math.round(bmp.width * k), h = Math.round(bmp.height * k);
  const swap = rotate % 180 !== 0;
  const [, g] = ctxOf(swap ? h : w, swap ? w : h);
  g.translate(g.canvas.width / 2, g.canvas.height / 2);
  g.rotate(rotate * Math.PI / 180);
  g.imageSmoothingQuality = 'high';
  g.drawImage(bmp, -w / 2, -h / 2, w, h);
  bmp.close();
  return g.getImageData(0, 0, g.canvas.width, g.canvas.height);
}
async function encode(img, quality) {
  const [c, g] = ctxOf(img.width, img.height);
  g.putImageData(img, 0, 0);
  return c.convertToBlob({ type: 'image/jpeg', quality });
}
function resize(img, w, h) {
  const [a, ag] = ctxOf(img.width, img.height);
  ag.putImageData(img, 0, 0);
  const [, g] = ctxOf(w, h);
  g.imageSmoothingQuality = 'high';
  g.drawImage(a, 0, 0, w, h);
  return g.getImageData(0, 0, w, h);
}

/* ---------- 1. 페이지 펴기 ---------- */
const IW = 488, IH = 712, GW = 31, GH = 45;

async function dewarp(src) {
  const s = await getSession();
  const small = resize(src, IW, IH).data;
  const n = IW * IH;
  const data = new Uint16Array(3 * n);
  const lut = new Uint16Array(256);
  for (let i = 0; i < 256; i++) lut[i] = toHalf(i / 255);
  for (let i = 0; i < n; i++)
    for (let c = 0; c < 3; c++) data[c * n + i] = lut[small[i * 4 + c]];

  const input = typeof Float16Array !== 'undefined' ? new Float16Array(data.buffer) : data;
  const out = await s.run({ [s.inputNames[0]]: new ort.Tensor('float16', input, [1, 3, IH, IW]) });
  const t = out[s.outputNames[0]];
  const raw = t.data;
  const grid = new Float32Array(2 * GW * GH);
  const half = t.type === 'float16' && raw instanceof Uint16Array;
  for (let i = 0; i < grid.length; i++) grid[i] = half ? fromHalf(raw[i]) : raw[i];
  return remap(src, grid);
}

function remap(src, grid) {
  const W = src.width, H = src.height, S = src.data, N = GW * GH;
  const X = new Float32Array(N), Y = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    X[i] = (grid[i] + 1) * (W - 1) / 2;
    Y[i] = (grid[N + i] + 1) * (H - 1) / 2;
  }
  // 격자의 실제 길이로 펼친 종이의 가로세로 비율 추정
  let rw = 0, ch = 0;
  for (let y = 0; y < GH; y++)
    for (let x = 1; x < GW; x++) { const i = y * GW + x; rw += Math.hypot(X[i] - X[i - 1], Y[i] - Y[i - 1]); }
  for (let x = 0; x < GW; x++)
    for (let y = 1; y < GH; y++) { const i = y * GW + x; ch += Math.hypot(X[i] - X[i - GW], Y[i] - Y[i - GW]); }
  let w = rw / GH, h = ch / GW;
  const k = Math.min(MAX_SIDE / Math.max(w, h), Math.max(1, 1400 / Math.max(w, h)));
  w = Math.max(200, Math.round(w * k)); h = Math.max(200, Math.round(h * k));

  const out = new ImageData(w, h), D = out.data;
  for (let oy = 0; oy < h; oy++) {
    const gy = (0.006 + 0.988 * oy / (h - 1)) * (GH - 1), y0 = Math.min(gy | 0, GH - 2), fy = gy - y0;
    for (let ox = 0; ox < w; ox++) {
      const gx = (0.006 + 0.988 * ox / (w - 1)) * (GW - 1), x0 = Math.min(gx | 0, GW - 2), fx = gx - x0;
      const i = y0 * GW + x0;
      const a = (1 - fx) * (1 - fy), b = fx * (1 - fy), c = (1 - fx) * fy, d = fx * fy;
      let px = X[i] * a + X[i + 1] * b + X[i + GW] * c + X[i + GW + 1] * d;
      let py = Y[i] * a + Y[i + 1] * b + Y[i + GW] * c + Y[i + GW + 1] * d;
      px = px < 0 ? 0 : px > W - 1.001 ? W - 1.001 : px;
      py = py < 0 ? 0 : py > H - 1.001 ? H - 1.001 : py;
      const ix = px | 0, iy = py | 0, u = px - ix, v = py - iy;
      const p = (iy * W + ix) * 4, q = p + W * 4, o = (oy * w + ox) * 4;
      for (let n = 0; n < 3; n++)
        D[o + n] = (S[p + n] * (1 - u) + S[p + 4 + n] * u) * (1 - v) + (S[q + n] * (1 - u) + S[q + 4 + n] * u) * v;
      D[o + 3] = 255;
    }
  }
  return out;
}

/* ---------- 2. 손가락 감지 (가장자리에 닿은 살색 덩어리) ---------- */
function dilate(m, w, h, r) {
  const t = new Uint8Array(w * h), o = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    let last = -1e9;
    for (let x = 0; x < w; x++) { if (m[y * w + x]) last = x; if (x - last <= r) t[y * w + x] = 1; }
    last = 1e9;
    for (let x = w - 1; x >= 0; x--) { if (m[y * w + x]) last = x; if (last - x <= r) t[y * w + x] = 1; }
  }
  for (let x = 0; x < w; x++) {
    let last = -1e9;
    for (let y = 0; y < h; y++) { if (t[y * w + x]) last = y; if (y - last <= r) o[y * w + x] = 1; }
    last = 1e9;
    for (let y = h - 1; y >= 0; y--) { if (t[y * w + x]) last = y; if (last - y <= r) o[y * w + x] = 1; }
  }
  return o;
}

function detectFinger(img, mw, mh) {
  const d = resize(img, mw, mh).data, n = mw * mh;
  const cr = new Float32Array(n), cb = new Float32Array(n), lum = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const r = d[i * 4], g = d[i * 4 + 1], b = d[i * 4 + 2];
    lum[i] = 0.299 * r + 0.587 * g + 0.114 * b;
    cr[i] = 128 + 0.5 * r - 0.4187 * g - 0.0813 * b;
    cb[i] = 128 - 0.1687 * r - 0.3313 * g + 0.5 * b;
  }
  // 종이 색(중앙값)보다 확실히 붉은 픽셀만 살색 후보 (누런 조명 대비)
  const sample = [];
  for (let i = 0; i < n; i += 7) sample.push(cr[i]);
  sample.sort((a, b) => a - b);
  const paperCr = sample[sample.length >> 1];
  const skin = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const r = d[i * 4], g = d[i * 4 + 1], b = d[i * 4 + 2];
    skin[i] = (cr[i] > 135 && cr[i] < 180 && cb[i] > 77 && cb[i] < 132 &&
      cr[i] - paperCr > 8 && r > g && g >= b - 8 && lum[i] > 50) ? 1 : 0;
  }
  const seen = new Uint8Array(n), keep = new Uint8Array(n), stack = new Int32Array(n);
  const mx = Math.round(mw * 0.04), my = Math.round(mh * 0.04);
  for (let s = 0; s < n; s++) {
    if (!skin[s] || seen[s]) continue;
    let top = 0, edge = false;
    const comp = [];
    stack[top++] = s; seen[s] = 1;
    while (top) {
      const i = stack[--top], x = i % mw, y = (i / mw) | 0;
      comp.push(i);
      if (x <= mx || x >= mw - 1 - mx || y <= my || y >= mh - 1 - my) edge = true;
      const near = [x > 0 ? i - 1 : -1, x < mw - 1 ? i + 1 : -1, y > 0 ? i - mw : -1, y < mh - 1 ? i + mw : -1];
      for (const j of near) if (j >= 0 && skin[j] && !seen[j]) { seen[j] = 1; stack[top++] = j; }
    }
    if (edge && comp.length > n * 0.0015 && comp.length < n * 0.15) for (const i of comp) keep[i] = 1;
  }
  // 손톱·그림자 테두리까지 덮도록 넓힘
  return dilate(keep, mw, mh, Math.max(2, Math.round(Math.max(mw, mh) * 0.008)));
}

/* 마스크 영역을 주변 종이 색으로 채움 (축소 → 확대 방식) */
function inpaint(img, mask, mw, mh) {
  const w = img.width, h = img.height, D = img.data;
  const M = new Uint8Array(w * h);
  let any = false;
  for (let y = 0; y < h; y++) {
    const my = Math.min(mh - 1, (y * mh / h) | 0);
    for (let x = 0; x < w; x++) if (mask[my * mw + Math.min(mw - 1, (x * mw / w) | 0)]) { M[y * w + x] = 1; any = true; }
  }
  if (!any) return;
  let L = { w, h, c: new Float32Array(w * h * 3), a: new Float32Array(w * h) };
  for (let i = 0; i < w * h; i++) if (!M[i]) {
    L.a[i] = 1;
    for (let k = 0; k < 3; k++) L.c[i * 3 + k] = D[i * 4 + k];
  }
  const levels = [L];
  while (L.w > 1 || L.h > 1) {
    const nw = Math.ceil(L.w / 2), nh = Math.ceil(L.h / 2);
    const N = { w: nw, h: nh, c: new Float32Array(nw * nh * 3), a: new Float32Array(nw * nh) };
    for (let y = 0; y < nh; y++) for (let x = 0; x < nw; x++) {
      let r = 0, g = 0, b = 0, cnt = 0, best = -1;
      const px = [];
      for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) {
        const sx = x * 2 + dx, sy = y * 2 + dy;
        if (sx >= L.w || sy >= L.h) continue;
        const j = sy * L.w + sx;
        if (!L.a[j]) continue;
        const l = L.c[j * 3] + L.c[j * 3 + 1] + L.c[j * 3 + 2];
        px.push([j, l]); best = Math.max(best, l);
      }
      // 글자(어두운 픽셀)는 빼고 종이 색만 평균
      for (const [j, l] of px) if (l >= best * 0.8) { r += L.c[j * 3]; g += L.c[j * 3 + 1]; b += L.c[j * 3 + 2]; cnt++; }
      if (cnt) { const i = y * nw + x; N.a[i] = 1; N.c[i * 3] = r / cnt; N.c[i * 3 + 1] = g / cnt; N.c[i * 3 + 2] = b / cnt; }
    }
    levels.push(N); L = N;
  }
  for (let l = levels.length - 2; l >= 0; l--) {
    const F = levels[l], C = levels[l + 1];
    for (let y = 0; y < F.h; y++) for (let x = 0; x < F.w; x++) {
      const i = y * F.w + x;
      if (F.a[i]) continue;
      const cx = Math.max(0, Math.min(C.w - 1, (x - 0.5) / 2)), cy = Math.max(0, Math.min(C.h - 1, (y - 0.5) / 2));
      const x0 = cx | 0, y0 = cy | 0, x1 = Math.min(C.w - 1, x0 + 1), y1 = Math.min(C.h - 1, y0 + 1), u = cx - x0, v = cy - y0;
      let sw = 0; const s = [0, 0, 0];
      for (const [j, wt] of [[y0 * C.w + x0, (1 - u) * (1 - v)], [y0 * C.w + x1, u * (1 - v)], [y1 * C.w + x0, (1 - u) * v], [y1 * C.w + x1, u * v]]) {
        if (!C.a[j]) continue;
        sw += wt; for (let k = 0; k < 3; k++) s[k] += C.c[j * 3 + k] * wt;
      }
      if (sw > 0) for (let k = 0; k < 3; k++) F.c[i * 3 + k] = s[k] / sw;
    }
    F.a.fill(1);
  }
  const R = levels[0].c;
  for (let i = 0; i < w * h; i++) if (M[i]) for (let k = 0; k < 3; k++) D[i * 4 + k] = R[i * 3 + k];
}

/* ---------- 3. 배경 흰색 ---------- */
function slideMax(src, w, h, r, pickMax) {
  const t = new Float32Array(w * h), o = new Float32Array(w * h);
  const better = pickMax ? Math.max : Math.min;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let v = src[y * w + x];
    for (let k = Math.max(0, x - r); k <= Math.min(w - 1, x + r); k++) v = better(v, src[y * w + k]);
    t[y * w + x] = v;
  }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let v = t[y * w + x];
    for (let k = Math.max(0, y - r); k <= Math.min(h - 1, y + r); k++) v = better(v, t[k * w + x]);
    o[y * w + x] = v;
  }
  return o;
}
function boxBlur(src, w, h, r) {
  const t = new Float32Array(w * h), o = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let s = 0, c = 0;
    for (let k = Math.max(0, x - r); k <= Math.min(w - 1, x + r); k++) { s += src[y * w + k]; c++; }
    t[y * w + x] = s / c;
  }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let s = 0, c = 0;
    for (let k = Math.max(0, y - r); k <= Math.min(h - 1, y + r); k++) { s += t[k * w + x]; c++; }
    o[y * w + x] = s / c;
  }
  return o;
}

function whiten(img, strength, gray) {
  const w = img.width, h = img.height, D = img.data;
  const k = 400 / Math.max(w, h);
  const sw = Math.max(1, Math.round(w * k)), sh = Math.max(1, Math.round(h * k));
  const small = resize(img, sw, sh).data;
  const bg = [0, 1, 2].map(c => {
    const p = new Float32Array(sw * sh);
    for (let i = 0; i < sw * sh; i++) p[i] = small[i * 4 + c];
    // 닫힘 연산: 글자를 지우고 종이+그림자 밝기만 남김
    return boxBlur(slideMax(slideMax(p, sw, sh, 6, true), sw, sh, 6, false), sw, sh, 6);
  });
  const white = 0.97 - strength * 0.17;  // 이 값보다 밝으면 흰색
  const black = 0.05 + strength * 0.25;  // 이 값보다 어두우면 검정
  const gain = 255 / (white - black);
  for (let y = 0; y < h; y++) {
    const fy = Math.max(0, Math.min(sh - 1.001, (y + 0.5) * sh / h - 0.5)), y0 = fy | 0, v = fy - y0, y1 = Math.min(sh - 1, y0 + 1);
    for (let x = 0; x < w; x++) {
      const fx = Math.max(0, Math.min(sw - 1.001, (x + 0.5) * sw / w - 0.5)), x0 = fx | 0, u = fx - x0, x1 = Math.min(sw - 1, x0 + 1);
      const o = (y * w + x) * 4;
      for (let c = 0; c < 3; c++) {
        const B = bg[c];
        const b = (B[y0 * sw + x0] * (1 - u) + B[y0 * sw + x1] * u) * (1 - v) + (B[y1 * sw + x0] * (1 - u) + B[y1 * sw + x1] * u) * v;
        D[o + c] = (D[o + c] / Math.max(b, 40) - black) * gain;
      }
      if (gray) D[o] = D[o + 1] = D[o + 2] = 0.299 * D[o] + 0.587 * D[o + 1] + 0.114 * D[o + 2];
    }
  }
}

/* ---------- 메시지 ---------- */
const jobs = {
  async dewarp({ file, rotate, flatten }) {
    let img = await decode(file, rotate);
    let warning = '';
    if (flatten) {
      try { img = await dewarp(img); }
      catch (e) { warning = '펴기에 실패해 원본을 사용했어요: ' + e.message; }
    }
    return { base: await encode(img, 0.95), warning };
  },
  async render({ base, finger, mode, strength, edit, editW, editH }) {
    const img = await decode(base);
    const k = 600 / Math.max(img.width, img.height);
    const mw = editW || Math.round(img.width * k), mh = editH || Math.round(img.height * k);
    const mask = finger ? detectFinger(img, mw, mh) : new Uint8Array(mw * mh);
    if (edit) for (let i = 0; i < mask.length; i++) {
      if (edit[i] === 1) mask[i] = 1; else if (edit[i] === 2) mask[i] = 0;
    }
    inpaint(img, mask, mw, mh);
    if (mode !== 'original') whiten(img, strength, mode === 'gray');
    return { out: await encode(img, 0.88), width: img.width, height: img.height, mask, mw, mh };
  }
};

self.onmessage = async ({ data }) => {
  try { self.postMessage({ id: data.id, result: await jobs[data.type](data) }); }
  catch (e) { self.postMessage({ id: data.id, error: e.message || String(e) }); }
};
