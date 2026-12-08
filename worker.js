/* 이미지 처리 전담 워커: 펴기(UVDoc) → 손가락 제거 → 배경 흰색 */
importScripts('./vendor/ort.wasm.min.js');
ort.env.wasm.wasmPaths = new URL('./vendor/', self.location.href).href;
ort.env.wasm.numThreads = 1;

const MAX_SIDE = 3200;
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

async function predictGrid(src) {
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
  const half = t.type === 'float16' && raw instanceof Uint16Array;
  const N = GW * GH, X = new Float32Array(N), Y = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    X[i] = ((half ? fromHalf(raw[i]) : raw[i]) + 1) / 2;
    Y[i] = ((half ? fromHalf(raw[N + i]) : raw[N + i]) + 1) / 2;
  }
  return { X, Y };   // 원본 사진 기준 0~1 좌표
}

function identityGrid() {
  const X = new Float32Array(GW * GH), Y = new Float32Array(GW * GH);
  for (let j = 0; j < GH; j++) for (let i = 0; i < GW; i++) { X[j * GW + i] = i / (GW - 1); Y[j * GW + i] = j / (GH - 1); }
  return { X, Y };
}

/* 격자에서 (u, v) 위치의 원본 좌표 */
function at(g, u, v) {
  const gx = Math.max(0, Math.min(1, u)) * (GW - 1), gy = Math.max(0, Math.min(1, v)) * (GH - 1);
  const x0 = Math.min(gx | 0, GW - 2), y0 = Math.min(gy | 0, GH - 2), fx = gx - x0, fy = gy - y0, i = y0 * GW + x0;
  const a = (1 - fx) * (1 - fy), b = fx * (1 - fy), c = (1 - fx) * fy, d = fx * fy;
  return [g.X[i] * a + g.X[i + 1] * b + g.X[i + GW] * c + g.X[i + GW + 1] * d,
          g.Y[i] * a + g.Y[i + 1] * b + g.Y[i + GW] * c + g.Y[i + GW + 1] * d];
}

/* 테두리 8점: 좌상, 상중, 우상, 우중, 우하, 하중, 좌하, 좌중 */
const UV = [[0, 0], [.5, 0], [1, 0], [1, .5], [1, 1], [.5, 1], [0, 1], [0, .5]];
const outline = g => UV.map(([u, v]) => at(g, u, v));

/* 세 점(시작, 가운데, 끝)을 지나는 곡선 */
function curve(a, m, b, t) {
  const p = 2 * (t - .5) * (t - 1), q = -4 * t * (t - 1), r = 2 * t * (t - .5);
  return [a[0] * p + m[0] * q + b[0] * r, a[1] * p + m[1] * q + b[1] * r];
}

/* 사용자가 옮긴 테두리만큼 격자 전체를 부드럽게 이동 (AI가 편 안쪽 모양은 유지) */
function fitOutline(g, target) {
  const base = outline(g);
  const d = target.map((p, i) => [p[0] - base[i][0], p[1] - base[i][1]]);
  const out = { X: new Float32Array(GW * GH), Y: new Float32Array(GW * GH) };
  for (let j = 0; j < GH; j++) for (let i = 0; i < GW; i++) {
    const u = i / (GW - 1), v = j / (GH - 1), k = j * GW + i;
    const T = curve(d[0], d[1], d[2], u), B = curve(d[6], d[5], d[4], u);
    const L = curve(d[0], d[7], d[6], v), R = curve(d[2], d[3], d[4], v);
    for (const [c, arr, from] of [[0, out.X, g.X], [1, out.Y, g.Y]]) {
      const corner = (1 - u) * (1 - v) * d[0][c] + u * (1 - v) * d[2][c] + u * v * d[4][c] + (1 - u) * v * d[6][c];
      arr[k] = from[k] + (1 - v) * T[c] + v * B[c] + (1 - u) * L[c] + u * R[c] - corner;
    }
  }
  return out;
}

/* 펼친 결과의 가장자리에 남은 책상색을 찾아 격자를 안쪽으로 당김 */
function trimDesk(src, g) {
  const w = 240, h = 340;
  const d = remap(src, g, w, h).data;
  const lum = i => 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
  const centre = [];
  for (let y = h * .15 | 0; y < h * .85; y += 3) for (let x = w * .15 | 0; x < w * .85; x += 3) centre.push((y * w + x) * 4);
  centre.sort((a, b) => lum(b) - lum(a));
  const paper = centre.slice(0, centre.length >> 1);
  const med = f => paper.map(f).sort((a, b) => a - b)[paper.length >> 1];
  const pl = med(lum), prg = med(i => (d[i] - d[i + 1]) / (lum(i) + 1)), pgb = med(i => (d[i + 1] - d[i + 2]) / (lum(i) + 1));
  const isDesk = (x, y) => {
    const i = (y * w + x) * 4, l = lum(i);
    return l < pl * .45 || Math.abs((d[i] - d[i + 1]) / (l + 1) - prg) + Math.abs((d[i + 1] - d[i + 2]) / (l + 1) - pgb) > .13;
  };
  // 한쪽 변: 가장자리부터 안으로 들어가며 책상색이 끝나는 깊이(0~1)
  function side(count, len, get) {
    const depth = [];
    for (let k = 0; k < count; k++) {
      let last = 0, gap = 0;
      for (let t = 0; t < len * .22; t++) {
        if (get(k, t)) { last = t + 1; gap = 0; }
        else if (++gap > len * .035) break;
      }
      depth.push(last / len);
    }
    if (depth.filter(v => v > .008).length < count * .3) return () => 0;
    // 튀는 값(손가락 등)을 걸러 가며 2차 곡선 맞춤
    let use = depth.map((_, k) => k), c = [0, 0, 0];
    for (let pass = 0; pass < 3; pass++) {
      const M = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]];
      for (const k of use) {
        const t = k / (count - 1), r = [1, t, t * t];
        for (let a = 0; a < 3; a++) { for (let b = 0; b < 3; b++) M[a][b] += r[a] * r[b]; M[a][3] += r[a] * depth[k]; }
      }
      for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) if (a !== b) {
        const f = M[b][a] / M[a][a];
        for (let n = a; n < 4; n++) M[b][n] -= f * M[a][n];
      }
      c = [0, 1, 2].map(a => M[a][3] / M[a][a]);
      const err = k => { const t = k / (count - 1); return depth[k] - (c[0] + c[1] * t + c[2] * t * t); };
      const next = depth.map((_, k) => k).filter(k => Math.abs(err(k)) < .025);
      if (next.length < count * .3) break;
      use = next;
    }
    return t => { const v = c[0] + c[1] * t + c[2] * t * t; return v > .004 ? Math.min(.22, v + .006) : 0; };
  }
  const top = side(w, h, (x, t) => isDesk(x, t)), bottom = side(w, h, (x, t) => isDesk(x, h - 1 - t));
  const left = side(h, w, (y, t) => isDesk(t, y)), right = side(h, w, (y, t) => isDesk(w - 1 - t, y));
  const out = { X: new Float32Array(GW * GH), Y: new Float32Array(GW * GH) };
  for (let j = 0; j < GH; j++) for (let i = 0; i < GW; i++) {
    const u = i / (GW - 1), v = j / (GH - 1);
    const [x, y] = at(g, left(v) + u * (1 - left(v) - right(v)), top(u) + v * (1 - top(u) - bottom(u)));
    out.X[j * GW + i] = x; out.Y[j * GW + i] = y;
  }
  return out;
}

/* 격자의 실제 길이로 펼친 종이의 크기 추정 */
function sizeOf(src, g) {
  const W = src.width, H = src.height;
  const dist = (i, j) => Math.hypot((g.X[i] - g.X[j]) * W, (g.Y[i] - g.Y[j]) * H);
  let rw = 0, ch = 0;
  for (let y = 0; y < GH; y++) for (let x = 1; x < GW; x++) rw += dist(y * GW + x, y * GW + x - 1);
  for (let x = 0; x < GW; x++) for (let y = 1; y < GH; y++) ch += dist(y * GW + x, (y - 1) * GW + x);
  const w = rw / GH, h = ch / GW;
  const k = Math.min(MAX_SIDE / Math.max(w, h), Math.max(1, 2200 / Math.max(w, h)));
  return [Math.max(200, Math.round(w * k)), Math.max(200, Math.round(h * k))];
}

function remap(src, g, w, h) {
  const W = src.width, H = src.height, S = src.data;
  const X = g.X.map(v => v * (W - 1)), Y = g.Y.map(v => v * (H - 1));
  const out = new ImageData(w, h), D = out.data;
  for (let oy = 0; oy < h; oy++) {
    const gy = (0.004 + 0.992 * oy / (h - 1)) * (GH - 1), y0 = Math.min(gy | 0, GH - 2), fy = gy - y0;
    for (let ox = 0; ox < w; ox++) {
      const gx = (0.004 + 0.992 * ox / (w - 1)) * (GW - 1), x0 = Math.min(gx | 0, GW - 2), fx = gx - x0;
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

/* 남은 책상 조각 정리: 사진 테두리(책상)와 같은 색이 결과 가장자리에 붙어 있으면 종이색으로 채움 */
function cleanEdges(img, src) {
  const med = a => a.sort((x, y) => x - y)[a.length >> 1];
  const tone = (d, i) => {
    const l = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
    return [l, (d[i] - d[i + 1]) / (l + 1), (d[i + 1] - d[i + 2]) / (l + 1)];
  };
  const stats = list => [0, 1, 2].map(c => med(list.map(t => t[c])));
  const border = [], S = src.data, W = src.width, H = src.height;
  for (let k = 0; k < 200; k++) {
    const x = (k + .5) / 200 * W | 0, y = (k + .5) / 200 * H | 0;
    for (const [px, py] of [[x, 2], [x, H - 3], [2, y], [W - 3, y]]) border.push(tone(S, (py * W + px) * 4));
  }
  const desk = stats(border);
  const k = 600 / Math.max(img.width, img.height);
  const w = Math.round(img.width * k), h = Math.round(img.height * k);
  const d = resize(img, w, h).data;
  const mid = [];
  for (let y = h * .2 | 0; y < h * .8; y += 4) for (let x = w * .2 | 0; x < w * .8; x += 4) mid.push(tone(d, (y * w + x) * 4));
  mid.sort((a, b) => b[0] - a[0]);
  const paper = stats(mid.slice(0, mid.length >> 1));
  const gap = (a, b) => Math.abs(a[1] - b[1]) + Math.abs(a[2] - b[2]);
  if (gap(desk, paper) < .12 && desk[0] > paper[0] * .6) return;   // 책상과 종이를 구분할 수 없으면 건드리지 않음
  const like = i => {
    const t = tone(d, i * 4);
    const span = gap(desk, paper);
    // 종이색과 섞인 경계 픽셀까지 포함
    if (span > .2) return gap(t, paper) > .09 && gap(t, desk) < span * .7 && t[0] > desk[0] * .55 && t[0] < desk[0] * 1.45;
    return gap(t, desk) < .14 && t[0] > desk[0] * .55 && t[0] < desk[0] * 1.45 && t[0] < paper[0] * .6;
  };
  // 얇은 조각만 지움: 안쪽 깊이 튀어나온 덩어리(손가락, 색 도형)는 건드리지 않음
  const seen = new Uint8Array(w * h), mask = new Uint8Array(w * h);
  const thin = Math.max(w, h) * .035;
  const depth = i => { const x = i % w, y = i / w | 0; return Math.min(x, w - 1 - x, y, h - 1 - y); };
  for (let start = 0; start < w * h; start++) {
    if (seen[start] || depth(start) > 2 || !like(start)) continue;
    const comp = [start];
    let deep = 0;
    seen[start] = 1;
    for (let n = 0; n < comp.length; n++) {
      const i = comp[n], x = i % w, y = i / w | 0;
      deep = Math.max(deep, depth(i));
      for (const j of [x > 0 ? i - 1 : -1, x < w - 1 ? i + 1 : -1, y > 0 ? i - w : -1, y < h - 1 ? i + w : -1])
        if (j >= 0 && !seen[j] && like(j)) { seen[j] = 1; comp.push(j); }
    }
    if (deep <= thin) for (const i of comp) mask[i] = 1;
  }
  inpaint(img, dilate(mask, w, h, 5), w, h);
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

function whiten(img, bright, ink, gray) {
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
  // 사진·진한 색 영역이 하얗게 날아가지 않도록 배경 밝기에 하한을 둠
  for (const B of bg) {
    const level = Float32Array.from(B).sort()[B.length * 3 >> 2];
    for (let i = 0; i < B.length; i++) B[i] = Math.max(B[i], level * 0.56, 40);
  }
  const white = 1.02 - bright * 0.14;   // 이 값보다 밝으면 흰색
  const black = 0.06 + ink * 0.2;       // 이 값보다 어두우면 검정
  const gamma = 1 + ink;                // 옅은 글자를 진하게
  const tone = new Uint8ClampedArray(1501);
  for (let i = 0; i <= 1500; i++) tone[i] = 255 * Math.pow(Math.max(0, Math.min(1, (i / 1000 - black) / (white - black))), gamma);
  for (let y = 0; y < h; y++) {
    const fy = Math.max(0, Math.min(sh - 1.001, (y + 0.5) * sh / h - 0.5)), y0 = fy | 0, v = fy - y0, y1 = Math.min(sh - 1, y0 + 1);
    for (let x = 0; x < w; x++) {
      const fx = Math.max(0, Math.min(sw - 1.001, (x + 0.5) * sw / w - 0.5)), x0 = fx | 0, u = fx - x0, x1 = Math.min(sw - 1, x0 + 1);
      const o = (y * w + x) * 4;
      for (let c = 0; c < 3; c++) {
        const B = bg[c];
        const b = (B[y0 * sw + x0] * (1 - u) + B[y0 * sw + x1] * u) * (1 - v) + (B[y1 * sw + x0] * (1 - u) + B[y1 * sw + x1] * u) * v;
        D[o + c] = tone[Math.min(1500, D[o + c] / b * 1000 | 0)];
      }
      if (gray) D[o] = D[o + 1] = D[o + 2] = 0.299 * D[o] + 0.587 * D[o + 1] + 0.114 * D[o + 2];
    }
  }
}

/* ---------- 메시지 ---------- */
const jobs = {
  async dewarp({ file, rotate, flatten, trim, points }) {
    const src = await decode(file, rotate);
    let grid = identityGrid(), warning = '';
    if (flatten) {
      try { grid = await predictGrid(src); }
      catch (e) { warning = '펴기에 실패해 원본 모양을 사용했어요: ' + e.message; }
    }
    if (points) grid = fitOutline(grid, points);        // 직접 맞춘 모서리가 우선
    else if (trim) grid = trimDesk(src, grid);
    const img = flatten || points || trim ? remap(src, grid, ...sizeOf(src, grid)) : src;
    if (trim) cleanEdges(img, src);
    return { base: await encode(img, 0.95), warning, outline: outline(grid) };
  },
  async render({ base, finger, mode, bright, strength, edit, editW, editH }) {
    const img = await decode(base);
    const k = 600 / Math.max(img.width, img.height);
    const mw = editW || Math.round(img.width * k), mh = editH || Math.round(img.height * k);
    const mask = finger ? detectFinger(img, mw, mh) : new Uint8Array(mw * mh);
    if (edit) for (let i = 0; i < mask.length; i++) {
      if (edit[i] === 1) mask[i] = 1; else if (edit[i] === 2) mask[i] = 0;
    }
    inpaint(img, mask, mw, mh);
    if (mode !== 'original') whiten(img, bright, strength, mode === 'gray');
    return { out: await encode(img, 0.9), width: img.width, height: img.height, mask, mw, mh };
  }
};

self.onmessage = async ({ data }) => {
  try { self.postMessage({ id: data.id, result: await jobs[data.type](data) }); }
  catch (e) { self.postMessage({ id: data.id, error: e.message || String(e) }); }
};
