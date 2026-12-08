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

let finder = null;
const getFinder = () => {
  if (!finder) {
    finder = ort.InferenceSession.create('./models/page.onnx', { executionProviders: ['wasm'] });
    finder.catch(() => { finder = null; });
  }
  return finder;
};

const FS = 224;

/* 종이 테두리의 8개 점 (좌상·상·우상·우·우하·하·좌하·좌, 0~1). 못 찾으면 null */
async function findPage(src) {
  const s = await getFinder();
  const small = resize(src, FS, FS).data;
  const input = new Float32Array(3 * FS * FS);
  for (let i = 0; i < FS * FS; i++) for (let c = 0; c < 3; c++) input[c * FS * FS + i] = small[i * 4 + c] / 255;
  const out = await s.run({ image: new ort.Tensor('float32', input, [1, 3, FS, FS]) });
  const p = out.points.data;
  const pts = Array.from({ length: 8 }, (_, i) => [p[i * 2], p[i * 2 + 1]]);
  let area = 0;
  for (let k = 0; k < 4; k++) {
    const a = pts[k * 2], b = pts[(k * 2 + 2) % 8];
    area += a[0] * b[1] - b[0] * a[1];
  }
  return area / 2 > .12 ? pts : null;      // 넓이가 너무 작거나 뒤집히면 실패로 봄
}

/* box 범위(여백 5% 포함)만 잘라 펴기 모델에 넣고, 좌표는 원본 기준으로 돌려줌 */
async function predictGrid(src, box) {
  const s = await getSession();
  const mx = (box[2] - box[0]) * .05, my = (box[3] - box[1]) * .05;
  const x0 = Math.max(0, box[0] - mx), y0 = Math.max(0, box[1] - my);
  const cw = Math.min(1, box[2] + mx) - x0, ch = Math.min(1, box[3] + my) - y0;
  const [full, fg] = ctxOf(src.width, src.height);
  fg.putImageData(src, 0, 0);
  const [, cg] = ctxOf(IW, IH);
  cg.imageSmoothingQuality = 'high';
  cg.drawImage(full, x0 * src.width, y0 * src.height, cw * src.width, ch * src.height, 0, 0, IW, IH);
  const small = cg.getImageData(0, 0, IW, IH).data;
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
    X[i] = x0 + ((half ? fromHalf(raw[i]) : raw[i]) + 1) / 2 * cw;
    Y[i] = y0 + ((half ? fromHalf(raw[N + i]) : raw[N + i]) + 1) / 2 * ch;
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

/* 옆면 가운데 점을 정확히 중간 위치로 정리. 접히거나 잘린 모서리는 두 변을 늘여 원래 모서리를 복원 */
function tidy(points, W, H) {
  const P = points.map(([x, y]) => [x * W, y * H]);
  const sides = [[0, 1, 2], [2, 3, 4], [6, 5, 4], [0, 7, 6]];
  const along = (a, m, b) => {
    const dx = P[b][0] - P[a][0], dy = P[b][1] - P[a][1];
    return ((P[m][0] - P[a][0]) * dx + (P[m][1] - P[a][1]) * dy) / (dx * dx + dy * dy || 1);
  };
  for (const [a, m, b] of sides) {
    const t = along(a, m, b);
    if (Math.abs(t - .5) < .25) continue;
    const bad = t > .5 ? b : a, far = t > .5 ? a : b;
    const [a2, m2, b2] = sides.find(s => s !== null && (s[0] === bad || s[2] === bad) && s[1] !== m);
    const q = P[a2 === bad ? b2 : a2], r = [P[m][0] - P[far][0], P[m][1] - P[far][1]];
    const e = [P[m2][0] - q[0], P[m2][1] - q[1]], den = r[0] * e[1] - r[1] * e[0];
    if (!den) continue;
    const k = ((q[0] - P[far][0]) * e[1] - (q[1] - P[far][1]) * e[0]) / den;
    const c = [P[far][0] + r[0] * k, P[far][1] + r[1] * k];
    if (Math.hypot(c[0] - P[bad][0], c[1] - P[bad][1]) > .2 * Math.max(W, H)) continue;
    P[bad] = c;
    P[m] = [(P[far][0] + c[0]) / 2, (P[far][1] + c[1]) / 2];
  }
  for (const [a, m, b] of sides) {
    const t = Math.max(.25, Math.min(.75, along(a, m, b)));
    for (let i = 0; i < 2; i++) {
      const off = P[m][i] - (P[a][i] + (P[b][i] - P[a][i]) * t);
      P[m][i] = (P[a][i] + P[b][i]) / 2 + off / (4 * t * (1 - t));
    }
  }
  return P.map(([x, y]) => [x / W, y / H]);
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

/* ---------- 3. 배경 흰색 (조명만 보정하고 색은 유지) ---------- */
function solve(A, b) {
  const n = b.length, M = A.map((r, i) => [...r, b[i]]);
  for (let a = 0; a < n; a++) for (let r = 0; r < n; r++) if (r !== a) {
    const f = M[r][a] / (M[a][a] || 1e-9);
    for (let k = a; k <= n; k++) M[r][k] -= f * M[a][k];
  }
  return M.map((r, i) => r[n] / (r[i] || 1e-9));
}
function boxMean(src, w, h, r) {
  const t = new Float32Array(w * h), o = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let s = 0;
    for (let k = -r; k <= r; k++) s += src[y * w + Math.max(0, Math.min(w - 1, x + k))];
    t[y * w + x] = s / (2 * r + 1);
  }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let s = 0;
    for (let k = -r; k <= r; k++) s += t[Math.max(0, Math.min(h - 1, y + k)) * w + x];
    o[y * w + x] = s / (2 * r + 1);
  }
  return o;
}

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

/* 종이 자체의 밝기 지도와 종이 색 추정 */
function lighting(img) {
  const k = 200 / Math.max(img.width, img.height);
  const w = Math.max(8, Math.round(img.width * k)), h = Math.max(8, Math.round(img.height * k));
  const d = resize(img, w, h).data, n = w * h;
  const L = new Float32Array(n), C1 = new Float32Array(n), C2 = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    L[i] = 0.299 * d[i * 4] + 0.587 * d[i * 4 + 1] + 0.114 * d[i * 4 + 2];
    C1[i] = (d[i * 4] - d[i * 4 + 1]) / (L[i] + 1);
    C2[i] = (d[i * 4 + 1] - d[i * 4 + 2]) / (L[i] + 1);
  }
  const bright = [...Array(n).keys()].sort((a, b) => L[b] - L[a]).slice(0, n >> 1);
  const med = a => bright.map(i => a[i]).sort((x, y) => x - y)[bright.length >> 1];
  const c1 = med(C1), c2 = med(C2);
  const neutral = i => Math.abs(C1[i] - c1) + Math.abs(C2[i] - c2) < .09;
  const terms = (x, y) => { const u = x / w - .5, v = y / h - .5; return [1, u, v, u * u, u * v, v * v]; };
  // 2차 곡면을 밝은 쪽에 맞춤 (글자·그림은 곡면보다 어두우므로 영향이 작아짐)
  let coef = null;
  for (let pass = 0; pass < 8; pass++) {
    const A = Array.from({ length: 6 }, () => new Array(6).fill(0)), b = new Array(6).fill(0);
    for (let y = 0; y < h; y += 2) for (let x = 0; x < w; x += 2) {
      const i = y * w + x;
      if (!neutral(i)) continue;
      const t = terms(x, y);
      let wt = 1;
      if (coef) {
        const e = L[i] / t.reduce((s, v, j) => s + v * coef[j], 0);
        wt = e < .85 ? .005 : e < .97 ? .08 : e > 1.15 ? .1 : 1;
      }
      for (let p = 0; p < 6; p++) { b[p] += wt * t[p] * L[i]; for (let q = 0; q < 6; q++) A[p][q] += wt * t[p] * t[q]; }
    }
    for (let p = 0; p < 6; p++) A[p][p] += p ? .5 : 1e-6;
    coef = solve(A, b);
  }
  const level = med(L);
  const surface = new Float32Array(n);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const v = terms(x, y).reduce((s, t, j) => s + t * coef[j], 0);
    surface[y * w + x] = Math.max(level * .6, Math.min(level * 1.3, v));
  }
  // 흰 종이 위의 그림자: 확실한 종이에서 시작해, 밝기가 서서히 변하는 곳으로만 번져 나감
  // (그림처럼 경계가 뚜렷한 곳은 넘어가지 않으므로 색·그림이 보존됨)
  const near = slideMax(slideMax(L, w, h, 3, true), w, h, 3, false);     // 글자를 지운 밝기
  const paper = new Uint8Array(n), queue = [];
  for (let i = 0; i < n; i++) {
    const e = near[i] / surface[i];
    if (neutral(i) && e > .9 && e < 1.15) { paper[i] = 1; queue.push(i); }
  }
  for (let q = 0; q < queue.length; q++) {
    const i = queue[q], x = i % w, y = i / w | 0;
    for (const j of [x > 0 ? i - 1 : -1, x < w - 1 ? i + 1 : -1, y > 0 ? i - w : -1, y < h - 1 ? i + w : -1]) {
      if (j < 0 || paper[j]) continue;
      if (Math.abs(C1[j] - c1) + Math.abs(C2[j] - c2) < .13 && near[j] > surface[j] * .45 && Math.abs(near[j] - near[i]) < near[i] * .065) {
        paper[j] = 1;
        queue.push(j);
      }
    }
  }
  // 색 영역 안쪽은 주변 종이의 보정값을 매끄럽게 이어 받음 (네모난 얼룩 방지)
  const num = new Float32Array(n), den = new Float32Array(n);
  for (let i = 0; i < n; i++) if (paper[i]) { num[i] = near[i] / surface[i]; den[i] = 1; }
  const wn = boxMean(num, w, h, 20), wd = boxMean(den, w, h, 20);
  const field = new Float32Array(n);
  for (let i = 0; i < n; i++) field[i] = paper[i] ? num[i] : wd[i] > .01 ? wn[i] / wd[i] : 1;
  for (let it = 0; it < 300; it++) for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = y * w + x;
    if (paper[i]) continue;
    const avg = (field[x > 0 ? i - 1 : i] + field[x < w - 1 ? i + 1 : i] + field[y > 0 ? i - w : i] + field[y < h - 1 ? i + w : i]) / 4;
    field[i] += 1.7 * (avg - field[i]);
  }
  const smooth = boxMean(field, w, h, 2);
  for (let i = 0; i < n; i++) surface[i] *= smooth[i];
  const tint = [0, 1, 2].map(c => med(Float32Array.from({ length: n }, (_, i) => d[i * 4 + c] / (L[i] + 1))));
  return { surface, w, h, tint };
}

/* 흐릿한 얇은 글씨를 또렷하게 (언샤프 마스크) */
function sharpen(img, amount) {
  const W = img.width, H = img.height, D = img.data;
  const L = new Float32Array(W * H);
  for (let i = 0; i < L.length; i++) L[i] = 0.299 * D[i * 4] + 0.587 * D[i * 4 + 1] + 0.114 * D[i * 4 + 2];
  const B = boxMean(L, W, H, 2);
  for (let i = 0; i < L.length; i++) {
    const d = (L[i] - B[i]) * amount;
    D[i * 4] += d; D[i * 4 + 1] += d; D[i * 4 + 2] += d;
  }
}

/* 조명 때문에 생긴 색 끼를 대부분 제거 */
const balance = tint => tint.map(t => Math.pow(1 / Math.max(.7, Math.min(1.3, t)), .8));

/* 조명 보정 후의 밝기 분포를 보고 흰색점·검정점·진하기를 정함 */
function levels(img, S, w, h, tint) {
  const W = 500, H = Math.max(8, Math.round(500 * img.height / img.width));
  const d = resize(img, W, H).data, wb = balance(tint);
  const hist = new Float64Array(160);
  let total = 0;
  for (let y = H * .03 | 0; y < H * .97; y++) for (let x = W * .03 | 0; x < W * .97; x++) {
    const o = (y * W + x) * 4;
    const light = S[Math.min(h - 1, y * h / H | 0) * w + Math.min(w - 1, x * w / W | 0)];
    const l = (0.299 * d[o] * wb[0] + 0.587 * d[o + 1] * wb[1] + 0.114 * d[o + 2] * wb[2]) / light;
    hist[Math.max(0, Math.min(159, l * 100 | 0))]++;
    total++;
  }
  const at = q => { let c = 0, i = 0; while (i < 159 && (c += hist[i]) < total * q) i++; return i / 100; };
  let paper = 100, best = -1;                // 가장 흔한 밝은 값 = 종이색
  for (let i = 82; i < 118; i++) {
    const v = hist[i - 1] + hist[i] + hist[i + 1];
    if (v > best) { best = v; paper = i / 100; }
  }
  let low = paper * 100, c = 0;              // 종이색보다 어두운 쪽 절반의 퍼짐 = 종이 잡티 정도
  while (low > 60 && (c += hist[low | 0]) < best / 3 * 2.2) low--;
  const noise = Math.max(.02, Math.min(.07, paper - low / 100));
  const ink = at(.015);                      // 가장 진한 글씨의 밝기
  const white = Math.max(.86, Math.min(1.02, paper - noise));
  const black = Math.max(.03, Math.min(.26, ink * .6));
  const faint = Math.max(0, Math.min(1, (ink - .25) / .35));   // 글씨가 흐린 사진일수록 1
  return { white, black, gamma: 1.08 + faint * .24, sharp: .5 + faint * .3 };
}

/* 글씨 획만 더 진하게 하기 위한 도구: 휘도와 그 주변 평균(박스 블러) */
function neighbourhood(img) {
  const W = img.width, H = img.height, D = img.data, r = Math.max(3, Math.round(Math.max(W, H) / 220));
  const Y = new Float32Array(W * H), T = new Float32Array(W * H), B = new Float32Array(W * H), M = new Float32Array(W * H);
  for (let i = 0; i < W * H; i++) Y[i] = .299 * D[i * 4] + .587 * D[i * 4 + 1] + .114 * D[i * 4 + 2];
  const blur = (src, dst, n, m, step, line) => {
    for (let a = 0; a < m; a++) {
      const o = a * line;
      let sum = 0;
      for (let k = -r; k <= r; k++) sum += src[o + Math.max(0, Math.min(n - 1, k)) * step];
      for (let k = 0; k < n; k++) {
        dst[o + k * step] = sum / (2 * r + 1);
        sum += src[o + Math.min(n - 1, k + r + 1) * step] - src[o + Math.max(0, k - r) * step];
      }
    }
  };
  blur(Y, T, W, H, 1, W);
  blur(T, B, H, W, W, 1);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {        // 3×3 평균 (입자 억제용)
    let sum = 0;
    for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++)
      sum += Y[Math.max(0, Math.min(H - 1, y + a)) * W + Math.max(0, Math.min(W - 1, x + b))];
    M[y * W + x] = sum / 9;
  }
  return { Y, B, M };
}

/* 글씨 획의 밝기(종이=1). 큰 그림이나 사진은 제외하고 가는 획만 봄 */
function strokeLevel(Y, B, W, H, S, w, h) {
  const hist = new Float64Array(100);
  let n = 0;
  for (let y = 2; y < H - 2; y += 3) for (let x = 2; x < W - 2; x += 3) {
    const i = y * W + x, light = S[Math.min(h - 1, y * h / H | 0) * w + Math.min(w - 1, x * w / W | 0)];
    if ((B[i] - Y[i]) / light < .08 || B[i] / light < .78) continue;
    hist[Math.max(0, Math.min(99, Y[i] / light * 100 | 0))]++;
    n++;
  }
  if (n < W * H / 9 * .002) return .5;
  let c = 0, i = 0;
  while (i < 99 && (c += hist[i]) < n * .25) i++;
  return i / 100;
}

function whiten(img, bright, ink, gray) {
  const W = img.width, H = img.height, D = img.data;
  const { surface: S, w, h, tint } = lighting(img);
  // 페이지마다 자동으로 정함. 슬라이더는 가운데(0.5)가 자동이고 양옆은 미세 조절
  const auto = levels(img, S, w, h, tint);
  const white = auto.white - (bright - .5) * 0.14;                        // 이 값보다 밝으면 흰색
  const { Y, B, M } = neighbourhood(img);
  const faint = Math.max(0, Math.min(1, (strokeLevel(Y, B, W, H, S, w, h) - .45) / .25));
  const boost = Math.max(0, .2 + faint * .9 + (ink - .5) * 1.2);         // 획을 더 진하게 하는 정도
  const black = Math.max(0, Math.min(.55, Math.max(.1, auto.black) + (ink - .5) * .3)); // 이 값보다 어두우면 검정
  const gamma = Math.min(auto.gamma, 1.18) + (ink - .5) * .5;
  const tone = new Float32Array(1601);
  for (let i = 0; i <= 1600; i++) tone[i] = 255 * Math.pow(Math.max(0, Math.min(1, (i / 1000 - black) / (white - black))), gamma);
  const wb = balance(tint);
  for (let y = 0; y < H; y++) {
    const fy = Math.max(0, Math.min(h - 1.001, (y + .5) * h / H - .5)), y0 = fy | 0, v = fy - y0;
    for (let x = 0; x < W; x++) {
      const fx = Math.max(0, Math.min(w - 1.001, (x + .5) * w / W - .5)), x0 = fx | 0, u = fx - x0;
      const i = y0 * w + x0;
      const light = (S[i] * (1 - u) + S[i + 1] * u) * (1 - v) + (S[i + w] * (1 - u) + S[i + w + 1] * u) * v;
      const o = (y * W + x) * 4;
      let r = D[o] * wb[0] / light, g = D[o + 1] * wb[1] / light, b = D[o + 2] * wb[2] / light;
      let l = 0.299 * r + 0.587 * g + 0.114 * b;
      const dip = (B[y * W + x] - M[y * W + x]) / light - .02;          // 주변보다 어두운 만큼 (종이 잡티는 무시)
      if (dip > 0 && l > .02) {
        const f = Math.max(.4, 1 - boost * dip / l);
        r *= f; g *= f; b *= f; l *= f;
      }
      const t = tone[Math.min(1600, l * 1000 | 0)];
      if (gray) { D[o] = D[o + 1] = D[o + 2] = t; continue; }
      const k = t / (l + 1e-4);
      // 색은 비율을 유지하되 살짝 진하게. 흰 종이의 옅은 색 얼룩은 흰색으로
      let sat = 1.12;
      if (t > 200) {
        const chroma = (Math.max(r, g, b) - Math.min(r, g, b)) * k;
        if (chroma < 26) sat *= Math.max(0, (chroma - 10) / 16);
      }
      D[o] = t + (r * k - t) * sat;
      D[o + 1] = t + (g * k - t) * sat;
      D[o + 2] = t + (b * k - t) * sat;
    }
  }
  sharpen(img, Math.min(auto.sharp, .55));
}

/* ---------- 메시지 ---------- */
const jobs = {
  async dewarp({ file, rotate, flatten, points }) {
    const src = await decode(file, rotate);
    let target = points, grid = identityGrid(), warning = '';
    if (flatten) {
      try {
        if (!target) target = await findPage(src);
        if (!target) warning = '종이를 찾지 못했어요. "모서리" 버튼으로 맞춰 주세요.';
        const xs = target ? target.map(p => p[0]) : [0, 1], ys = target ? target.map(p => p[1]) : [0, 1];
        grid = await predictGrid(src, [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)]);
      } catch (e) { warning = '펴기에 실패해 원본 모양을 사용했어요: ' + e.message; }
    }
    if (target) grid = fitOutline(grid, tidy(target, src.width, src.height));   // 테두리는 찾은(또는 직접 맞춘) 위치에 정확히 맞춤
    const img = flatten || target ? remap(src, grid, ...sizeOf(src, grid)) : src;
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
