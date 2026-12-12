const $ = id => document.getElementById(id);
const worker = new Worker('worker.js');
const waiting = new Map();
let seq = 0;
worker.onmessage = ({ data }) => {
  const p = waiting.get(data.id);
  waiting.delete(data.id);
  data.error ? p.reject(new Error(data.error)) : p.resolve(data.result);
};
worker.onerror = e => {
  for (const p of waiting.values()) p.reject(new Error(e.message || '처리 모듈을 불러오지 못했어요'));
  waiting.clear();
};
const call = (type, args) => new Promise((resolve, reject) => {
  const id = ++seq;
  waiting.set(id, { resolve, reject });
  worker.postMessage({ id, type, ...args });
});

const pages = [];
let busy = false;

const options = () => ({
  flatten: $('flatten').checked,
  finger: $('finger').checked,
  mode: $('mode').value,
  bright: Number($('bright').value),
  strength: Number($('strength').value)
});
const baseKey = (p, o) => `${p.rotate}|${o.flatten}|${p.shape}`;
const outKey = (p, o) => `${baseKey(p, o)}|${o.finger}|${o.mode}|${o.bright}|${o.strength}|${p.version}`;
const stale = (p, o = options()) => p.key !== outKey(p, o) && p.failed !== outKey(p, o);

/* 바뀐 페이지만 한 장씩 다시 처리 */
async function pump() {
  if (busy) return;
  busy = true;
  for (;;) {
    const o = options();
    const p = pages.find(p => stale(p, o));
    if (!p) break;
    const key = outKey(p, o), bk = baseKey(p, o);
    draw();
    try {
      if (p.baseKey !== bk) {
        $('status').textContent = `${pages.indexOf(p) + 1}쪽 펴는 중… (처음 한 번은 모델을 불러와서 느려요)`;
        const r = await call('dewarp', { file: p.file, rotate: p.rotate, flatten: o.flatten, points: p.points });
        p.base = r.base; p.baseKey = bk; p.outline = r.outline; p.warning = r.warning;
        p.edit = null;  // 모양이 바뀌면 손으로 칠한 위치는 무효
      }
      $('status').textContent = `${pages.indexOf(p) + 1}쪽 다듬는 중…`;
      const r = await call('render', { base: p.base, ...o, edit: p.edit, editW: p.edit && p.mw, editH: p.edit && p.mh });
      if (p.url) URL.revokeObjectURL(p.url);
      Object.assign(p, { out: r.out, url: URL.createObjectURL(r.out), width: r.width, height: r.height, mask: r.mask, mw: r.mw, mh: r.mh, key, failed: null });
    } catch (e) {
      p.failed = key;
      p.warning = '처리 실패: ' + e.message;
    }
  }
  busy = false;
  draw();
}

function draw() {
  const box = $('pages');
  box.textContent = '';
  const o = options();
  pages.forEach((p, i) => {
    const el = document.createElement('div');
    el.className = 'page';
    const done = p.key === outKey(p, o);
    el.innerHTML = `<div class="thumb"></div>
      <div class="row"><span class="num">${i + 1}쪽</span>
        <button data-a="up" title="앞으로">←</button><button data-a="down" title="뒤로">→</button>
        <button data-a="rotate" title="90도 회전">⟳</button>
        <button data-a="corner">모서리</button><button data-a="edit">지우개</button><button data-a="del" title="삭제">✕</button></div>
      <div class="warn"></div>`;
    const t = el.querySelector('.thumb');
    if (done) {
      const img = new Image();
      img.src = p.url; img.alt = `${i + 1}쪽 결과`;
      t.append(img);
    } else t.textContent = p.failed === outKey(p, o) ? '처리하지 못했어요' : '처리 중…';
    el.querySelector('.warn').textContent = p.warning || '';
    for (const b of el.querySelectorAll('[data-a=edit],[data-a=corner]')) b.disabled = !done;   // 다른 쪽을 처리하는 중에도 사용 가능
    el.onclick = e => {
      const a = e.target.dataset.a;
      if (!a) return;
      const j = a === 'up' ? i - 1 : a === 'down' ? i + 1 : -1;
      if (j >= 0 && j < pages.length) [pages[i], pages[j]] = [pages[j], pages[i]];
      if (a === 'rotate') { p.rotate = (p.rotate + 90) % 360; p.points = null; p.shape++; }
      if (a === 'corner') return openCorners(p).catch(err => alert('모서리 화면을 열지 못했어요: ' + err.message));
      if (a === 'del') { URL.revokeObjectURL(p.url); pages.splice(i, 1); }
      if (a === 'edit') return openEditor(p);
      draw(); pump();
    };
    box.append(el);
  });
  $('empty').hidden = pages.length > 0;
  const ready = pages.filter(p => p.key === outKey(p, o)).length;
  $('save').disabled = !pages.length || ready !== pages.length;
  $('seq').disabled = !pages.length;
  if (!busy) $('status').textContent = pages.length ? `${ready}/${pages.length}쪽 준비됨` : '';
}

function add(list) {
  for (const file of list) pages.push({ file, rotate: 0, version: 0, shape: 0, points: null });
  draw(); pump();
}
for (const id of ['cam', 'files']) $(id).onchange = e => { add([...e.target.files]); e.target.value = ''; };
for (const id of ['flatten', 'finger', 'mode', 'bright', 'strength']) $(id).onchange = () => { draw(); pump(); };

/* ---------- 지우개 편집 ---------- */
const cv = $('canvas'), g = cv.getContext('2d');
let ed = null;

async function openEditor(p) {
  const bmp = await createImageBitmap(p.base);
  cv.width = bmp.width; cv.height = bmp.height;
  const layer = document.createElement('canvas');
  layer.width = p.mw; layer.height = p.mh;
  ed = { p, bmp, layer, edit: p.edit ? p.edit.slice() : new Uint8Array(p.mw * p.mh), mask: p.mask.slice(), brush: 1 };
  setBrush(1);
  paint();
  $('editor').showModal();
}
function paint() {
  const { bmp, layer, mask, edit } = ed;
  const lg = layer.getContext('2d');
  const d = lg.createImageData(layer.width, layer.height);
  for (let i = 0; i < mask.length; i++) {
    if (edit[i] === 2 || !(mask[i] || edit[i] === 1)) continue;
    d.data.set([230, 30, 40, 130], i * 4);
  }
  lg.putImageData(d, 0, 0);
  g.drawImage(bmp, 0, 0);
  g.drawImage(layer, 0, 0, cv.width, cv.height);
}
function stroke(e) {
  const r = cv.getBoundingClientRect(), { p, edit } = ed;
  const x = (e.clientX - r.left) / r.width * p.mw, y = (e.clientY - r.top) / r.height * p.mh;
  const rad = Number($('size').value) / 2 * p.mw / r.width;
  const dot = (x, y) => {
    for (let j = Math.max(0, Math.floor(y - rad)); j < Math.min(p.mh, y + rad + 1); j++)
      for (let i = Math.max(0, Math.floor(x - rad)); i < Math.min(p.mw, x + rad + 1); i++)
        if ((i - x) ** 2 + (j - y) ** 2 <= rad * rad) edit[j * p.mw + i] = ed.brush;
  };
  const [px, py] = e.type === 'pointermove' && ed.last ? ed.last : [x, y];
  const steps = Math.max(1, Math.ceil(Math.hypot(x - px, y - py) / Math.max(1, rad / 2)));
  for (let s = 1; s <= steps; s++) dot(px + (x - px) * s / steps, py + (y - py) * s / steps);
  ed.last = [x, y];
  paint();
}
cv.onpointerdown = e => { cv.setPointerCapture(e.pointerId); stroke(e); };
cv.onpointermove = e => { if (e.buttons) stroke(e); };
function setBrush(v) {
  ed.brush = v;
  $('bAdd').classList.toggle('on', v === 1);
  $('bKeep').classList.toggle('on', v === 2);
}
$('bAdd').onclick = () => setBrush(1);
$('bKeep').onclick = () => setBrush(2);
$('bReset').onclick = () => { ed.edit.fill(0); paint(); };
$('bCancel').onclick = () => $('editor').close();
$('bApply').onclick = () => {
  ed.p.edit = ed.edit; ed.p.version++;
  $('editor').close(); draw(); pump();
};

/* ---------- 모서리 맞추기 (원본 사진 위에서 8개 점 끌기) ---------- */
const cc = $('cornerCanvas'), cg = cc.getContext('2d');
let co = null;

let walk = -1;                                        // 한 장씩 맞추기 중인 쪽 번호 (-1이면 꺼짐)
const sleep = ms => new Promise(r => setTimeout(r, ms));
async function openCorners(p) {
  if (!p.outline) { pump(); for (let n = 0; n < 200 && !p.outline && p.failed == null; n++) await sleep(300); }
  if (!p.outline) throw new Error('이 쪽은 아직 처리되지 않았어요');
  const bmp = await createImageBitmap(p.file, { imageOrientation: 'from-image' });
  const swap = p.rotate % 180 !== 0;
  const W = swap ? bmp.height : bmp.width, H = swap ? bmp.width : bmp.height;
  const k = 1200 / Math.max(W, H), pad = 60;
  const photo = document.createElement('canvas');
  photo.width = W * k; photo.height = H * k;
  const pg = photo.getContext('2d');
  pg.translate(photo.width / 2, photo.height / 2);
  pg.rotate(p.rotate * Math.PI / 180);
  pg.drawImage(bmp, -bmp.width * k / 2, -bmp.height * k / 2, bmp.width * k, bmp.height * k);
  bmp.close();
  cc.width = photo.width + pad * 2; cc.height = photo.height + pad * 2;
  co = { p, photo, pad, points: p.outline.map(q => q.map(v => Math.max(0, Math.min(1, v)))), drag: -1 };
  drawCorners();
  $('cSeq').hidden = walk < 0;
  $('cTitle').textContent = walk < 0 ? '' : `${walk + 1} / ${pages.length}쪽`;
  $('cPrev').disabled = walk <= 0;
  $('cNext').textContent = walk >= pages.length - 1 ? '마지막 쪽 완료 ✔' : '다음 쪽 ▶';
  if (!$('corners').open) $('corners').showModal();
}
const toCanvas = ([x, y]) => [co.pad + x * co.photo.width, co.pad + y * co.photo.height];
function drawCorners() {
  cg.fillStyle = '#222';
  cg.fillRect(0, 0, cc.width, cc.height);
  cg.drawImage(co.photo, co.pad, co.pad);
  const P = co.points.map(toCanvas);
  cg.beginPath();
  cg.moveTo(...P[0]);
  for (const [a, m, b] of [[0, 1, 2], [2, 3, 4], [4, 5, 6], [6, 7, 0]]) {
    cg.quadraticCurveTo(2 * P[m][0] - (P[a][0] + P[b][0]) / 2, 2 * P[m][1] - (P[a][1] + P[b][1]) / 2, ...P[b]);
  }
  cg.strokeStyle = '#2f7bff'; cg.lineWidth = 5; cg.stroke();
  P.forEach(([x, y], i) => {
    cg.beginPath(); cg.arc(x, y, i % 2 ? 14 : 20, 0, 7);
    cg.fillStyle = i === co.drag ? '#2f7bff' : '#fffc'; cg.fill(); cg.stroke();
  });
}
const pointer = e => {
  const r = cc.getBoundingClientRect();
  return [(e.clientX - r.left) * cc.width / r.width, (e.clientY - r.top) * cc.height / r.height];
};
cc.onpointerdown = e => {
  const [x, y] = pointer(e);
  const d = co.points.map(q => { const [a, b] = toCanvas(q); return Math.hypot(a - x, b - y); });
  const i = d.indexOf(Math.min(...d));
  if (d[i] > 160) return;
  co.drag = i;
  co.last = [x, y];
  e.preventDefault();
  cc.setPointerCapture(e.pointerId);
  drawCorners();
};
cc.onpointermove = e => {
  if (!co || co.drag < 0) return;
  const [x, y] = pointer(e), i = co.drag;
  const dx = (x - co.last[0]) / co.photo.width, dy = (y - co.last[1]) / co.photo.height;
  co.last = [x, y];
  const move = (k, f) => {
    co.points[k][0] = Math.max(0, Math.min(1, co.points[k][0] + dx * f));
    co.points[k][1] = Math.max(0, Math.min(1, co.points[k][1] + dy * f));
  };
  move(i, 1);
  if (i % 2 === 0) { move((i + 1) % 8, .5); move((i + 7) % 8, .5); }  // 모서리를 옮기면 옆 가운데 점도 따라감
  drawCorners();
};
cc.onpointerup = cc.onpointercancel = () => { if (co) { co.drag = -1; drawCorners(); } };
const moved = () => JSON.stringify(co.points) !== JSON.stringify(co.p.outline.map(q => q.map(v => Math.max(0, Math.min(1, v)))));
const closeCorners = points => {
  if (points !== undefined && (points === null || moved() || co.p.points)) { co.p.points = points; co.p.shape++; }
  walk = -1;
  $('corners').close(); draw(); pump();
};
$('cAuto').onclick = () => closeCorners(null);
$('cCancel').onclick = () => closeCorners();
$('cApply').onclick = () => closeCorners(co.points);

/* 한 장씩 이어서 맞추기: 바꾼 쪽만 적용하고 다음 쪽 화면을 바로 연다 (처리는 뒤에서 계속됨) */
async function step(d) {
  if (moved() || co.p.points) { co.p.points = co.points; co.p.shape++; }
  const j = walk + d;
  if (j < 0 || j >= pages.length) return closeCorners();
  walk = j;
  draw(); pump();
  try { await openCorners(pages[j]); }
  catch (err) { alert('모서리 화면을 열지 못했어요: ' + err.message); closeCorners(); }
}
$('cNext').onclick = () => step(1);
$('cPrev').onclick = () => step(-1);
$('seq').onclick = async () => {
  if (!pages.length) return;
  walk = 0;
  try { await openCorners(pages[0]); }
  catch (err) { walk = -1; alert('모서리 화면을 열지 못했어요: ' + err.message); }
};
$('corners').oncancel = () => { walk = -1; };

/* ---------- PDF ---------- */
$('save').onclick = async () => {
  const { jsPDF } = window.jspdf;
  const a4 = $('paper').value === 'a4';
  let pdf;
  for (const p of pages) {
    const w = a4 ? (p.width > p.height ? 297 : 210) : 210;
    const h = a4 ? (p.width > p.height ? 210 : 297) : 210 * p.height / p.width;
    const format = [w, h], dir = w > h ? 'l' : 'p';
    if (!pdf) pdf = new jsPDF({ unit: 'mm', format, orientation: dir });
    else pdf.addPage(format, dir);
    const k = Math.min(w / p.width, h / p.height);
    const iw = p.width * k, ih = p.height * k;
    pdf.addImage(new Uint8Array(await p.out.arrayBuffer()), 'JPEG', (w - iw) / 2, (h - ih) / 2, iw, ih);
  }
  const d = new Date(), z = n => String(n).padStart(2, '0');
  pdf.save(`스캔_${d.getFullYear()}${z(d.getMonth() + 1)}${z(d.getDate())}_${z(d.getHours())}${z(d.getMinutes())}.pdf`);
};

if ('serviceWorker' in navigator) {
  // 새 버전이 설치되면, 올린 사진이 없을 때는 바로 새로고침해 예전 코드가 남지 않게 함
  const had = !!navigator.serviceWorker.controller;
  navigator.serviceWorker.addEventListener('controllerchange', () => {
    if (!had) return;
    if (!pages.length) location.reload();
    else $('status').textContent = '새 버전이 준비됐어요. PDF를 저장한 뒤 새로고침해 주세요.';
  });
  const note = $('offline');
  note.textContent = '오프라인용 파일 저장 중… (약 32MB)';
  navigator.serviceWorker.register('sw.js')
    .then(reg => {
      const w = reg.installing;
      if (w) w.addEventListener('statechange', () => {
        if (w.state === 'redundant' && !reg.active) note.textContent = '오프라인 저장 실패 — 인터넷 연결 후 새로고침해 주세요';
      });
      return navigator.serviceWorker.ready;
    })
    .then(() => {
      note.textContent = '✓ 오프라인 준비 완료';
      navigator.storage?.persist?.();
    })
    .catch(() => { note.textContent = '이 주소에서는 오프라인 저장을 쓸 수 없어요'; });
}
draw();
