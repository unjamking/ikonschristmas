// IKONS Christmas 2026 — ASCII loading screen.
// A conifer types itself out of characters while the cabin loads, under the >IKONS prompt.
// Public API: createLoader(root) -> { progress(p, label), finish() }. Pure helpers asciiTree / asciiLogo are exported for tests.
import './loader.css';

const SEED = 20261225;
const LH = 1.2;          // line-height of every ASCII block (em)
const ADV = 0.7;         // Martian Mono advance width (em); layout also sets widths in `ch`, so fallbacks stay aligned
const FS_MIN = 10, FS_MAX = 17;
const STALL_MS = 12000;

// ------------------------------------------------------------------ pure art

function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * A layered conifer, `rows` lines tall (star + branches + trunk + ground), same output for the same (rows, seed).
 * Glyphs: `*` star (row 0) and lights, `/` `\` branch edges, `^ ' .` needles, `o` ornaments, `|` trunk, `\___/` pot, `~ .` snow.
 * @returns {string[]} equal-length lines
 */
export function asciiTree(rows = 28, seed = SEED) {
  rows = Math.max(12, Math.min(40, rows | 0));
  const rnd = mulberry32(seed);
  const trunkRows = rows >= 22 ? 2 : 1;
  const B = rows - trunkRows - 2;                       // branch rows (minus star and ground)
  const T = Math.max(3, Math.round(B / 6));             // tiers
  const d = Math.max(1, Math.round((B - Math.round(rows * 0.56)) / (T - 1)) - 1); // step-back between tiers
  const wts = Array.from({ length: T }, (_, i) => i + 2.5);
  const sum = wts.reduce((a, b) => a + b, 0);
  const hs = wts.map((w) => Math.max(2, Math.round((w / sum) * B)));
  for (let diff = B - hs.reduce((a, b) => a + b, 0), i = T - 1; diff !== 0; i = (i - 1 + T) % T) {
    hs[i] += Math.sign(diff); diff -= Math.sign(diff);
  }
  const body = [];
  let e = 0;
  hs.forEach((h, tier) => {
    const s = tier === 0 ? 1 : Math.max(1, e - d);
    for (let r = 0; r < h; r++) body.push({ k: s + r, tier, bottom: r === h - 1 });
    e = s + h - 1;
  });
  const W = e, width = 2 * W + 1, c = W;
  const blank = () => Array(width).fill(' ');
  const out = [];
  const star = blank(); star[c] = '*'; out.push(star);
  const deco = [];
  body.forEach(({ k, tier, bottom }, i) => {
    const y = i + 1, row = blank();
    row[c - k] = '/'; row[c + k] = '\\';
    for (let x = c - k + 1; x < c + k; x++) {
      const edge = Math.min(x - (c - k), c + k - x), u = rnd();
      let ch = ' ';
      if (bottom) ch = u < 0.46 ? "'" : u < 0.62 ? '^' : u < 0.7 ? '.' : ' ';
      else if (edge === 1) ch = u < 0.42 ? '^' : u < 0.5 ? "'" : ' ';
      else ch = u < 0.1 ? '.' : u < 0.2 ? "'" : u < 0.24 ? '^' : ' ';
      row[x] = ch;
    }
    if (!bottom) {
      for (let t = Math.max(1, Math.round(k / 2.2)); t > 0; t--) {
        const x = c - k + 1 + Math.floor(rnd() * (2 * k - 1)), roll = rnd(), kind = rnd();
        if (roll > 0.62 || deco.some((p) => Math.abs(p.x - x) + Math.abs(p.y - y) * 2 < 5)) continue;
        row[x] = kind < 0.5 ? 'o' : '*';
        deco.push({ x, y });
      }
    }
    if (tier === 0 && k === 1) row[c] = '^';
    out.push(row);
  });
  for (let t = 0; t < trunkRows; t++) { const row = blank(); row[c - 1] = '|'; row[c + 1] = '|'; out.push(row); }
  const g = blank();
  for (let x = 0; x < width; x++) {
    const dd = Math.abs(x - c);
    g[x] = dd <= 1 ? '_' : dd === 2 ? (x < c ? '\\' : '/') : dd <= W - 2 ? '~' : dd === W ? '.' : ' ';
  }
  out.push(g);
  return out.map((l) => l.join(''));
}

// The >IKONS mark, hand-set: the prompt chevron stands above-left of the I, as in ikons-logo.png.
const LOGOS = {
  lg: String.raw`
\
 \
  \
  /
 /
/  |    |  /    ____    |\    |    _____
   |    | /    /    \   | \   |   /
   |    |<    |      |  |  \  |   \____
   |    | \   |      |  |   \ |        \
   |    |  \   \____/   |    \|   _____/`,
  sm: String.raw`
\
 \
  >
 /
/  |  | /   ___   |\   |   ___
   |  |/   /   \  | \  |  (
   |  |\   |   |  |  \ |   ` + '`' + String.raw`--.
   |  | \  \___/  |   \|   ___)`,
};

/** @param {'lg'|'sm'} size  @returns {string[]} */
export function asciiLogo(size = 'lg') {
  return (LOGOS[size] || LOGOS.lg).slice(1).split('\n');
}

// ------------------------------------------------------------------ helpers

const PHRASES = {
  tree: 'raising the tree', cabin: 'building the cabin', ornaments: 'unpacking ornaments', wishes: 'gathering wishes',
  lights: 'stringing the lights', fire: 'lighting the fire', snow: 'shaking out the snow', textures: 'sanding the logs',
  fonts: 'warming up', scene: 'setting the scene', ready: 'opening the door',
};
const READY_TEXT = 'ready — come in, it’s warm';
const esc = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const hash = (x, y) => ((x * 73856093) ^ (y * 19349663)) >>> 0;

function phrase(label) {
  if (label == null || label === '') return null;
  const s = String(label).toLowerCase().replace(/[^a-z0-9 '’-]/g, '').trim().slice(0, 32);
  return PHRASES[s] || s || null;
}

// Classify every non-space cell of the tree for colour and behaviour.
function treeModel(lines) {
  const h = lines.length, w = lines[0].length, c = (w - 1) >> 1;
  const rows = lines.map((line, y) => {
    const cells = [];
    for (let x = 0; x < w; x++) {
      const ch = line[x];
      if (ch === ' ') continue;
      let k, tw = null;
      if (y === 0) k = 's';
      else if (y === h - 1) k = Math.abs(x - c) <= 2 ? 't' : 'g';
      else if (ch === '|') k = 't';
      else if (ch === '/' || ch === '\\') k = 'e';
      else if (ch === '*') k = 'l';
      else if (ch === 'o') k = 'o' + (1 + (hash(x, y) % 3));
      else k = 'n';
      if ((k === 'l' || k[0] === 'o') && hash(y, x) % 5 < 2) {
        const r = hash(x + 11, y + 5);
        tw = `--d:-${((r % 400) / 100).toFixed(2)}s;--t:${(2.6 + ((r >> 9) % 18) / 10).toFixed(1)}s`;
      }
      cells.push({ x, ch, k, tw });
    }
    return cells;
  });
  // reveal order: ground first, then trunk, then branches upward; the star is the very last glyph
  const start = new Array(h);
  let n = 0;
  for (let y = h - 1; y >= 0; y--) { start[y] = n; n += rows[y].length; }
  return { lines, rows, start, total: n, w, h };
}

// ------------------------------------------------------------------ loader

export function createLoader(root) {
  if (!root) { root = document.createElement('div'); root.id = 'loader'; document.body.prepend(root); }
  const mq = (q) => typeof matchMedia === 'function' && matchMedia(q).matches;
  const reduced = () => mq('(prefers-reduced-motion: reduce)');

  // a11y: one polite status region. All art is aria-hidden; the region only ever holds a short sentence,
  // updated at most at 25% steps, then "Ready".
  root.classList.add('ikl');
  root.setAttribute('role', 'status');
  root.setAttribute('aria-live', 'polite');
  root.setAttribute('aria-atomic', 'true');
  root.removeAttribute('hidden');
  root.innerHTML = `
    <div class="ikl-bg"></div>
    <div class="ikl-stage" aria-hidden="true">
      <pre class="ikl-tree"></pre>
      <div class="ikl-brand">
        <pre class="ikl-logo"></pre>
        <p class="ikl-line ikl-status"><span class="ikl-prompt">&gt;</span> <span class="ikl-text"></span><span class="ikl-cursor"></span></p>
        <p class="ikl-line ikl-stall"><span class="ikl-prompt">&gt;</span> still loading — slow connection?</p>
      </div>
    </div>
    <p class="ikl-sr"></p>`;
  const $ = (s) => root.querySelector(s);
  const bg = $('.ikl-bg'), stage = $('.ikl-stage'), treeEl = $('.ikl-tree'), logoEl = $('.ikl-logo');
  const textEl = $('.ikl-text'), stallEl = $('.ikl-stall'), srEl = $('.ikl-sr');

  let target = 0, shown = 0, label = null, ready = false, done = false, finishing = null;
  let model = null, rowEls = [], rowCount = [], glint = -1, lit = false, layoutKey = '';
  let raf = 0, lastT = 0, lastDraw = 0, ff = null, onFull = null, statusKey = '';
  let announced = 0, stallShown = false, stallTold = false, stallTimer = 0, resizeTimer = 0;
  const treeCache = new Map();
  const timers = new Set();
  const later = (fn, ms) => { const id = setTimeout(() => { timers.delete(id); fn(); }, ms); timers.add(id); return id; };

  const say = (msg) => { srEl.textContent = msg; };
  later(() => { if (!announced && !done) say('Loading the IKONS Christmas cabin…'); }, 500);

  // -------------------------------------------------- layout: pick rows / logo / arrangement / font size
  function fit() {
    const vw = root.clientWidth || innerWidth, vh = root.clientHeight || innerHeight;
    const aw = vw - 2 * Math.max(12, vw * 0.04), ah = vh - 2 * Math.max(16, vh * 0.06);
    const side = vw / vh > 1.2 && vw >= 560;
    let best = null;
    for (const size of ['lg', 'sm']) {
      const logo = asciiLogo(size), lw = Math.max(...logo.map((l) => l.length), 35), brand = logo.length + 3;
      for (let rows = 30; rows >= 14; rows -= 2) {
        const tw = tree(rows)[0].length;
        const cols = side ? tw + 6 + lw : Math.max(tw, lw);
        const lines = side ? Math.max(rows, brand) : rows + 2 + brand;
        const fs = Math.min(FS_MAX, ah / (lines * LH), aw / (cols * ADV));
        const cand = { size, rows, side, fs: Math.max(FS_MIN, Math.floor(fs * 2) / 2) };
        if (fs >= 11) return cand;
        if (fs >= FS_MIN && (!best || fs > best.raw)) best = { ...cand, raw: fs };
      }
    }
    return best || { size: 'sm', rows: 14, side, fs: FS_MIN };
  }
  const tree = (rows) => { if (!treeCache.has(rows)) treeCache.set(rows, asciiTree(rows, SEED)); return treeCache.get(rows); };

  function layout() {
    const f = fit(), key = `${f.size}|${f.rows}|${f.side}|${f.fs}`;
    if (key === layoutKey) return;
    layoutKey = key;
    stage.dataset.layout = f.side ? 'side' : 'stack';
    stage.style.fontSize = f.fs + 'px';
    const logo = asciiLogo(f.size);
    logoEl.textContent = logo.join('\n');
    logoEl.style.width = Math.max(...logo.map((l) => l.length)) + 'ch';
    model = treeModel(tree(f.rows));
    treeEl.style.width = model.w + 'ch';
    treeEl.textContent = '';
    rowEls = model.lines.map(() => treeEl.appendChild(document.createElement('div')));
    rowEls.forEach((el) => (el.className = 'ikl-row'));
    rowCount = model.lines.map(() => -1);
    glint = -1;
    draw(true);
  }

  // -------------------------------------------------- drawing
  function rowHTML(y, count, glintIdx) {
    let html = '', run = '', cls = null, x0 = 0;
    const flush = () => {
      if (run) html += cls ? `<span class="ikl-${cls}">${esc(run)}</span>` : run;
      run = '';
    };
    const cells = model.rows[y];
    for (let i = 0; i < count; i++) {
      const c = cells[i];
      const gap = c.x - x0;
      if (gap > 0) { if (cls !== null) { flush(); cls = null; } run += ' '.repeat(gap); }
      const k = i === glintIdx ? 'new' : c.k;
      if (c.tw && k !== 'new') { flush(); cls = null; html += `<span class="ikl-${k} ikl-tw" style="${c.tw}">${esc(c.ch)}</span>`; }
      else { if (k !== cls) { flush(); cls = k; } run += c.ch; }
      x0 = c.x + 1;
    }
    flush();
    return html || ' ';
  }

  function draw(force) {
    if (!model) return;
    const total = model.total, rm = reduced();
    // every row is an equal share of progress, so the tree visibly grows in height at a steady pace
    const pos = Math.min(model.h, shown * model.h + 1e-6), yb = model.h - 1 - Math.floor(pos);
    let n = yb < 0 ? total : model.start[yb] + Math.floor((pos % 1) * model.rows[yb].length);
    if (rm) { // whole rows only
      let m = 0;
      for (let y = model.h - 1; y >= 0; y--) { if (model.start[y] + model.rows[y].length <= n) m = model.start[y] + model.rows[y].length; else break; }
      n = m;
    }
    const g = !rm && n > 0 && n < total ? n - 1 : -1;
    for (let y = 0; y < model.h; y++) {
      const cnt = Math.max(0, Math.min(model.rows[y].length, n - model.start[y]));
      const gi = g >= model.start[y] && g < model.start[y] + model.rows[y].length ? g - model.start[y] : -1;
      const hadGlint = glint >= model.start[y] && glint < model.start[y] + model.rows[y].length;
      if (force || cnt !== rowCount[y] || gi >= 0 || hadGlint) {
        rowEls[y].innerHTML = rowHTML(y, cnt, gi);
        rowCount[y] = cnt;
      }
    }
    glint = g;
    if (n >= total && !lit) { lit = true; stage.classList.add('is-lit'); }
    status();
  }

  function status() {
    const pct = Math.min(100, Math.floor(shown * 100 + 1e-6));
    const text = lit && finishing ? READY_TEXT : `${phrase(label) || 'gathering firewood'}… ${pct}%`;
    if (text !== statusKey) { statusKey = text; textEl.textContent = text; }
  }

  // -------------------------------------------------- animation loop (~30 fps, only while catching up)
  function kick() { if (!raf && !done && ready) { lastT = performance.now(); raf = requestAnimationFrame(tick); } }
  function tick(now) {
    raf = 0;
    if (done) return;
    const dt = Math.min(0.1, Math.max(0, (now - lastT) / 1000));
    lastT = now;
    if (ff) shown = Math.max(shown, ff.from + (1 - ff.from) * Math.min(1, (now - ff.t0) / ff.dur));
    else if (shown < target) shown = Math.min(target, shown + Math.max(0.05 * dt, (target - shown) * (1 - Math.exp(-2.4 * dt))));
    const caughtUp = ff ? shown >= 1 : shown >= target;
    if (caughtUp || now - lastDraw >= 33) { draw(false); lastDraw = now; }
    if (!caughtUp) raf = requestAnimationFrame(tick);
    else if (shown >= 1 && onFull) { const f = onFull; onFull = null; f(); }
  }

  // -------------------------------------------------- stall hint
  function armStall() {
    clearTimeout(stallTimer); timers.delete(stallTimer);
    if (stallShown) { stallShown = false; stallEl.classList.remove('is-on'); }
    if (done || finishing) return;
    stallTimer = later(() => {
      stallShown = true; stallEl.classList.add('is-on');
      if (!stallTold) { stallTold = true; say('Still loading. The connection seems slow.'); }
    }, STALL_MS);
  }
  armStall();

  // -------------------------------------------------- start once the mono face is in (no reflow when it swaps)
  const fontReady = (async () => {
    try {
      if (document.fonts && document.fonts.load) {
        await Promise.race([document.fonts.load(`400 16px "Martian Mono Variable"`, '>IKONS/\\*'), wait(700)]);
      }
    } catch { /* fall back to ui-monospace; widths are in ch so the layout still holds */ }
    if (done) return;
    ready = true;
    layout();
    stage.classList.add('is-in');
    if (!reduced() && stage.animate) stage.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 420, easing: 'ease-out' });
    kick();
  })();

  let exiting = false;
  const onResize = () => { clearTimeout(resizeTimer); timers.delete(resizeTimer); resizeTimer = later(() => { if (ready && !done && !exiting) layout(); }, 120); };
  addEventListener('resize', onResize);

  // -------------------------------------------------- exit
  function particles() {
    const fs = parseFloat(stage.style.fontSize) || 14;
    const tr = treeEl.getBoundingClientRect();
    const cw = tr.width / model.w || fs * ADV;
    const rr = root.getBoundingClientRect();
    const colorOf = new Map();
    const probe = (cls) => {
      if (!colorOf.has(cls)) {
        const s = document.createElement('span'); s.className = cls; s.style.animation = 'none'; treeEl.appendChild(s);
        colorOf.set(cls, getComputedStyle(s).color); s.remove();
      }
      return colorOf.get(cls);
    };
    const ps = [];
    model.rows.forEach((cells, y) => {
      const top = rowEls[y].getBoundingClientRect().top - rr.top;
      for (const c of cells) {
        const star = c.k === 's';  // drawn at its lit scale (1.5x, centred) so the hand-off is seamless
        ps.push({ x: tr.left - rr.left + c.x * cw - (star ? cw / 4 : 0), y: top + fs + (star ? fs * 0.2 : 0), ch: c.ch, col: probe('ikl-' + c.k), star, size: star ? fs * 1.5 : 0 });
      }
    });
    const lr = logoEl.getBoundingClientRect(), logoCol = getComputedStyle(logoEl).color;
    logoEl.textContent.split('\n').forEach((line, i) => {
      for (let x = 0; x < line.length; x++) if (line[x] !== ' ') ps.push({ x: lr.left - rr.left + x * cw, y: lr.top - rr.top + i * fs * LH + fs, ch: line[x], col: logoCol });
    });
    const st = textEl.parentElement, sr = st.getBoundingClientRect(), sfs = parseFloat(getComputedStyle(st).fontSize);
    const scw = cw * (sfs / fs), stCol = getComputedStyle(textEl).color, prCol = getComputedStyle($('.ikl-prompt')).color;
    ('> ' + textEl.textContent).split('').forEach((ch, x) => {
      if (ch !== ' ') ps.push({ x: sr.left - rr.left + x * scw, y: sr.top - rr.top + (sr.height - sfs * LH) / 2 + sfs, ch, col: x ? stCol : prCol, size: sfs });
    });
    return ps;
  }

  async function exit() {
    exiting = true;
    root.classList.add('is-leaving');
    const rm = reduced();
    const canAnimate = !rm && !document.hidden && root.animate;
    if (!canAnimate) {
      if (root.animate && !document.hidden) await root.animate([{ opacity: 1 }, { opacity: 0 }], { duration: 300, easing: 'linear', fill: 'forwards' }).finished.catch(() => {});
      return;
    }
    const ps = particles();
    const fs = parseFloat(stage.style.fontSize) || 14;
    const family = getComputedStyle(treeEl).fontFamily;
    const ember = getComputedStyle(root).getPropertyValue('--ikl-ember-c').trim() || '#f28e42';
    const cv = document.createElement('canvas');
    cv.className = 'ikl-fx';
    cv.setAttribute('aria-hidden', 'true');
    const dpr = Math.min(2, devicePixelRatio || 1), W = root.clientWidth, H = root.clientHeight;
    cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
    root.appendChild(cv);
    const ctx = cv.getContext('2d');
    if (!ctx) { cv.remove(); return; }
    ctx.scale(dpr, dpr);
    ctx.textBaseline = 'alphabetic';
    let minY = Infinity, maxY = -Infinity;
    for (const p of ps) { minY = Math.min(minY, p.y); maxY = Math.max(maxY, p.y); }
    const rnd = mulberry32(SEED + 7);
    for (const p of ps) {
      const fromBottom = (maxY - p.y) / Math.max(1, maxY - minY);        // heat rises: the base lets go first
      p.delay = p.star ? 430 : fromBottom * 300 + rnd() * 120;
      p.life = p.star ? 700 : 520 + rnd() * 220;
      p.rise = (p.star ? 1.6 : 0.6 + rnd() * 1.1) * fs * 6;
      p.drift = (rnd() - 0.5) * fs * 2.4;
      p.wob = rnd() * fs * 0.6; p.ph = rnd() * 6.28; p.fq = 1 + rnd() * 1.5;
    }
    const font = (s) => `400 ${s}px ${family}`;
    const fade = bg.animate([{ opacity: 1 }, { opacity: 0 }], { duration: 820, delay: 180, easing: 'cubic-bezier(0.22, 1, 0.36, 1)', fill: 'forwards' });
    const t0 = performance.now();
    const end = Math.max(...ps.map((p) => p.delay + p.life), 1000);
    const frame = (now) => {
      const t = now - t0;
      ctx.clearRect(0, 0, W, H);
      for (const p of ps) {
        const u = Math.min(1, Math.max(0, (t - p.delay) / p.life));
        if (u >= 1) continue;
        const e = u * u;                                                    // buoyant: slow lift, then away
        const x = p.x + p.drift * u + Math.sin(u * 6.28 * p.fq + p.ph) * p.wob * u;
        const y = p.y - p.rise * e;
        const burnt = !p.star && u > 0.45;
        ctx.globalAlpha = u < 0.2 ? 1 : Math.pow(1 - (u - 0.2) / 0.8, 1.4);
        ctx.font = font(p.size || fs);
        ctx.fillStyle = '#f3eee6';
        ctx.fillStyle = burnt ? ember : p.col;
        if (p.star) { ctx.shadowColor = ctx.fillStyle; ctx.shadowBlur = fs * 1.2; }
        ctx.fillText(burnt ? '·' : p.ch, x, y);
        if (p.star) ctx.shadowBlur = 0;
      }
      if (t < end) raf = requestAnimationFrame(frame);
    };
    frame(t0);                // first frame drawn before the DOM text disappears: no flicker
    stage.style.visibility = 'hidden';
    raf = requestAnimationFrame(frame);
    await wait(end + 30);
    cancelAnimationFrame(raf); raf = 0;
    cv.remove();
  }

  function teardown() {
    done = true;
    cancelAnimationFrame(raf); raf = 0;
    for (const id of timers) clearTimeout(id);
    timers.clear();
    removeEventListener('resize', onResize);
    root.hidden = true;                         // out of the a11y tree and the layout
    root.setAttribute('aria-hidden', 'true');
    root.classList.remove('is-leaving');
    stage.textContent = '';
    bg.remove();
  }

  return {
    progress(p, lbl) {
      if (done || finishing) return;
      const v = Math.min(1, Math.max(0, Number(p) || 0));
      if (lbl != null && lbl !== '') label = lbl;
      if (v > target) {
        target = v;
        armStall();
        const step = Math.floor(v * 4) / 4;
        if (step > announced && step < 1) { announced = step; say(`Loading, ${Math.round(step * 100)} percent`); }
      }
      if (ready) { status(); kick(); }
    },
    finish() {
      if (finishing) return finishing;
      finishing = (async () => {
        target = 1;
        clearTimeout(stallTimer); timers.delete(stallTimer);
        stallEl.classList.remove('is-on');
        await fontReady;
        if (done) return;
        // fast-forward the build to 100% in at most 600 ms
        await new Promise((res) => {
          if (shown >= 1) return res();
          onFull = res;
          ff = { from: shown, t0: performance.now(), dur: Math.max(120, Math.min(600, (1 - shown) * 900)) };
          if (reduced()) ff.dur = Math.min(ff.dur, 300);
          later(() => { if (onFull) { shown = 1; draw(false); const f = onFull; onFull = null; f(); } }, 900); // hidden tab / starved rAF
          kick();
        });
        shown = 1; draw(false);
        status();
        say('Ready');
        root.style.pointerEvents = 'none';     // the cabin is usable while the curtain lifts
        await wait(reduced() ? 200 : 520);     // let the star catch
        await Promise.race([exit(), wait(1600)]);
        teardown();
      })();
      return finishing;
    },
  };
}
