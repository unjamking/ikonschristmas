// IKONS Christmas 2026 — 2D interface layer: masthead, countdown, "Hang a wish" tag,
// wish composer (native <dialog>), confirmation line and the finale card.
// The 3D scene is the hero; everything here stays quiet until invoked.
import './ui.css';

const MAX_CHARS = 280;
const LOGO_SRC = '/ikons-logo.png';
const LIMIT_STEPS = [40, 20, 10, 0]; // remaining-character thresholds announced to screen readers

// Human names for ornament families, in shelf order.
const FAMILY_NAMES = {
  house: 'Cabin', pinecone: 'Pine cone', star: 'Star', snowflake: 'Snowflake', bell: 'Bell',
  heart: 'Heart', moon: 'Moon', gift: 'Gift', lantern: 'Lantern', bird: 'Bird', ball: 'Ball',
  fluted: 'Fluted ball', gem: 'Cut gem', twist: 'Spiral', onion: 'Onion dome', drop: 'Teardrop',
  icicle: 'Icicle', ikons: 'IKONS medallion',
};
const FAMILY_ORDER = Object.keys(FAMILY_NAMES);

/* ------------------------------------------------------------------ pure helpers (tested in node) */

/** Split a remaining duration into display units. Rounds *up* to the whole second so the
 *  display reads 00:00:00 exactly when the target is reached. Past / invalid → done. */
export function splitCountdown(ms) {
  const total = Number.isFinite(ms) && ms > 0 ? Math.ceil(ms / 1000) : 0;
  return {
    days: Math.floor(total / 86400),
    hours: Math.floor(total / 3600) % 24,
    minutes: Math.floor(total / 60) % 60,
    seconds: total % 60,
    total,           // whole seconds remaining
    done: total === 0,
  };
}

const plural = (n, one, many) => `${n} ${n === 1 ? one : many}`;

/** "214 wishes on the tree" · "1 wish on the tree" · 0 → "Be the first to hang a wish". */
export function wishCountLabel(n) {
  const k = Math.max(0, Math.floor(Number(n) || 0));
  if (k === 0) return 'Be the first to hang a wish';
  return `${k.toLocaleString('en-US')} ${k === 1 ? 'wish' : 'wishes'} on the tree`;
}

/** Screen-reader sentence, minute resolution: "13 days, 4 hours, 2 minutes until Christmas". */
export function countdownLabel(parts, { eve = false } = {}) {
  if (parts.done) return 'It’s Christmas.';
  const bits = [];
  if (parts.days) bits.push(plural(parts.days, 'day', 'days'));
  if (parts.hours) bits.push(plural(parts.hours, 'hour', 'hours'));
  if (parts.minutes) bits.push(plural(parts.minutes, 'minute', 'minutes'));
  const body = bits.length ? `${bits.join(', ')} until Christmas.` : 'Less than a minute until Christmas.';
  return eve ? `It’s Christmas Eve. ${body}` : body;
}

/** Group variants by family, families in FAMILY_ORDER (unknown ones appended). */
export function groupVariants(variants = []) {
  const map = new Map();
  for (const v of variants) {
    if (!v || !v.name) continue;
    const family = v.family || v.name.split('_')[0];
    if (!map.has(family)) {
      map.set(family, {
        family,
        label: FAMILY_NAMES[family] || family.charAt(0).toUpperCase() + family.slice(1).replace(/[_-]+/g, ' '),
        variants: [],
      });
    }
    const colour = v.name.startsWith(family + '_') ? v.name.slice(family.length + 1) : v.name;
    map.get(family).variants.push({ name: v.name, colour });
  }
  const rank = (f) => { const i = FAMILY_ORDER.indexOf(f); return i < 0 ? FAMILY_ORDER.length : i; };
  return [...map.values()].sort((a, b) => rank(a.family) - rank(b.family));
}

/* ------------------------------------------------------------------ DOM helpers */

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === 'class') node.className = v;
    else if (k === 'text') node.textContent = v;
    else node.setAttribute(k, v === true ? '' : v);
  }
  for (const c of children) if (c != null) node.append(c);
  return node;
}

const capitalise = (s) => s.charAt(0).toUpperCase() + s.slice(1);

function svg(markup) {
  const t = document.createElement('template');
  t.innerHTML = markup.trim();
  return t.content.firstElementChild;
}

// Gold thread looping up out of the tag's punched hole (hole sits at the SVG's bottom-centre-left).
const TAG_THREAD = `<svg class="ik-tag-thread" viewBox="0 0 48 66" aria-hidden="true" focusable="false">
  <path d="M24 65 C 22 52, 10 47, 9 33 C 8 18, 22 8, 31 13 C 40 18, 36 33, 26 37"/>
  <path d="M24 65 C 27 55, 33 49, 32 41"/></svg>`;
// Loop of thread above the composer card's hole.
const CARD_THREAD = `<svg class="ik-card-thread" viewBox="0 0 80 64" aria-hidden="true" focusable="false">
  <path d="M40 63 C 37 48, 22 42, 22 26 C 22 10, 34 3, 40 3 C 46 3, 58 10, 58 26 C 58 42, 43 48, 40 63"/></svg>`;
const CLOSE_ICON = `<svg viewBox="0 0 24 24" width="22" height="22" aria-hidden="true" focusable="false">
  <path d="M6 6 L18 18 M18 6 L6 18" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg>`;

/* ------------------------------------------------------------------ createUI */

export function createUI(root, {
  variants = [], thumb = () => '', capacity = Infinity, count = 0, target, onSubmit, onPreview,
  mine = [], onShowMine, onCloseMine,
} = {}) {
  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  const targetMs = target instanceof Date ? target.getTime() : Number(target);
  const families = groupVariants(variants);
  const byName = new Map();
  for (const f of families) for (const v of f.variants) byName.set(v.name, { ...v, fam: f });
  const preview = (name) => { try { onPreview?.(name); } catch (e) { console.error(e); } };

  let wishes = Math.max(0, Number(count) || 0);
  let selected = null;     // variant name
  let busy = false;
  let closing = false;
  let settled = true;      // composer close cleanup done
  let opener = null;
  let statusTimer = 0;

  root.classList.add('ik-ui');
  const frag = document.createDocumentFragment();

  /* ---------- masthead */
  const masthead = el('header', { class: 'ik-masthead ik-fade' },
    el('h1', { class: 'ik-brand' },
      el('img', { class: 'ik-brand-logo', src: LOGO_SRC, alt: 'IKONS', width: 190, height: 90, decoding: 'async' }),
      el('span', { class: 'ik-brand-rule', 'aria-hidden': 'true' }),
      el('span', { class: 'ik-brand-year', text: 'Christmas 2026' })));

  /* ---------- countdown */
  const UNITS = [['days', 'day', 'days'], ['hours', 'hour', 'hours'], ['minutes', 'minute', 'minutes'], ['seconds', 'second', 'seconds']];
  const unitEls = {};
  const clock = el('div', { class: 'ik-cd-clock', 'aria-hidden': 'true' });
  for (const [key] of UNITS) {
    const num = el('span', { class: 'ik-cd-num' });
    const lab = el('span', { class: 'ik-cd-lab' });
    const unit = el('span', { class: 'ik-cd-unit', 'data-unit': key }, num, lab);
    unitEls[key] = { unit, num, lab, digits: [], value: null };
    clock.append(unit);
  }
  const cdLive = el('p', { class: 'visually-hidden', 'aria-live': 'polite', 'aria-atomic': 'true' });
  const countdown = el('section', { class: 'ik-countdown ik-fade', 'aria-labelledby': 'ik-cd-heading' },
    el('h2', { id: 'ik-cd-heading', class: 'visually-hidden', text: 'Countdown to Christmas' }),
    el('p', { class: 'ik-cd-eve', 'aria-hidden': 'true', text: 'It’s Christmas Eve' }),
    clock,
    el('p', { class: 'ik-cd-caption', 'aria-hidden': 'true', text: 'until Christmas' }),
    cdLive);

  /* ---------- hang a wish */
  const tagBtn = el('button', { class: 'ik-tag', type: 'button', 'aria-haspopup': 'dialog' },
    svg(TAG_THREAD),
    el('span', { class: 'ik-tag-paper' }, el('span', { class: 'ik-tag-text', text: 'Hang a wish' })));
  const countEl = el('p', { class: 'ik-count' });
  const statusEl = el('p', { class: 'ik-status', role: 'status' });
  const mineBtn = el('button', { class: 'ik-mine', type: 'button', hidden: true });
  const hang = el('div', { class: 'ik-hang ik-fade' }, tagBtn, countEl, mineBtn, statusEl);

  /* ---------- reading your own wishes (text kept in this browser only) */
  const readerText = el('p', { class: 'ik-reader-text' });
  const readerMeta = el('p', { class: 'ik-reader-meta' });
  const prevBtn = el('button', { class: 'ik-reader-nav', type: 'button', text: 'Previous' });
  const nextBtn = el('button', { class: 'ik-reader-nav', type: 'button', text: 'Next' });
  const readerClose = el('button', { class: 'ik-close', type: 'button', 'aria-label': 'Close your wish' });
  readerClose.innerHTML = CLOSE_ICON;
  const readerTitle = el('h2', { id: 'ik-reader-title', class: 'ik-reader-title', tabindex: '-1', text: 'Your wish' });
  const reader = el('section', { class: 'ik-reader', 'aria-labelledby': 'ik-reader-title', hidden: true },
    el('div', { class: 'ik-reader-paper' }, readerClose, readerTitle, readerText, readerMeta,
      el('div', { class: 'ik-reader-navs' }, prevBtn, nextBtn)));

  /* ---------- composer */
  const ta = el('textarea', {
    id: 'ik-wish-text', name: 'wish', class: 'ik-wish-text', rows: 3, maxlength: MAX_CHARS, autofocus: true,
    placeholder: 'For my sister to come home for Christmas…', 'aria-describedby': 'ik-wish-privacy ik-wish-limit',
    autocomplete: 'off', spellcheck: 'true',
  });
  const counter = el('span', { class: 'ik-counter', 'aria-hidden': 'true' });
  const counterLive = el('p', { class: 'visually-hidden', 'aria-live': 'polite' });

  const shelf = el('div', { class: 'ik-shelf' });
  for (const f of families) {
    const first = f.variants[0].name;
    const img = el('img', {
      src: thumb(first), alt: f.label, width: 48, height: 48, loading: 'lazy', decoding: 'async', draggable: 'false',
    });
    const item = el('label', { class: 'ik-orn' },
      el('input', { type: 'radio', name: 'ik-family', value: f.family }),
      img,
      el('span', { class: 'ik-orn-fallback', 'aria-hidden': 'true', text: f.label }));
    img.addEventListener('error', () => item.classList.add('no-thumb'), { once: true });
    shelf.append(item);
  }

  const previewImg = el('img', { class: 'ik-preview-img', alt: '', width: 80, height: 80, decoding: 'async' });
  previewImg.addEventListener('error', () => previewImg.classList.add('is-missing'));
  previewImg.addEventListener('load', () => previewImg.classList.remove('is-missing'));
  const chosenFamily = el('span', { class: 'ik-chosen-family' });
  const chosenColour = el('span', { class: 'ik-chosen-colour' });
  const colourList = el('div', { class: 'ik-colour-list' });
  const colours = el('fieldset', { class: 'ik-colours' }, el('legend', { text: 'Colour' }), colourList);

  const errorEl = el('p', { class: 'ik-error', role: 'alert' });
  const submitBtn = el('button', { class: 'ik-submit', type: 'submit', disabled: true, text: 'Hang it on the tree' });
  const hint = el('p', { class: 'ik-submit-hint', text: 'Write a wish to hang it.' });
  const closeBtn = el('button', { class: 'ik-close', type: 'button', 'aria-label': 'Close' });
  closeBtn.innerHTML = CLOSE_ICON;

  const form = el('form', { class: 'ik-form', novalidate: true },
    el('h2', { id: 'ik-wish-title', class: 'ik-wish-title', text: 'A wish for the tree' }),
    el('div', { class: 'ik-field' },
      el('div', { class: 'ik-field-head' },
        el('label', { for: 'ik-wish-text', text: 'Your wish' }),
        counter),
      el('div', { class: 'ik-lines' }, ta),
      el('p', { id: 'ik-wish-limit', class: 'visually-hidden', text: `Up to ${MAX_CHARS} characters.` }),
      counterLive),
    el('p', { id: 'ik-wish-privacy', class: 'ik-privacy',
      text: 'Only the IKONS team will read your wish, and you, on this device. On the tree it shows only as an ornament.' }),
    families.length ? el('fieldset', { class: 'ik-families' }, el('legend', { text: 'Choose an ornament' }), shelf) : null,
    families.length ? el('div', { class: 'ik-chosen' },
      el('div', { class: 'ik-preview', 'aria-hidden': 'true' }, previewImg),
      el('div', { class: 'ik-chosen-body' },
        el('p', { class: 'ik-chosen-name', 'aria-hidden': 'true' }, chosenFamily, chosenColour),
        colours)) : null,
    errorEl,
    el('div', { class: 'ik-actions' }, hint, submitBtn));

  const paper = el('div', { class: 'ik-paper' }, closeBtn, form);
  const card = el('div', { class: 'ik-card' }, svg(CARD_THREAD), paper);
  const dlg = el('dialog', { class: 'ik-dialog', 'aria-labelledby': 'ik-wish-title' }, card);

  /* ---------- finale */
  const finaleTitle = el('h2', { id: 'ik-finale-title', class: 'ik-finale-title', tabindex: '-1', text: 'Merry Christmas' });
  const finale = el('section', { class: 'ik-finale', 'aria-labelledby': 'ik-finale-title', hidden: true },
    el('div', { class: 'ik-finale-card' },
      finaleTitle,
      el('img', { class: 'ik-finale-logo', src: LOGO_SRC, alt: 'IKONS', width: 190, height: 90, decoding: 'async' }),
      el('p', { class: 'ik-finale-line', text: 'Every wish on this tree took flight tonight.' })));

  const main = el('main', { class: 'ik-main' }, countdown, hang, reader, finale, dlg);
  frag.append(masthead, main);

  /* ================================================================ count */
  function renderCount() {
    const full = Number.isFinite(capacity) && wishes >= capacity;
    countEl.textContent = full
      ? `Every branch is full: ${wishes.toLocaleString('en-US')} wishes. Thank you.`
      : wishCountLabel(wishes);
    tagBtn.hidden = full;
  }

  /* ================================================================ your wishes */
  let myWishes = mine.slice(), readIdx = 0;
  const dateFmt = new Intl.DateTimeFormat('en-GB', { day: 'numeric', month: 'long' });
  function renderMine() {
    mineBtn.hidden = !myWishes.length;
    mineBtn.textContent = myWishes.length > 1 ? `Read your ${myWishes.length} wishes` : 'Read your wish';
  }
  function showWish(i) {
    readIdx = (i + myWishes.length) % myWishes.length;
    const w = myWishes[readIdx];
    readerText.textContent = w.text;
    const when = w.at ? `Hung on ${dateFmt.format(new Date(w.at))}` : 'Hung tonight';
    readerMeta.textContent = myWishes.length > 1 ? `${when} · ${readIdx + 1} of ${myWishes.length}` : when;
    prevBtn.hidden = nextBtn.hidden = myWishes.length < 2;
    try { onShowMine?.(readIdx); } catch (e) { console.error(e); }
  }
  function openReader() {
    if (!myWishes.length) return;
    reader.hidden = false;
    root.classList.add('is-reading');
    syncInert();
    showWish(readIdx);
    readerTitle.focus({ preventScroll: true });
  }
  function closeReader() {
    if (reader.hidden) return;
    reader.hidden = true;
    root.classList.remove('is-reading');
    syncInert();
    try { onCloseMine?.(); } catch (e) { console.error(e); }
    mineBtn.focus({ preventScroll: true });
  }
  mineBtn.addEventListener('click', openReader);
  readerClose.addEventListener('click', closeReader);
  prevBtn.addEventListener('click', () => showWish(readIdx - 1));
  nextBtn.addEventListener('click', () => showWish(readIdx + 1));
  reader.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeReader(); });

  /* ================================================================ countdown */
  let interval = 0, alignTimer = 0, zeroFired = false, lastLabel = '';
  const phase = Number.isFinite(targetMs) ? ((targetMs % 1000) + 1000) % 1000 : 0;
  const offsetInSecond = () => ((Date.now() - phase) % 1000 + 1000) % 1000;

  function setUnit(key, value, pad) {
    const u = unitEls[key];
    const str = String(value).padStart(pad, '0');
    if (u.value === str) return;
    const animate = u.value !== null && !reduceMotion.matches;
    if (u.digits.length !== str.length) {
      u.num.replaceChildren(...[...str].map(() => el('span', { class: 'ik-cd-d' })));
      u.digits = [...u.num.children];
    }
    [...str].forEach((ch, i) => {
      const d = u.digits[i];
      if (d.textContent === ch) return;
      d.textContent = ch;
      if (animate) {
        d.animate(
          [{ opacity: 0.25, transform: 'translateY(-0.14em)' }, { opacity: 1, transform: 'none' }],
          { duration: 420, easing: 'cubic-bezier(0.22, 1, 0.36, 1)' },
        );
      }
    });
    u.value = str;
    const [, one, many] = UNITS.find(([k]) => k === key);
    u.lab.textContent = Number(value) === 1 ? one : many;
  }

  function render(parts) {
    const eve = !parts.done && parts.days === 0; // the final 24 hours: Christmas Eve
    root.classList.toggle('is-eve', eve);
    root.classList.toggle('is-zero', parts.done);
    setUnit('days', parts.days, 2);
    setUnit('hours', parts.hours, 2);
    setUnit('minutes', parts.minutes, 2);
    setUnit('seconds', parts.seconds, 2);
    const label = countdownLabel(parts, { eve });
    if (label !== lastLabel) { cdLive.textContent = label; lastLabel = label; } // changes at most once a minute
  }

  function stopClock() {
    clearTimeout(alignTimer); clearInterval(interval);
    alignTimer = 0; interval = 0;
  }

  // One interval, aligned just after the target's second boundary.
  function armClock() {
    stopClock();
    if (zeroFired || document.hidden) return;
    alignTimer = setTimeout(() => {
      alignTimer = 0;
      interval = setInterval(tick, 1000);
      tick();
    }, 1000 - offsetInSecond() + 30);
  }

  function tick() {
    const ms = targetMs - Date.now();
    const parts = splitCountdown(ms);
    render(parts);
    if (parts.done) {
      stopClock();
      if (!zeroFired) {
        zeroFired = true;
        // deferred so an integrator assigning ui.onZero right after createUI() still catches a past target
        setTimeout(() => { try { api.onZero?.(); } catch (e) { console.error(e); } }, 0);
      }
      return;
    }
    if (interval && offsetInSecond() > 400) armClock(); // timer drifted: realign
  }

  function onVisibility() {
    if (document.hidden) stopClock();
    else { tick(); armClock(); }
  }

  /* ================================================================ composer: text */
  let lastStep = null;
  function onInput() {
    const len = ta.value.length;
    const left = MAX_CHARS - len;
    counter.textContent = `${len} / ${MAX_CHARS}`;
    counter.classList.toggle('is-near', left <= LIMIT_STEPS[0]);
    const step = LIMIT_STEPS.filter((t) => left <= t).pop() ?? null; // smallest crossed threshold
    if (step !== lastStep) {
      if (step !== null && (lastStep === null || step < lastStep)) {
        counterLive.textContent = left === 0 ? 'Character limit reached.' : `${plural(left, 'character', 'characters')} left.`;
      }
      lastStep = step;
    }
    if (errorEl.textContent) errorEl.textContent = '';
    syncSubmit();
  }

  function syncSubmit() {
    const empty = ta.value.trim().length === 0;
    submitBtn.disabled = busy || empty;
    hint.classList.toggle('is-shown', empty && !busy);
  }

  /* ================================================================ composer: ornament picker */
  function selectVariant(name, { announce = true } = {}) {
    const v = byName.get(name);
    if (!v) return;
    selected = name;
    const famInput = shelf.querySelector(`input[value="${CSS.escape(v.fam.family)}"]`);
    if (famInput) famInput.checked = true;

    if (colourList.dataset.family !== v.fam.family) {
      colourList.dataset.family = v.fam.family;
      colourList.replaceChildren(...v.fam.variants.map((cv) => el('label', { class: 'ik-swatch', 'data-colour': cv.colour },
        el('input', { type: 'radio', name: 'ik-colour', value: cv.name }),
        el('span', { class: 'ik-swatch-dot', 'aria-hidden': 'true' }),
        el('span', { class: 'ik-swatch-name', text: capitalise(cv.colour) }))));
    }
    colours.hidden = v.fam.variants.length < 2;
    const cInput = colourList.querySelector(`input[value="${CSS.escape(name)}"]`);
    if (cInput) cInput.checked = true;

    chosenFamily.textContent = v.fam.label;
    chosenColour.textContent = v.fam.variants.length > 1 ? v.colour : '';
    previewImg.src = thumb(name);
    if (announce) preview(name);
  }

  function randomVariant() {
    const all = [...byName.keys()];
    return all[Math.floor(Math.random() * all.length)] ?? null;
  }

  shelf.addEventListener('change', (e) => {
    const fam = families.find((f) => f.family === e.target.value);
    if (!fam) return;
    const keep = byName.get(selected)?.colour;
    const next = fam.variants.find((v) => v.colour === keep) || fam.variants[0];
    selectVariant(next.name);
  });
  colourList.addEventListener('change', (e) => selectVariant(e.target.value));

  function scrollShelfToSelected() {
    const item = shelf.querySelector('input:checked')?.parentElement;
    if (!item || shelf.scrollWidth <= shelf.clientWidth) return;
    shelf.scrollLeft = item.offsetLeft - (shelf.clientWidth - item.offsetWidth) / 2;
  }

  /* ================================================================ composer: dialog lifecycle */
  function afterAnimation(node, maxMs) {
    return new Promise((resolve) => {
      const t = setTimeout(resolve, maxMs);
      node.addEventListener('animationend', function onEnd(e) {
        if (e.target !== node) return;
        node.removeEventListener('animationend', onEnd);
        clearTimeout(t); resolve();
      });
    });
  }

  function openComposer() {
    if (dlg.open || root.classList.contains('is-finale')) return;
    opener = document.activeElement;
    errorEl.textContent = '';
    dlg.classList.remove('is-closing', 'is-lifting');
    if (!selected) selected = randomVariant();
    if (selected) selectVariant(selected, { announce: false });
    dlg.showModal();
    settled = false;
    ta.focus({ preventScroll: true });
    requestAnimationFrame(scrollShelfToSelected);
    if (selected) preview(selected);
  }

  async function closeComposer(mode = 'dismiss') {
    if (!dlg.open || closing) return;
    closing = true;
    dlg.classList.add(mode === 'lift' ? 'is-lifting' : 'is-closing');
    await afterAnimation(card, mode === 'lift' ? 1400 : 500);
    if (dlg.open) dlg.close();
    settle();
  }

  // Runs once per open, synchronously after close() (the 'close' event is async; it stays as a fallback).
  function settle() {
    if (settled) return;
    settled = true;
    closing = false;
    dlg.classList.remove('is-closing', 'is-lifting');
    preview(null);
    const usable = opener && opener !== document.body && opener.isConnected && !opener.hidden && !opener.closest('[inert]');
    const back = usable ? opener : tagBtn;
    if (!root.classList.contains('is-finale') && !back.hidden) back.focus({ preventScroll: true });
  }
  dlg.addEventListener('close', settle);
  dlg.addEventListener('cancel', (e) => { // Esc
    e.preventDefault();
    if (!busy) closeComposer();
  });
  let downOnBackdrop = false; // light dismiss, only when the press also started on the backdrop
  dlg.addEventListener('pointerdown', (e) => { downOnBackdrop = e.target === dlg; });
  dlg.addEventListener('click', (e) => {
    if (e.target === dlg && downOnBackdrop && !busy) closeComposer();
    downOnBackdrop = false;
  });
  closeBtn.addEventListener('click', () => { if (!busy) closeComposer(); });
  tagBtn.addEventListener('click', openComposer);
  ta.addEventListener('input', onInput);

  function setBusy(on) {
    busy = on;
    form.setAttribute('aria-busy', String(on));
    submitBtn.classList.toggle('is-busy', on);
    submitBtn.textContent = on ? 'Hanging your wish…' : 'Hang it on the tree';
    ta.readOnly = on;
    closeBtn.disabled = on;
    syncSubmit();
  }

  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    const text = ta.value.trim();
    if (busy || !text) return;
    if (!selected) selected = randomVariant();
    setBusy(true);
    errorEl.textContent = '';
    let ok = false;
    try {
      await onSubmit(text, selected);
      ok = true;
    } catch (err) {
      errorEl.textContent = (err && err.message) || 'Something went wrong. Please try again.';
    }
    if (ok) {
      wishes += 1;
      renderCount();
      await closeComposer('lift');
      ta.value = '';
      lastStep = null;
      selected = randomVariant();
      onInput();
      showStatus('Your wish is on the tree.');
    }
    setBusy(false);
  });

  function showStatus(msg) {
    clearTimeout(statusTimer);
    statusEl.classList.remove('is-fading');
    statusEl.textContent = msg;
    statusTimer = setTimeout(() => {
      statusEl.classList.add('is-fading');
      statusTimer = setTimeout(() => { statusEl.textContent = ''; statusEl.classList.remove('is-fading'); }, 800);
    }, 7000);
  }

  /* ================================================================ visibility of the chrome */
  const fadeables = [masthead, countdown, hang];
  function syncInert() {
    const hidden = root.classList.contains('is-hidden') || root.classList.contains('is-finale');
    for (const n of fadeables) n.inert = hidden;
    hang.inert = hidden || root.classList.contains('is-reading');
    finale.inert = root.classList.contains('is-hidden');
  }

  /* ================================================================ boot */
  renderCount();
  renderMine();
  onInput();
  if (byName.size) selected = randomVariant();
  if (selected) selectVariant(selected, { announce: false });
  if (Number.isFinite(targetMs)) tick(); else countdown.hidden = true;
  root.append(frag);
  document.addEventListener('visibilitychange', onVisibility);
  if (Number.isFinite(targetMs)) armClock();

  const api = {
    onZero: null,
    setMine(list) {
      myWishes = list.slice();
      renderMine();
    },
    setCount(n) {
      wishes = Math.max(0, Number(n) || 0);
      renderCount();
    },
    /** Hide composer + countdown now; reveal the closing card after `delayMs` (default 0). */
    showFinale(delayMs = 0) {
      if (root.classList.contains('is-finale')) return;
      root.classList.add('is-finale');
      stopClock();
      if (dlg.open) { dlg.close(); settle(); }
      if (!reader.hidden) { reader.hidden = true; root.classList.remove('is-reading'); }
      syncInert();
      setTimeout(() => {
        finale.hidden = false;
        finale.classList.add('is-shown');
        syncInert();
        finaleTitle.focus({ preventScroll: true });
      }, Math.max(0, Number(delayMs) || 0));
    },
    hideAll() {
      root.classList.add('is-hidden');
      syncInert();
    },
    showAll() {
      root.classList.remove('is-hidden');
      syncInert();
    },
  };
  return api;
}
