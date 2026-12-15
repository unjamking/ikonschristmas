// IKONS Christmas 2026: wish-tree backend.
//
// Zero dependencies, Node >= 22.13 (built-in node:sqlite). One file: JSON API, admin pages, static
// file server for dist/. Every wish is stored in DATA_DIR/wishes.db (SQLite).
//
//   node server.mjs                 PORT, ADMIN_PASSWORD, DATA_DIR, TRUST_PROXY, PROXY_SECRET,
//                                   ALLOWED_ORIGINS, TURSO_DATABASE_URL, TURSO_AUTH_TOKEN from the environment
//   import { createServer } ...     for tests (see server.test.mjs)
//
// Privacy model: wish TEXT is write-only for the public. Only /admin (HTTP Basic auth) can read it.
// The public API exposes which ornament variant hangs in which slot, and when.

import http from 'node:http';
import { createReadStream, chmodSync, existsSync, readFileSync, renameSync } from 'node:fs';
import fs from 'node:fs/promises';
import crypto from 'node:crypto';
import path from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { fileURLToPath, pathToFileURL } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));

const MAX_BODY_BYTES = 4 * 1024;
const MAX_WISH_LENGTH = 280; // user-perceived characters (grapheme clusters)
const WISH_LIMIT = { max: 5, windowMs: 10 * 60_000 }; // successful-looking wishes per ipHash
const AUTH_LIMIT = { max: 10, windowMs: 15 * 60_000 }; // failed admin logins per ipHash

// Every visitor-facing error is a sentence the front end can show as-is.
const MSG = {
  notJson: 'Please send your wish as JSON.',
  badJson: "We couldn't read that wish. Please try again.",
  tooBig: 'That wish is too long to send.',
  empty: 'Please write a wish before hanging it on the tree.',
  tooLong: `That wish is a little long. Please keep it to ${MAX_WISH_LENGTH} characters or fewer.`,
  badVariant: 'Please choose one of the ornaments on offer.',
  badOrigin: "This request came from a page we don't recognise.",
  rateLimited: "You've hung a lot of wishes. Take a breath and try again in a few minutes.",
  doesNotFit: "That ornament doesn't fit anywhere left on the tree. Try a round one.",
  treeFull: 'The tree is full. Thank you for every wish.',
  server: 'Something went wrong on our side. Please try again.',
};

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.map': 'application/json; charset=utf-8',
  '.txt': 'text/plain; charset=utf-8',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.webp': 'image/webp',
  '.svg': 'image/svg+xml',
  '.ico': 'image/x-icon',
  '.glb': 'model/gltf-binary',
  '.woff2': 'font/woff2',
  '.woff': 'font/woff',
  '.wasm': 'application/wasm',
};

// CSP for the public site (Vite build: external scripts only, three.js may use blob: workers/textures).
const SITE_CSP = [
  "default-src 'self'",
  "img-src 'self' data: blob:",
  "style-src 'self' 'unsafe-inline'",
  "script-src 'self'",
  "connect-src 'self' blob: data:",  // GLTFLoader fetch()es the textures embedded in .glb files as blob: URLs
  "worker-src 'self' blob:",
  "base-uri 'self'",
  "form-action 'self'",
  "frame-ancestors 'none'",
].join('; ');

// The admin page has one inline <style> and one inline <script>, both allowed by a per-response nonce.
const adminCsp = (nonce) => [
  "default-src 'none'",
  `style-src 'nonce-${nonce}'`,
  `script-src 'nonce-${nonce}'`,
  "connect-src 'self'",
  "font-src 'self'",
  "img-src 'self' data:",
  "base-uri 'none'",
  "form-action 'none'",
  "frame-ancestors 'none'",
].join('; ');

// ---------------------------------------------------------------------------------------------
// Small helpers

const sha256 = (s) => crypto.createHash('sha256').update(s).digest();

const escapeHtml = (value) =>
  String(value).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);

// An error whose message is safe to show the visitor.
function httpError(status, message, headers = {}) {
  return Object.assign(new Error(message), { status, headers, expose: true });
}

// C0/C1 control characters except "\n", plus bidi override/isolate characters (they can make the
// admin view lie about what a wish says).
const UNWANTED_CHARS = /[\u0000-\u0009\u000B-\u001F\u007F-\u009F‪-‮⁦-⁩]/g;

function cleanWishText(raw) {
  return raw
    .toWellFormed() // replace lone surrogates
    .replace(/\r\n?/g, '\n')
    .replace(UNWANTED_CHARS, '')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
}

// Count what a person would call characters: "👨‍👩‍👧" is one, not eight UTF-16 units.
const graphemes = typeof Intl.Segmenter === 'function' ? new Intl.Segmenter('en', { granularity: 'grapheme' }) : null;
function visibleLength(s) {
  if (!graphemes) return [...s].length; // code points as a fallback
  let n = 0;
  for (const _ of graphemes.segment(s)) n++;
  return n;
}

// One CSV cell per RFC 4180. Cells that a spreadsheet would treat as a formula get a leading
// apostrophe so a wish like "=HYPERLINK(...)" stays text.
function csvCell(value) {
  let s = String(value ?? '');
  if (/^[=+\-@\t\r]/.test(s)) s = "'" + s;
  return '"' + s.replace(/"/g, '""') + '"';
}

// "house_satin" -> "House · satin", "ikons_medallion" -> "IKONS · medallion".
function variantLabel(name, family) {
  family ||= String(name).split('_')[0];
  const rest = name.startsWith(family + '_') ? name.slice(family.length + 1).replace(/_/g, ' ') : '';
  const fam = family === 'ikons' ? 'IKONS' : family.charAt(0).toUpperCase() + family.slice(1);
  return rest ? `${fam} · ${rest}` : fam;
}

const humanTime = new Intl.DateTimeFormat('en-GB', {
  weekday: 'short', day: 'numeric', month: 'short', year: 'numeric',
  hour: '2-digit', minute: '2-digit', timeZone: 'UTC', timeZoneName: 'short',
});

// In-memory sliding-window counter: key -> timestamps inside the window.
function createLimiter({ max, windowMs }) {
  const hits = new Map();
  const recent = (key, now) => {
    const list = (hits.get(key) || []).filter((t) => now - t < windowMs);
    if (list.length) hits.set(key, list);
    else hits.delete(key);
    return list;
  };
  return {
    // 0 when allowed, otherwise whole seconds until the oldest hit leaves the window.
    retryAfter(key, now = Date.now()) {
      const list = recent(key, now);
      return list.length < max ? 0 : Math.max(1, Math.ceil((list[0] + windowMs - now) / 1000));
    },
    hit(key, now = Date.now()) {
      const list = recent(key, now);
      list.push(now);
      hits.set(key, list);
    },
    sweep(now = Date.now()) {
      for (const key of [...hits.keys()]) recent(key, now);
    },
  };
}

// ---------------------------------------------------------------------------------------------
// Storage

// Write to a temp file in the same directory, fsync, then rename over the target. A crash leaves
// either the old file or the new one, never half of each.
async function writeFileAtomic(file, data) {
  const tmp = `${file}.${process.pid}.${crypto.randomBytes(6).toString('hex')}.tmp`;
  try {
    const fh = await fs.open(tmp, 'w', 0o600);
    try {
      await fh.writeFile(data);
      await fh.sync();
    } finally {
      await fh.close();
    }
    await fs.rename(tmp, file);
  } catch (err) {
    await fs.rm(tmp, { force: true });
    throw err;
  }
}

async function loadSalt(dataDir) {
  const file = path.join(dataDir, 'salt');
  try {
    const salt = (await fs.readFile(file, 'utf8')).trim();
    if (salt) return salt;
  } catch (err) {
    if (err.code !== 'ENOENT') throw err;
  }
  const salt = crypto.randomBytes(32).toString('hex');
  await writeFileAtomic(file, salt + '\n');
  return salt;
}

// One SQLite file holds every wish. WAL + synchronous=FULL: a committed wish survives a crash or power cut.
// A wishes.json from the old file store is imported once, then renamed to wishes.json.imported.
function openWishDb(dataDir) {
  const db = new DatabaseSync(path.join(dataDir, 'wishes.db'));
  chmodSync(path.join(dataDir, 'wishes.db'), 0o600); // wish text is private: owner-only
  db.exec(`PRAGMA journal_mode = WAL; PRAGMA synchronous = FULL;
    CREATE TABLE IF NOT EXISTS wishes (
      n INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT NOT NULL UNIQUE, slot INTEGER NOT NULL UNIQUE,
      variant TEXT NOT NULL, text TEXT NOT NULL, at TEXT NOT NULL, ip_hash TEXT NOT NULL)`);
  const insert = db.prepare('INSERT INTO wishes (id, slot, variant, text, at, ip_hash) VALUES (?, ?, ?, ?, ?, ?)');
  const legacy = path.join(dataDir, 'wishes.json');
  if (existsSync(legacy)) {
    const old = JSON.parse(readFileSync(legacy, 'utf8')); // corrupt file: stop rather than lose it
    if (!Array.isArray(old)) throw new Error(`${legacy} must contain a JSON array`);
    db.exec('BEGIN');
    for (const w of old) insert.run(w.id, w.slot, w.variant, w.text, w.at, w.ipHash || '');
    db.exec('COMMIT');
    renameSync(legacy, legacy + '.imported');
  }
  const all = () => db.prepare('SELECT id, slot, variant, text, at, ip_hash AS ipHash FROM wishes ORDER BY n').all();
  return {
    all,
    add: (w) => insert.run(w.id, w.slot, w.variant, w.text, w.at, w.ipHash),
    remove: (id) => db.prepare('DELETE FROM wishes WHERE id = ?').run(id),
    close: () => db.close(),
  };
}

// The same table on Turso (hosted SQLite), over its HTTP API: for hosts with no persistent disk,
// such as Render's free plan. TURSO_DATABASE_URL (libsql://... or https://...) + TURSO_AUTH_TOKEN.
async function openTursoDb(url, token) {
  const endpoint = url.replace(/^libsql:/, 'https:').replace(/\/+$/, '') + '/v2/pipeline';
  const arg = (v) => (typeof v === 'number' ? { type: 'integer', value: String(v) } : { type: 'text', value: String(v) });
  const run = async (sql, args = []) => {
    const r = await fetch(endpoint, {
      method: 'POST',
      headers: { authorization: `Bearer ${token}`, 'content-type': 'application/json' },
      body: JSON.stringify({ requests: [{ type: 'execute', stmt: { sql, args: args.map(arg) } }, { type: 'close' }] }),
      signal: AbortSignal.timeout(10_000),
    });
    if (!r.ok) throw new Error(`Turso HTTP ${r.status}: ${(await r.text()).slice(0, 200)}`);
    const res = (await r.json()).results[0];
    if (res.type !== 'ok') throw new Error(`Turso: ${res.error?.message}`);
    const { cols, rows } = res.response.result;
    return rows.map((row) => Object.fromEntries(cols.map((c, i) =>
      [c.name, row[i].type === 'integer' ? Number(row[i].value) : row[i].value])));
  };
  await run(`CREATE TABLE IF NOT EXISTS wishes (
    n INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT NOT NULL UNIQUE, slot INTEGER NOT NULL UNIQUE,
    variant TEXT NOT NULL, text TEXT NOT NULL, at TEXT NOT NULL, ip_hash TEXT NOT NULL)`);
  return {
    all: () => run('SELECT id, slot, variant, text, at, ip_hash AS ipHash FROM wishes ORDER BY n'),
    add: (w) => run('INSERT INTO wishes (id, slot, variant, text, at, ip_hash) VALUES (?, ?, ?, ?, ?, ?)',
      [w.id, w.slot, w.variant, w.text, w.at, w.ipHash]),
    remove: (id) => run('DELETE FROM wishes WHERE id = ?', [id]),
    close: () => {},
  };
}

// Prefer the built copy (what the browser actually loads), fall back to the source copy.
export function defaultPositionsPath() {
  const built = path.join(HERE, 'dist/models/ikons_tree_ornament_positions.json');
  return existsSync(built) ? built : path.join(HERE, 'public/models/ikons_tree_ornament_positions.json');
}

async function loadPositions(file) {
  const json = JSON.parse(await fs.readFile(file, 'utf8'));
  if (!Array.isArray(json.slots) || !Array.isArray(json.variants)) {
    throw new Error(`${file} needs "slots" and "variants" arrays`);
  }
  // Slots stay in file order: farthest-point order, so filling front-to-back spreads evenly.
  const slots = json.slots.map((s) => ({ id: s.id, t: Number(s.t) || 0 }));
  const variants = new Map(
    json.variants.map((v) => [v.name, { name: v.name, family: v.family, tail: Number(v.tail) || 0 }]),
  );
  const minTail = Math.min(...[...variants.values()].map((v) => v.tail));
  return { slots, variants, minTail };
}

// ---------------------------------------------------------------------------------------------
// Server

/**
 * Build (but do not start) the HTTP server. Resolves to an http.Server with one extra method,
 * `flush()`, which resolves once every queued write has hit the disk.
 */
export async function createServer({
  dataDir = path.join(HERE, 'data'),
  positionsPath = defaultPositionsPath(),
  distDir = path.join(HERE, 'dist'),
  adminPassword = '',
  trustProxy = false,
  proxySecret = '',     // set: only requests signed by a Netlify proxy (x-nf-sign) get through
  allowedOrigins = [],  // extra Origins allowed to POST/DELETE, e.g. the Netlify site in front
  turso = null,         // { url, token }: keep wishes on Turso instead of DATA_DIR/wishes.db
  log = true,
} = {}) {
  dataDir = path.resolve(dataDir);
  distDir = path.resolve(distDir);
  await fs.mkdir(dataDir, { recursive: true });

  const positions = await loadPositions(positionsPath);
  const salt = await loadSalt(dataDir);
  const store = turso ? await openTursoDb(turso.url, turso.token) : openWishDb(dataDir);
  let wishes = await store.all(); // in-memory mirror of the database, replaced only after a successful write

  const adminDigest = adminPassword ? sha256(adminPassword) : null;
  if (!adminPassword && log) console.warn('[ikons] ADMIN_PASSWORD is not set: /admin is disabled (503).');

  const wishLimiter = createLimiter(WISH_LIMIT);
  const authLimiter = createLimiter(AUTH_LIMIT);
  const sweeper = setInterval(() => (wishLimiter.sweep(), authLimiter.sweep()), 5 * 60_000);
  sweeper.unref();

  // Every mutation runs on this one chain, so two requests can never pick the same slot.
  let writeChain = Promise.resolve();
  const enqueue = (task) => {
    const run = writeChain.then(task);
    writeChain = run.catch(() => {});
    return run;
  };

  // Netlify signed proxy: x-nf-sign is a JWS (HS256) made with proxySecret. Only the signature
  // and exp are checked, so a request that skips Netlify and goes straight to the backend fails.
  const signedOk = (req) => {
    const [h, p, sig] = String(req.headers['x-nf-sign'] || '').split('.');
    if (!sig) return false;
    const want = crypto.createHmac('sha256', proxySecret).update(h + '.' + p).digest('base64url');
    if (want.length !== sig.length || !crypto.timingSafeEqual(Buffer.from(want), Buffer.from(sig))) return false;
    try {
      const { exp } = JSON.parse(Buffer.from(p, 'base64url').toString('utf8'));
      return !exp || exp * 1000 > Date.now();
    } catch {
      return false;
    }
  };

  const clientIp = (req) => {
    if (proxySecret) {  // signed by Netlify (checked in the router), so its client-IP header is honest
      const ip = String(req.headers['x-nf-client-connection-ip'] || '').trim();
      if (ip) return ip;
    }
    if (trustProxy) {
      const first = String(req.headers['x-forwarded-for'] || '').split(',')[0].trim();
      if (first) return first;
    }
    return req.socket.remoteAddress || 'unknown';
  };
  // Never store or log the raw IP: a salted, truncated hash is enough to rate-limit.
  const ipHash = (req) => sha256(salt + clientIp(req)).toString('hex').slice(0, 16);

  // Basic CSRF guard: a browser always sends Origin on cross-site POST/DELETE.
  const originOk = (req) => {
    const origin = req.headers.origin;
    if (origin === undefined) return true;
    if (allowedOrigins.includes(origin.toLowerCase())) return true;
    const fwdHost = trustProxy && req.headers['x-forwarded-host'];
    const host = String(fwdHost ? fwdHost.split(',')[0] : req.headers.host || '').trim().toLowerCase();
    try {
      return new URL(origin).host.toLowerCase() === host;
    } catch {
      return false; // "null" or garbage
    }
  };

  // ---- response helpers

  function sendJson(res, status, obj, headers = {}) {
    const body = JSON.stringify(obj);
    res.writeHead(status, {
      'Content-Type': 'application/json; charset=utf-8',
      'Content-Length': Buffer.byteLength(body),
      'Cache-Control': 'no-store',
      ...headers,
    });
    res.end(body);
  }

  function sendText(res, status, text, headers = {}) {
    res.writeHead(status, {
      'Content-Type': 'text/plain; charset=utf-8',
      'Content-Length': Buffer.byteLength(text),
      ...headers,
    });
    res.end(text);
  }

  function readBody(req) {
    return new Promise((resolve, reject) => {
      const tooBig = () => httpError(413, MSG.tooBig, { Connection: 'close' });
      if (Number(req.headers['content-length']) > MAX_BODY_BYTES) return reject(tooBig());
      const chunks = [];
      let size = 0;
      req.on('data', (chunk) => {
        size += chunk.length;
        if (size > MAX_BODY_BYTES) {
          reject(tooBig());
          req.removeAllListeners('data');
          req.resume(); // discard the rest
        } else {
          chunks.push(chunk);
        }
      });
      req.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')));
      req.on('error', reject);
    });
  }

  // ---- public API

  function getOrnaments(res) {
    // Deliberately pick fields: text and ipHash must never leave the server here.
    const ornaments = wishes.map((w) => ({ slot: w.slot, variant: w.variant, at: w.at }));
    sendJson(res, 200, { capacity: positions.slots.length, count: ornaments.length, ornaments });
  }

  async function postWish(req, res) {
    if (!originOk(req)) throw httpError(403, MSG.badOrigin);
    const type = String(req.headers['content-type'] || '').split(';')[0].trim().toLowerCase();
    if (type !== 'application/json') throw httpError(400, MSG.notJson);

    let body;
    try {
      body = JSON.parse(await readBody(req));
    } catch (err) {
      if (err.expose) throw err;
      throw httpError(400, MSG.badJson);
    }
    if (!body || typeof body !== 'object' || Array.isArray(body)) throw httpError(400, MSG.badJson);

    const text = typeof body.text === 'string' ? cleanWishText(body.text) : '';
    if (!text) throw httpError(400, MSG.empty);
    if (visibleLength(text) > MAX_WISH_LENGTH) throw httpError(400, MSG.tooLong);
    const variant = typeof body.variant === 'string' ? positions.variants.get(body.variant) : undefined;
    if (!variant) throw httpError(400, MSG.badVariant);

    // Check and record in the same tick, so parallel requests from one visitor can't slip past.
    const hash = ipHash(req);
    const wait = wishLimiter.retryAfter(hash);
    if (wait) throw httpError(429, MSG.rateLimited, { 'Retry-After': String(wait) });
    wishLimiter.hit(hash);

    const wish = await enqueue(async () => {
      const taken = new Set(wishes.map((w) => w.slot));
      const slot = positions.slots.find((s) => !taken.has(s.id) && s.t >= variant.tail);
      if (!slot) {
        const somethingFits = positions.slots.some((s) => !taken.has(s.id) && s.t >= positions.minTail);
        throw httpError(409, somethingFits ? MSG.doesNotFit : MSG.treeFull);
      }
      const wish = { id: crypto.randomUUID(), slot: slot.id, variant: variant.name, text, at: new Date().toISOString(), ipHash: hash };
      await store.add(wish);
      wishes = [...wishes, wish];
      return wish;
    });
    sendJson(res, 201, { slot: wish.slot, variant: wish.variant, at: wish.at });
  }

  // ---- admin

  function checkBasicAuth(header) {
    const m = /^Basic\s+([A-Za-z0-9+/=]+)\s*$/i.exec(header || '');
    if (!m) return false;
    const decoded = Buffer.from(m[1], 'base64').toString('utf8');
    const colon = decoded.indexOf(':');
    if (colon < 0) return false;
    // Hash both sides so the comparison is constant-time and length-independent.
    return crypto.timingSafeEqual(sha256(decoded.slice(colon + 1)), adminDigest);
  }

  async function handleAdmin(req, res, pathname) {
    res.setHeader('Cache-Control', 'no-store');
    res.setHeader('X-Robots-Tag', 'noindex');
    if (!adminDigest) {
      return sendText(res, 503, 'Admin is disabled. Set the ADMIN_PASSWORD environment variable and restart the server.');
    }

    const hash = ipHash(req);
    const wait = authLimiter.retryAfter(hash);
    if (wait) return sendText(res, 429, 'Too many failed sign-in attempts. Try again later.', { 'Retry-After': String(wait) });
    if (!checkBasicAuth(req.headers.authorization)) {
      // A browser's first request carries no credentials; only count real wrong guesses.
      if (req.headers.authorization) authLimiter.hit(hash);
      return sendText(res, 401, 'Sign in to see the wishes.', { 'WWW-Authenticate': 'Basic realm="IKONS wishes", charset="UTF-8"' });
    }

    if ((pathname === '/admin' || pathname === '/admin/') && (req.method === 'GET' || req.method === 'HEAD')) {
      return sendAdminPage(res);
    }
    if (pathname === '/admin/wishes.csv' && (req.method === 'GET' || req.method === 'HEAD')) {
      return sendCsv(res);
    }
    const del = /^\/admin\/wish\/([^/]+)$/.exec(pathname);
    if (del && req.method === 'DELETE') {
      if (!originOk(req)) throw httpError(403, MSG.badOrigin);
      let id;
      try {
        id = decodeURIComponent(del[1]);
      } catch {
        throw httpError(400, 'That wish id is not valid.');
      }
      const removed = await enqueue(async () => {
        const target = wishes.find((w) => w.id === id);
        if (!target) return null;
        await store.remove(id);
        wishes = wishes.filter((w) => w !== target);
        return target;
      });
      if (!removed) throw httpError(404, 'No wish with that id.');
      return sendJson(res, 200, { removed: removed.id, slot: removed.slot });
    }
    return sendText(res, 404, 'Not found');
  }

  function sendCsv(res) {
    const header = ['id', 'at', 'slot', 'variant', 'ornament', 'text'];
    const lines = [header.map(csvCell).join(',')];
    for (const w of wishes) {
      const v = positions.variants.get(w.variant);
      lines.push([w.id, w.at, w.slot, w.variant, variantLabel(w.variant, v?.family), w.text].map(csvCell).join(','));
    }
    // BOM so Excel opens the UTF-8 correctly; CRLF line endings per RFC 4180.
    const body = '﻿' + lines.join('\r\n') + '\r\n';
    const day = new Date().toISOString().slice(0, 10);
    res.writeHead(200, {
      'Content-Type': 'text/csv; charset=utf-8',
      'Content-Length': Buffer.byteLength(body),
      'Content-Disposition': `attachment; filename="ikons-wishes-${day}.csv"`,
    });
    res.end(body);
  }

  function sendAdminPage(res) {
    const nonce = crypto.randomBytes(16).toString('base64');
    const newestFirst = [...wishes].reverse(); // stored in arrival order
    const rows = newestFirst
      .map((w) => {
        const v = positions.variants.get(w.variant);
        const when = new Date(w.at);
        const human = Number.isNaN(when.getTime()) ? w.at : humanTime.format(when);
        return `<tr>
  <td data-label="When"><time datetime="${escapeHtml(w.at)}">${escapeHtml(human)}</time><span class="iso">${escapeHtml(w.at)}</span></td>
  <td data-label="Slot" class="num">${escapeHtml(w.slot)}</td>
  <td data-label="Ornament">${escapeHtml(variantLabel(String(w.variant), v?.family))}</td>
  <td data-label="Wish" class="text">${escapeHtml(w.text)}</td>
  <td class="actions"><button type="button" class="remove" data-id="${escapeHtml(w.id)}">Remove</button></td>
</tr>`;
      })
      .join('\n');

    const html = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex">
<title>Wishes · IKONS Christmas 2026</title>
<style nonce="${nonce}">
  :root {
    color-scheme: dark;
    --bg: oklch(0.13 0.012 45);
    --fg: oklch(0.95 0.012 80);
    --muted: oklch(0.80 0.02 75);
    --accent: oklch(0.82 0.11 85);
    --line: oklch(0.95 0.012 80 / 0.14);
  }
  * { box-sizing: border-box; }
  [hidden] { display: none !important; }
  body { margin: 0; background: var(--bg); color: var(--fg); font: 16px/1.55 'Hanken Grotesk', system-ui, sans-serif; }
  main { max-width: 72rem; margin: 0 auto; padding: clamp(1.25rem, 4vw, 3rem); }
  header { display: flex; flex-wrap: wrap; align-items: end; justify-content: space-between; gap: 1rem 2rem; margin-bottom: 2rem; }
  h1 { font: 400 clamp(2rem, 5vw, 3rem)/1.1 Georgia, serif; margin: 0; }
  .count { color: var(--muted); margin: 0.5rem 0 0; }
  .count strong { color: var(--accent); font-weight: 600; font-variant-numeric: tabular-nums; }
  .tools { display: flex; flex-wrap: wrap; align-items: center; gap: 0.75rem 1.25rem; }
  input[type="search"] { font: inherit; color: var(--fg); background: transparent; border: 1px solid var(--line); border-radius: 999px; padding: 0.55rem 1.1rem; width: min(20rem, 100%); }
  input[type="search"]::placeholder { color: var(--muted); opacity: 0.8; }
  a { color: var(--accent); text-underline-offset: 0.2em; }
  :focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
  table { width: 100%; border-collapse: collapse; }
  th { text-align: left; font-size: 0.75rem; font-weight: 500; letter-spacing: 0.08em; text-transform: uppercase; color: var(--muted); padding: 0.6rem 0.75rem; border-bottom: 1px solid var(--line); }
  td { padding: 0.9rem 0.75rem; border-bottom: 1px solid var(--line); vertical-align: top; }
  td.text { max-width: 70ch; white-space: pre-wrap; overflow-wrap: anywhere; }
  td.num { font-variant-numeric: tabular-nums; }
  .iso { display: block; color: var(--muted); font-size: 0.8rem; font-variant-numeric: tabular-nums; }
  td.actions { text-align: right; }
  button.remove { font: inherit; font-size: 0.85rem; color: var(--muted); background: transparent; border: 1px solid var(--line); border-radius: 999px; padding: 0.3rem 0.9rem; cursor: pointer; }
  button.remove:hover { color: var(--fg); border-color: var(--muted); }
  button.remove:disabled { opacity: 0.5; cursor: progress; }
  .empty { color: var(--muted); padding: 3rem 0; text-align: center; }
  @media (max-width: 720px) {
    thead { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); }
    table, tbody, tr, td { display: block; }
    tr { padding: 1rem 0; border-bottom: 1px solid var(--line); }
    td { border: 0; padding: 0.25rem 0; }
    td.actions { text-align: left; padding-top: 0.6rem; }
    td[data-label]::before { content: attr(data-label); display: block; font-size: 0.7rem; letter-spacing: 0.08em; text-transform: uppercase; color: var(--muted); }
  }
</style>
</head>
<body>
<main>
  <header>
    <div>
      <h1>Wishes on the tree</h1>
      <p class="count"><strong id="total">${wishes.length}</strong> of ${positions.slots.length} slots filled<span id="shown"></span></p>
    </div>
    <div class="tools">
      <input type="search" id="filter" placeholder="Filter wishes" aria-label="Filter wishes" autocomplete="off">
      <a href="/admin/wishes.csv">Download CSV</a>
    </div>
  </header>
  ${wishes.length
    ? `<table>
    <thead><tr><th scope="col">When</th><th scope="col">Slot</th><th scope="col">Ornament</th><th scope="col">Wish</th><th scope="col"><span hidden>Actions</span></th></tr></thead>
    <tbody>
${rows}
    </tbody>
  </table>`
    : '<p class="empty">No wishes yet.</p>'}
</main>
<script nonce="${nonce}">
  const filter = document.getElementById('filter');
  const total = document.getElementById('total');
  const shown = document.getElementById('shown');
  let rows = [...document.querySelectorAll('tbody tr')];

  function applyFilter() {
    const term = filter.value.trim().toLowerCase();
    let visible = 0;
    for (const row of rows) {
      const match = !term || row.textContent.toLowerCase().includes(term);
      row.hidden = !match;
      if (match) visible++;
    }
    shown.textContent = term ? ' · ' + visible + ' match' + (visible === 1 ? '' : 'es') : '';
  }
  filter.addEventListener('input', applyFilter);

  document.querySelector('tbody')?.addEventListener('click', async (event) => {
    const button = event.target.closest('button.remove');
    if (!button) return;
    if (!confirm('Remove this wish? Its ornament comes off the tree and the slot is freed.')) return;
    button.disabled = true;
    try {
      const res = await fetch('/admin/wish/' + encodeURIComponent(button.dataset.id), { method: 'DELETE', credentials: 'same-origin' });
      if (!res.ok) throw new Error(String(res.status));
      const row = button.closest('tr');
      rows = rows.filter((r) => r !== row);
      row.remove();
      total.textContent = String(Number(total.textContent) - 1);
      applyFilter();
    } catch (err) {
      button.disabled = false;
      alert('Could not remove that wish (' + err.message + '). Please reload and try again.');
    }
  });
</script>
</body>
</html>
`;
    res.writeHead(200, {
      'Content-Type': 'text/html; charset=utf-8',
      'Content-Length': Buffer.byteLength(html),
      'Content-Security-Policy': adminCsp(nonce),
    });
    res.end(html);
  }

  // ---- static files (Vite build output)

  async function serveStatic(req, res, pathname) {
    if (req.method !== 'GET' && req.method !== 'HEAD') {
      return sendText(res, 405, 'Method not allowed', { Allow: 'GET, HEAD' });
    }
    const distStat = await fs.stat(distDir).catch(() => null);
    if (!distStat?.isDirectory()) return sendText(res, 503, 'Run `npm run build` first.', { 'Cache-Control': 'no-store' });

    const notFound = () => sendText(res, 404, 'Not found', { 'Cache-Control': 'no-cache' });
    let rel;
    try {
      rel = decodeURIComponent(pathname);
    } catch {
      return notFound();
    }
    if (rel.includes('\0')) return notFound();
    if (rel.endsWith('/')) rel += 'index.html';

    // Resolve, then insist the result is still inside dist (blocks ../ and encoded variants).
    const file = path.resolve(distDir, '.' + path.posix.normalize('/' + rel));
    if (!file.startsWith(distDir + path.sep)) return notFound();
    const stat = await fs.stat(file).catch(() => null);
    if (!stat?.isFile()) return notFound();

    const ext = path.extname(file).toLowerCase();
    const headers = {
      'Content-Type': MIME[ext] || 'application/octet-stream',
      'Content-Length': stat.size,
      'Last-Modified': stat.mtime.toUTCString(),
      ETag: `W/"${stat.size.toString(16)}-${Math.floor(stat.mtimeMs).toString(16)}"`,
    };
    if (ext === '.html') {
      headers['Cache-Control'] = 'no-cache';
      headers['Content-Security-Policy'] = SITE_CSP;
    } else if (pathname.startsWith('/assets/')) {
      headers['Cache-Control'] = 'public, max-age=31536000, immutable'; // Vite content-hashed names
    } else {
      headers['Cache-Control'] = 'public, max-age=3600';
    }

    if (req.headers['if-none-match'] === headers.ETag) {
      delete headers['Content-Length'];
      res.writeHead(304, headers);
      return res.end();
    }
    res.writeHead(200, headers);
    if (req.method === 'HEAD') return res.end();
    await new Promise((resolve, reject) => {
      const stream = createReadStream(file);
      stream.on('error', reject);
      res.on('close', resolve);
      stream.pipe(res);
    });
  }

  // ---- router

  async function route(req, res, pathname) {
    const healthCheck = pathname === '/api/ornaments' && (req.method === 'GET' || req.method === 'HEAD');
    if (proxySecret && !healthCheck && !signedOk(req)) return sendJson(res, 403, { error: MSG.badOrigin });
    if (pathname === '/api/ornaments') {
      if (req.method === 'GET' || req.method === 'HEAD') return getOrnaments(res);
      return sendJson(res, 405, { error: 'Method not allowed.' }, { Allow: 'GET, HEAD' });
    }
    if (pathname === '/api/wish') {
      if (req.method === 'POST') return postWish(req, res);
      return sendJson(res, 405, { error: 'Method not allowed.' }, { Allow: 'POST' });
    }
    if (pathname.startsWith('/api/')) return sendJson(res, 404, { error: 'Not found.' });
    if (pathname === '/admin' || pathname.startsWith('/admin/')) return handleAdmin(req, res, pathname);
    return serveStatic(req, res, pathname);
  }

  const server = http.createServer(async (req, res) => {
    const started = process.hrtime.bigint();
    // Raw path, no query string. Parsed against a dummy base so "//x" stays a path.
    let pathname = '/';
    try {
      pathname = new URL('http://localhost' + (req.url.startsWith('/') ? req.url : '/' + req.url)).pathname;
    } catch {}

    if (log) {
      // One line per request. Never the body: wish text must not end up in logs.
      res.on('finish', () => {
        const ms = Number(process.hrtime.bigint() - started) / 1e6;
        console.log(`${req.method} ${pathname} ${res.statusCode} ${ms.toFixed(1)}ms`);
      });
    }

    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('Referrer-Policy', 'same-origin');
    res.setHeader('X-Frame-Options', 'DENY');

    try {
      await route(req, res, pathname);
    } catch (err) {
      if (res.headersSent) return res.destroy();
      if (err.expose) {
        // API errors are JSON; admin errors too (only DELETE reaches here).
        return sendJson(res, err.status, { error: err.message }, err.headers);
      }
      console.error('[ikons] handler error:', err);
      sendJson(res, 500, { error: MSG.server });
    }
  });

  server.flush = () => writeChain;
  server.on('close', () => { clearInterval(sweeper); writeChain.then(() => store.close()); });
  return server;
}

// ---------------------------------------------------------------------------------------------
// Entry point: only when run as `node server.mjs`, not when imported by tests.

if (process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) {
  const server = await createServer({
    dataDir: process.env.DATA_DIR ? path.resolve(process.env.DATA_DIR) : undefined,
    adminPassword: process.env.ADMIN_PASSWORD || '',
    trustProxy: process.env.TRUST_PROXY === '1',
    proxySecret: process.env.PROXY_SECRET || '',
    turso: process.env.TURSO_DATABASE_URL
      ? { url: process.env.TURSO_DATABASE_URL, token: process.env.TURSO_AUTH_TOKEN || '' }
      : null,
    allowedOrigins: (process.env.ALLOWED_ORIGINS || '').split(',').map((o) => o.trim().toLowerCase()).filter(Boolean),
  });
  const port = Number(process.env.PORT) || 8787;
  server.listen(port, () => console.log(`[ikons] listening on http://localhost:${port}`));

  let stopping = false;
  const shutdown = (signal) => {
    if (stopping) return;
    stopping = true;
    console.log(`[ikons] ${signal}: finishing in-flight requests and pending writes`);
    // close() stops accepting and waits for in-flight requests; then drain the write queue.
    server.close(async () => {
      await server.flush();
      process.exit(0);
    });
    server.closeIdleConnections();
    setTimeout(() => server.closeAllConnections(), 8000).unref(); // don't wait forever on slow clients
  };
  process.on('SIGTERM', () => shutdown('SIGTERM'));
  process.on('SIGINT', () => shutdown('SIGINT'));
}
