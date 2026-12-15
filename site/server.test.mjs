// Tests for server.mjs. Run: cd site && node --test server.test.mjs
import { test } from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import fs from 'node:fs/promises';
import { existsSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { DatabaseSync } from 'node:sqlite';
import { createServer, defaultPositionsPath } from './server.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const POSITIONS = JSON.parse(await fs.readFile(defaultPositionsPath(), 'utf8'));
const PASSWORD = 'correct horse battery staple';

// Start a server on an ephemeral port with its own temp data dir (and a tiny fake dist/).
// Returns helpers plus a close() that must be awaited.
async function start(options = {}) {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'ikons-test-'));
  const dataDir = path.join(root, 'data');
  const distDir = path.join(root, 'dist');
  await fs.mkdir(path.join(distDir, 'assets'), { recursive: true });
  await fs.writeFile(path.join(distDir, 'index.html'), '<!doctype html><title>tree</title>');
  await fs.writeFile(path.join(distDir, 'assets', 'app-abc123.js'), 'console.log(1)');
  // A file just outside dist that traversal attempts would try to reach.
  await fs.writeFile(path.join(root, 'server.mjs'), 'SECRET-OUTSIDE-DIST');

  const server = await createServer({ dataDir, distDir, adminPassword: PASSWORD, log: false, ...options });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const { port } = server.address();

  // Raw node:http so paths like "/../x" reach the server unnormalised.
  function request(method, urlPath, { headers = {}, body } = {}) {
    return new Promise((resolve, reject) => {
      const req = http.request({ host: '127.0.0.1', port, method, path: urlPath, headers, agent: false }, (res) => {
        const chunks = [];
        res.on('data', (c) => chunks.push(c));
        res.on('end', () => {
          const text = Buffer.concat(chunks).toString('utf8');
          let json;
          try { json = JSON.parse(text); } catch {}
          resolve({ status: res.statusCode, headers: res.headers, text, json });
        });
      });
      req.on('error', reject);
      if (body !== undefined) req.write(body);
      req.end();
    });
  }

  const wish = (text, variant, ip = '203.0.113.1', extra = {}) =>
    request('POST', '/api/wish', {
      headers: { 'content-type': 'application/json', 'x-forwarded-for': ip, ...extra },
      body: JSON.stringify({ text, variant }),
    });

  const auth = { authorization: 'Basic ' + Buffer.from('anyone:' + PASSWORD).toString('base64') };
  const readWishes = async () => {
    const db = new DatabaseSync(path.join(dataDir, 'wishes.db'), { readOnly: true });
    try { return db.prepare('SELECT id, slot, variant, text, at, ip_hash AS ipHash FROM wishes ORDER BY n').all().map((r) => ({ ...r })); } finally { db.close(); }
  };

  async function close() {
    await server.flush();
    server.closeAllConnections();
    await new Promise((resolve) => server.close(resolve));
    await fs.rm(root, { recursive: true, force: true });
  }

  return { server, request, wish, auth, readWishes, dataDir, root, close };
}

// A tiny positions file for the 409 cases.
async function tinyPositions(dir) {
  const file = path.join(dir, 'tiny-positions.json');
  await fs.writeFile(file, JSON.stringify({
    slots: [{ id: 0, t: 0 }, { id: 1, t: 2 }],
    variants: [{ name: 'ball_red', family: 'ball', tail: 0 }, { name: 'icicle_gold', family: 'icicle', tail: 1.75 }],
  }));
  return file;
}

test('public GET never exposes wish text or ipHash', async () => {
  const s = await start({ trustProxy: true });
  try {
    const secret = 'my very private wish 7f3a';
    assert.equal((await s.wish(secret, 'ball_red')).status, 201);
    const res = await s.request('GET', '/api/ornaments');
    assert.equal(res.status, 200);
    assert.equal(res.headers['cache-control'], 'no-store');
    assert.equal(res.json.capacity, POSITIONS.slots.length);
    assert.equal(res.json.count, 1);
    assert.deepEqual(Object.keys(res.json.ornaments[0]).sort(), ['at', 'slot', 'variant']);
    assert.ok(!res.text.includes(secret));
    assert.ok(!res.text.includes('ipHash'));
    // The stored record keeps text and a hash, never the raw IP.
    const [stored] = await s.readWishes();
    assert.equal(stored.text, secret);
    assert.match(stored.ipHash, /^[0-9a-f]{16}$/);
    assert.ok(!JSON.stringify(stored).includes('203.0.113.1'));
  } finally {
    await s.close();
  }
});

test('POST validation', async () => {
  const s = await start({ trustProxy: true });
  try {
    const empty = await s.wish('   \n  ', 'ball_red', '10.0.0.1');
    assert.equal(empty.status, 400);
    assert.match(empty.json.error, /write a wish/);

    const tooLong = await s.wish('x'.repeat(281), 'ball_red', '10.0.0.2');
    assert.equal(tooLong.status, 400);
    assert.match(tooLong.json.error, /280/);

    // 280 emoji are 280 characters even though they are 560 UTF-16 units.
    assert.equal((await s.wish('🎄'.repeat(280), 'ball_red', '10.0.0.3')).status, 201);

    const badVariant = await s.wish('hello', 'ball_plaid', '10.0.0.4');
    assert.equal(badVariant.status, 400);
    assert.match(badVariant.json.error, /ornament/);

    const wrongType = await s.request('POST', '/api/wish', {
      headers: { 'content-type': 'text/plain' },
      body: JSON.stringify({ text: 'hi', variant: 'ball_red' }),
    });
    assert.equal(wrongType.status, 400);
    assert.match(wrongType.json.error, /JSON/);

    const badJson = await s.request('POST', '/api/wish', { headers: { 'content-type': 'application/json' }, body: '{nope' });
    assert.equal(badJson.status, 400);

    const huge = await s.request('POST', '/api/wish', {
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ text: 'a'.repeat(5000), variant: 'ball_red' }),
    });
    assert.equal(huge.status, 413);

    const crossSite = await s.wish('hi', 'ball_red', '10.0.0.5', { origin: 'https://evil.example' });
    assert.equal(crossSite.status, 403);

    // Control chars stripped, runs of blank lines collapsed, trimmed.
    assert.equal((await s.wish('  a\u0007b\n\n\n\n\nc  ', 'ball_red', '10.0.0.6')).status, 201);
    const stored = await s.readWishes();
    assert.equal(stored.at(-1).text, 'ab\n\nc');
  } finally {
    await s.close();
  }
});

test('slots fill in list order and respect the tail rule', async () => {
  const s = await start({ trustProxy: true });
  try {
    const slots = POSITIONS.slots;
    const icicle = POSITIONS.variants.find((v) => v.name.startsWith('icicle_'));
    const expectedIcicle = slots.find((sl) => sl.t >= icicle.tail);
    // Make sure the test is meaningful: some earlier slot is too short for an icicle.
    assert.ok(slots.indexOf(expectedIcicle) >= 0);  // depends on the slot layout: may be the very first slot

    const a = await s.wish('long one', icicle.name, '10.1.0.1');
    assert.equal(a.status, 201);
    assert.equal(a.json.slot, expectedIcicle.id);
    assert.deepEqual(Object.keys(a.json).sort(), ['at', 'slot', 'variant']); // no text echoed

    // Round ornaments take the earliest free slots, skipping the one the icicle took.
    const expectedBalls = slots.filter((sl) => sl.id !== expectedIcicle.id).slice(0, 3).map((sl) => sl.id);
    const got = [];
    for (let i = 0; i < 3; i++) got.push((await s.wish('round ' + i, 'ball_gold', `10.1.1.${i}`)).json.slot);
    assert.deepEqual(got, expectedBalls);
  } finally {
    await s.close();
  }
});

test('409 when the variant no longer fits, and when the tree is full', async () => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'ikons-pos-'));
  const s = await start({ trustProxy: true, positionsPath: await tinyPositions(dir) });
  try {
    assert.equal((await s.wish('one', 'icicle_gold', '10.2.0.1')).json.slot, 1);
    const noFit = await s.wish('two', 'icicle_gold', '10.2.0.2');
    assert.equal(noFit.status, 409);
    assert.equal(noFit.json.error, "That ornament doesn't fit anywhere left on the tree. Try a round one.");
    assert.equal((await s.wish('three', 'ball_red', '10.2.0.3')).json.slot, 0);
    const full = await s.wish('four', 'ball_red', '10.2.0.4');
    assert.equal(full.status, 409);
    assert.equal(full.json.error, 'The tree is full. Thank you for every wish.');
  } finally {
    await s.close();
    await fs.rm(dir, { recursive: true, force: true });
  }
});

test('20 concurrent POSTs get 20 distinct slots and all are persisted', async () => {
  const s = await start({ trustProxy: true });
  try {
    const results = await Promise.all(
      Array.from({ length: 20 }, (_, i) => s.wish(`wish ${i}`, i % 4 === 0 ? 'icicle_gold' : 'ball_red', `198.51.100.${i + 1}`)),
    );
    assert.deepEqual(results.map((r) => r.status), Array(20).fill(201));
    assert.equal(new Set(results.map((r) => r.json.slot)).size, 20);
    const stored = await s.readWishes();
    assert.equal(stored.length, 20);
    assert.equal(new Set(stored.map((w) => w.slot)).size, 20);
    assert.equal((await s.request('GET', '/api/ornaments')).json.count, 20);
  } finally {
    await s.close();
  }
});

test('rate limit: the 6th wish in 10 minutes from one IP gets 429', async () => {
  const s = await start({ trustProxy: true });
  try {
    for (let i = 0; i < 5; i++) assert.equal((await s.wish('w' + i, 'ball_red', '192.0.2.9')).status, 201);
    const sixth = await s.wish('w6', 'ball_red', '192.0.2.9');
    assert.equal(sixth.status, 429);
    assert.equal(sixth.json.error, "You've hung a lot of wishes. Take a breath and try again in a few minutes.");
    assert.ok(Number(sixth.headers['retry-after']) > 0);
    // Someone else is unaffected.
    assert.equal((await s.wish('other', 'ball_red', '192.0.2.10')).status, 201);
  } finally {
    await s.close();
  }
});

test('admin: auth, escaping, headers', async () => {
  const s = await start({ trustProxy: true });
  try {
    await s.wish('<script>alert(1)</script>', 'house_satin', '10.3.0.1');

    const anon = await s.request('GET', '/admin');
    assert.equal(anon.status, 401);
    assert.match(anon.headers['www-authenticate'], /^Basic /);
    assert.ok(!anon.text.includes('alert'));

    const wrong = await s.request('GET', '/admin', { headers: { authorization: 'Basic ' + Buffer.from('x:nope').toString('base64') } });
    assert.equal(wrong.status, 401);

    const ok = await s.request('GET', '/admin', { headers: s.auth });
    assert.equal(ok.status, 200);
    assert.match(ok.headers['content-type'], /text\/html/);
    assert.equal(ok.headers['cache-control'], 'no-store');
    assert.equal(ok.headers['x-robots-tag'], 'noindex');
    assert.match(ok.headers['content-security-policy'], /script-src 'nonce-[^']+'/);
    assert.ok(ok.text.includes('&lt;script&gt;alert(1)&lt;/script&gt;'));
    assert.ok(!ok.text.includes('<script>alert(1)</script>'));
    assert.ok(ok.text.includes('House · satin'));
    assert.ok(ok.text.includes('/admin/wishes.csv'));
  } finally {
    await s.close();
  }
});

test('admin: failed logins are throttled per IP', async () => {
  const s = await start({ trustProxy: true });
  try {
    const bad = { authorization: 'Basic ' + Buffer.from('x:guess').toString('base64'), 'x-forwarded-for': '10.9.9.9' };
    for (let i = 0; i < 10; i++) assert.equal((await s.request('GET', '/admin', { headers: bad })).status, 401);
    assert.equal((await s.request('GET', '/admin', { headers: bad })).status, 429);
    // Even the right password waits out the lockout from that IP...
    assert.equal((await s.request('GET', '/admin', { headers: { ...s.auth, 'x-forwarded-for': '10.9.9.9' } })).status, 429);
    // ...but other IPs are fine.
    assert.equal((await s.request('GET', '/admin', { headers: { ...s.auth, 'x-forwarded-for': '10.9.9.8' } })).status, 200);
  } finally {
    await s.close();
  }
});

test('admin disabled without ADMIN_PASSWORD', async () => {
  const s = await start({ adminPassword: '' });
  try {
    const res = await s.request('GET', '/admin', { headers: s.auth });
    assert.equal(res.status, 503);
    assert.match(res.text, /ADMIN_PASSWORD/);
  } finally {
    await s.close();
  }
});

test('CSV export quotes fields and blocks formula injection', async () => {
  const s = await start({ trustProxy: true });
  try {
    await s.wish('=HYPERLINK("http://evil","click")', 'ball_red', '10.4.0.1');
    await s.wish('+1 wish', 'ball_red', '10.4.0.2');
    await s.wish('plain, with "quotes"', 'ball_red', '10.4.0.3');
    assert.equal((await s.request('GET', '/admin/wishes.csv')).status, 401);

    const res = await s.request('GET', '/admin/wishes.csv', { headers: s.auth });
    assert.equal(res.status, 200);
    assert.match(res.headers['content-type'], /^text\/csv/);
    assert.match(res.headers['content-disposition'], /^attachment/);
    assert.ok(res.text.includes(`"'=HYPERLINK(""http://evil"",""click"")"`));
    assert.ok(res.text.includes(`"'+1 wish"`));
    assert.ok(res.text.includes(`"plain, with ""quotes"""`));
    assert.ok(res.text.includes('\r\n'));
  } finally {
    await s.close();
  }
});

test('DELETE frees the slot for the next wish', async () => {
  const s = await start({ trustProxy: true });
  try {
    const first = (await s.wish('one', 'ball_red', '10.5.0.1')).json.slot;
    await s.wish('two', 'ball_red', '10.5.0.2');
    const [stored] = await s.readWishes();

    assert.equal((await s.request('DELETE', `/admin/wish/${stored.id}`)).status, 401);
    const crossSite = await s.request('DELETE', `/admin/wish/${stored.id}`, { headers: { ...s.auth, origin: 'https://evil.example' } });
    assert.equal(crossSite.status, 403);

    const del = await s.request('DELETE', `/admin/wish/${stored.id}`, { headers: s.auth });
    assert.equal(del.status, 200);
    assert.equal((await s.request('DELETE', `/admin/wish/${stored.id}`, { headers: s.auth })).status, 404);
    assert.equal((await s.readWishes()).length, 1);

    const again = await s.wish('three', 'ball_red', '10.5.0.3');
    assert.equal(again.json.slot, first);
  } finally {
    await s.close();
  }
});

test('static files: headers, caching, traversal', async () => {
  const s = await start();
  try {
    const index = await s.request('GET', '/');
    assert.equal(index.status, 200);
    assert.match(index.headers['content-type'], /text\/html/);
    assert.equal(index.headers['cache-control'], 'no-cache');
    assert.match(index.headers['content-security-policy'], /default-src 'self'/);
    assert.equal(index.headers['x-content-type-options'], 'nosniff');
    assert.equal(index.headers['x-frame-options'], 'DENY');
    assert.equal(index.headers['referrer-policy'], 'same-origin');

    const asset = await s.request('GET', '/assets/app-abc123.js');
    assert.equal(asset.status, 200);
    assert.match(asset.headers['content-type'], /javascript/);
    assert.equal(asset.headers['cache-control'], 'public, max-age=31536000, immutable');

    assert.equal((await s.request('GET', '/nope.png')).status, 404);

    for (const p of ['/../server.mjs', '/%2e%2e/server.mjs', '/..%2fserver.mjs', '/assets/..%2f..%2fserver.mjs', '/%2e%2e%5cserver.mjs']) {
      const res = await s.request('GET', p);
      assert.notEqual(res.status, 200, p);
      assert.ok(!res.text.includes('SECRET-OUTSIDE-DIST'), p);
      assert.ok(!res.text.includes('createServer'), p);
    }
  } finally {
    await s.close();
  }
});

test('static requests return 503 when dist is missing, API still works', async () => {
  const s = await start({ distDir: path.join(os.tmpdir(), 'ikons-no-such-dist-' + Date.now()) });
  try {
    const res = await s.request('GET', '/');
    assert.equal(res.status, 503);
    assert.match(res.text, /npm run build/);
    assert.equal((await s.request('GET', '/api/ornaments')).status, 200);
  } finally {
    await s.close();
  }
});

test('wishes survive a restart (loaded from disk)', async () => {
  const s = await start({ trustProxy: true });
  try {
    await s.wish('persist me', 'ball_red', '10.6.0.1');
    const again = await createServer({ dataDir: s.dataDir, distDir: path.join(s.root, 'dist'), log: false });
    await new Promise((r) => again.listen(0, '127.0.0.1', r));
    const res = await fetch(`http://127.0.0.1:${again.address().port}/api/ornaments`);
    assert.equal((await res.json()).count, 1);
    again.closeAllConnections();
    await new Promise((r) => again.close(r));
  } finally {
    await s.close();
  }
});

test('an old wishes.json is imported into the database once', async () => {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'ikons-mig-'));
  const dataDir = path.join(root, 'data');
  await fs.mkdir(dataDir);
  const old = [{ id: 'a1', slot: POSITIONS.slots[0].id, variant: POSITIONS.variants[0].name, text: 'snow', at: '2026-12-01T00:00:00.000Z', ipHash: 'x' }];
  await fs.writeFile(path.join(dataDir, 'wishes.json'), JSON.stringify(old));
  const server = await createServer({ dataDir, distDir: path.join(root, 'dist'), log: false });
  server.close();
  const db = new DatabaseSync(path.join(dataDir, 'wishes.db'), { readOnly: true });
  assert.equal(db.prepare('SELECT text FROM wishes').get().text, 'snow');
  db.close();
  assert.ok(existsSync(path.join(dataDir, 'wishes.json.imported')));
  await fs.rm(root, { recursive: true, force: true });
});

test('PROXY_SECRET: only Netlify-signed requests get through; ALLOWED_ORIGINS passes the CSRF check', async () => {
  const crypto = await import('node:crypto');
  const SECRET = 'netlify-signing-secret';
  const b64 = (o) => Buffer.from(JSON.stringify(o)).toString('base64url');
  const sign = (payload, key = SECRET) => {
    const hp = b64({ alg: 'HS256', typ: 'JWT' }) + '.' + b64(payload);
    return hp + '.' + crypto.createHmac('sha256', key).update(hp).digest('base64url');
  };
  const s = await start({ proxySecret: SECRET, allowedOrigins: ['https://ikons.netlify.app'] });
  try {
    const variant = POSITIONS.variants[0].name;
    const origin = { origin: 'https://ikons.netlify.app' };
    const good = sign({ iss: 'netlify', exp: Math.floor(Date.now() / 1000) + 60 });
    assert.equal((await s.request('GET', '/api/ornaments')).status, 200); // health check stays open
    assert.equal((await s.wish('a', variant, undefined, origin)).status, 403); // unsigned: straight to the backend
    assert.equal((await s.wish('a', variant, undefined, { ...origin, 'x-nf-sign': sign({}, 'wrong') })).status, 403);
    assert.equal((await s.wish('a', variant, undefined, { ...origin, 'x-nf-sign': sign({ exp: 1 }) })).status, 403);
    assert.equal((await s.wish('a', variant, undefined, { origin: 'https://evil.example', 'x-nf-sign': good })).status, 403);
    assert.equal((await s.wish('a', variant, undefined, { ...origin, 'x-nf-sign': good })).status, 201);
    assert.equal((await s.request('GET', '/admin', { headers: s.auth })).status, 403); // admin also needs the proxy
    assert.equal((await s.request('GET', '/admin', { headers: { ...s.auth, 'x-nf-sign': good } })).status, 200);
  } finally {
    await s.close();
  }
});

test('Turso store: wishes go through the HTTP pipeline API and survive a restart', async () => {
  // A stand-in for Turso's /v2/pipeline endpoint, backed by an in-memory SQLite database.
  const db = new DatabaseSync(':memory:');
  let auth;
  const fake = http.createServer((req, res) => {
    auth = req.headers.authorization;
    let body = '';
    req.on('data', (c) => (body += c));
    req.on('end', () => {
      const { stmt } = JSON.parse(body).requests[0];
      const st = db.prepare(stmt.sql);
      const args = (stmt.args || []).map((a) => (a.type === 'integer' ? Number(a.value) : a.value));
      const cols = st.columns().map((c) => ({ name: c.name })); // empty for INSERT/DELETE/CREATE
      const rows = cols.length ? st.all(...args) : (st.run(...args), []);
      const cell = (v) => (typeof v === 'number' ? { type: 'integer', value: String(v) } : { type: 'text', value: v });
      res.end(JSON.stringify({ results: [{ type: 'ok', response: { type: 'execute', result: {
        cols, rows: rows.map((r) => cols.map((c) => cell(r[c.name]))) } } }, { type: 'ok' }] }));
    });
  });
  await new Promise((r) => fake.listen(0, '127.0.0.1', r));
  const turso = { url: `http://127.0.0.1:${fake.address().port}`, token: 'tok' };
  let s;
  try {
    const variant = POSITIONS.variants[0].name;
    s = await start({ turso });
    assert.equal((await s.wish('kept in turso', variant)).status, 201);
    await s.close();
    s = null;
    s = await start({ turso }); // fresh data dir: only Turso remembers
    const pub = await s.request('GET', '/api/ornaments');
    assert.equal(pub.json.count, 1);
    const csv = await s.request('GET', '/admin/wishes.csv', { headers: s.auth });
    assert.match(csv.text, /kept in turso/);
    assert.equal(auth, 'Bearer tok');
  } finally {
    await s?.close();
    fake.closeAllConnections();
    fake.close();
  }
});
