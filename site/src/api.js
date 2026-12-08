// Thin client for server.mjs. Wish text is write-only from the public site.
export async function getOrnaments() {
  const r = await fetch('/api/ornaments', { cache: 'no-store' });
  if (!r.ok) throw new Error('ornaments ' + r.status);
  return r.json(); // { capacity, count, ornaments: [{ slot, variant, at }] }
}

export async function postWish(text, variant) {
  const r = await fetch('/api/wish', {
    method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ text, variant }),
  });
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw Object.assign(new Error(body.error || 'Something went wrong. Please try again.'), { status: r.status });
  return body; // { slot, variant, at }
}
