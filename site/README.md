# IKONS Christmas 2026: site and wish-tree server

`server.mjs` is a single-file Node server (version 22.13 or later, no dependencies; wishes are stored in SQLite through the built-in `node:sqlite`). It serves the JSON API, the admin page and the Vite build in `dist/`.

## Run

```sh
# development: API on :8787, Vite dev server proxies /api and /admin to it
ADMIN_PASSWORD=change-me npm run server
npm run dev

# production
npm run build
ADMIN_PASSWORD='long random secret' NODE_ENV=production node server.mjs

# tests
node --test server.test.mjs
```

## Environment

| Variable         | Default      | Meaning |
|------------------|--------------|---------|
| `PORT`           | `8787`       | Port to listen on. |
| `ADMIN_PASSWORD` | unset        | Enables `/admin` (HTTP Basic auth, any username). If it isn't set, `/admin` returns 503 and the server logs a warning at startup. |
| `DATA_DIR`       | `site/data`  | Where `wishes.db` (SQLite, every wish) and `salt` live. Back up both (`sqlite3 wishes.db ".backup copy.db"` is safe while running). An old `wishes.json` is imported automatically on first start. Keep this directory out of git and out of `dist/`. |
| `TURSO_DATABASE_URL`, `TURSO_AUTH_TOKEN` | unset | Keep the wishes on Turso (hosted SQLite, over HTTPS) instead of `DATA_DIR/wishes.db`. For hosts with no persistent disk. |
| `PROXY_SECRET`   | unset        | Accept only requests signed by the Netlify proxy (`x-nf-sign`); the client IP then comes from `x-nf-client-connection-ip`. `GET /api/ornaments` stays open as the health check. |
| `ALLOWED_ORIGINS` | unset       | Comma-separated extra origins allowed to POST and DELETE, such as the Netlify site in front. |
| `TRUST_PROXY`    | unset        | Set to `1` only behind a reverse proxy. The server then takes the client IP from the first `X-Forwarded-For` entry and checks `Origin` against `X-Forwarded-Host` when that header is present. |

Slot data is read from `dist/models/ikons_tree_ornament_positions.json`. If that file is missing, the server uses the copy in `public/models/`.

## Endpoints

- `GET /api/ornaments`: public. Returns `{ capacity, count, ornaments: [{ slot, variant, at }] }` and never includes wish text.
- `POST /api/wish`: takes `{ text, variant }` and returns `201 { slot, variant, at }`. It can also return 400, 403, 409, 413 or 429, each with `{ error }`.
- `GET /admin`: every wish, newest first, with a filter box and a Remove button on each row.
- `GET /admin/wishes.csv`: CSV export.
- `DELETE /admin/wish/:id`: removes a wish and frees its slot.
- Every other path is a static file from `dist/`.

## Deploy: Netlify (site) + Render (wish API)

- **Render (free plan)** runs `server.mjs`: a web service with root directory `site`, start command `node server.mjs` and health check `/api/ornaments`. A free instance has no persistent disk and sleeps after 15 idle minutes (the next visitor waits about a minute), so the wishes live on **Turso** (hosted SQLite, free plan) instead of `wishes.db`.
  - Environment: `TURSO_DATABASE_URL` (`libsql://...`), `TURSO_AUTH_TOKEN`, `ADMIN_PASSWORD`, `PROXY_SECRET`, `ALLOWED_ORIGINS=https://<your-site>.netlify.app` (plus any custom domain, comma-separated), `NODE_VERSION=22`.
  - Without `TURSO_DATABASE_URL` the server uses `DATA_DIR/wishes.db`, as in development.
- **Netlify** builds and serves the site using `../netlify.toml`, which proxies `/api/*` and `/admin*` to Render. Replace `RENDER_HOST` there with the service's `*.onrender.com` host, and set `PROXY_SECRET` in the Netlify site's environment to the same value as on Render.
- With `PROXY_SECRET` set, the backend accepts only requests that carry Netlify's `x-nf-sign` signature (the health check excepted), and it takes the visitor's IP from `x-nf-client-connection-ip`.

## Deploy behind a reverse proxy

Run the server as a single long-lived process, for example under systemd with `Restart=always`. Don't run several instances: every wish lives in one SQLite file (`DATA_DIR/wishes.db`) and the rate limits are kept in memory. Send it `SIGTERM` to stop it. It finishes in-flight requests and pending writes before it exits.

Terminate TLS at the proxy, pass `Host` through unchanged and **overwrite** `X-Forwarded-For`. If the proxy appends to that header, a client can choose the "first entry" itself and get around the rate limits.

```nginx
server {
  listen 443 ssl http2;
  server_name christmas.ikons.example;
  # ssl_certificate ...;

  client_max_body_size 8k;

  location / {
    proxy_pass http://127.0.0.1:8787;
    proxy_set_header Host $host;
    proxy_set_header X-Forwarded-For $remote_addr;   # overwrite, don't append
    proxy_set_header X-Forwarded-Proto $scheme;
  }
}
```

Caddy: `reverse_proxy 127.0.0.1:8787`. By default Caddy passes `Host` through and replaces any `X-Forwarded-For` it gets from untrusted clients.

Start the server with `TRUST_PROXY=1` and bind it to the internal interface only: use a firewall, or keep the port closed to the outside.

## Test links

These query parameters work on any build:

- `?demo=200`: hangs 200 local-only ornaments, so you can see a full tree. Nothing is sent to the server.
- `?finale`: plays the finale right after loading: the wishes fly out of the window, Santa knocks and waves, his sleigh crosses the sky, and the clouds open for the greeting (about 30 s).
- `?finale=20`: starts the finale 20 seconds in (skip ahead; 9.5 = Santa arrives, 21 = the sky).
- `?countdown=30`: sets the countdown to 30 seconds from now, so the finale triggers the same way it will on the night.

The real countdown ends at midnight on 25 December 2026 in each visitor's own time zone.

## Rebuilding the 3D models

The models are generated by the Blender scripts in `../tree/`. Run each command from the project root.

- **Bare web tree, ornament library and slot JSON:** `IKONS_BARE=1 IKONS_WISH_MAX=0.06 IKONS_WISH_MIN=0.04 blender -b -P tree/build_tree.py`
  - This makes 230 wish slots, each ornament about 12 cm across.
  - Smaller values make more, smaller slots.
- **Ornament thumbnails:** `blender -b -P tree/render_thumbs.py`
- **Outdoor night scene behind the window:** `blender -b --factory-startup -P tree/render_backdrop.py` (takes several minutes)
- **Cabin:** `blender -b -P tree/build_cabin.py`
  - Its textures come from `tree/cabin_textures.py`.
- **Rocking chair and sleeping dog:** `blender -b -P tree/build_props.py`
- **Santa (finale):** `blender -b --factory-startup -P tree/build_props.py -- --only santa` → `site/public/models/santa.glb`. It is loaded after the room is up, since only the finale needs it.

Run `npm run build` again afterwards.

Changing the slot layout renumbers the slots. Do it only before any real wishes are stored.
