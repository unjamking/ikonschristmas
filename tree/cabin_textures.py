"""IKONS Christmas 2026 — procedural PBR textures for the cabin (numpy only, all tileable where they repeat).

Imported by build_cabin.py (inside Blender). Standalone preview:  python3 tree/cabin_textures.py <outdir>
Every generator returns dict(albedo=HxWx3 linear, normal=HxWx3 (0..1 encoded, OpenGL +Y), rough=HxW).
"""
import math
import numpy as np

TAU = 2 * math.pi


# --------------------------------------------------------------------------- helpers
def fft_noise(w, h, beta, sx=1.0, sy=1.0, seed=0):
    """Periodic 1/f^beta noise in [0,1]. sx > 1 smooths along x (streaks run along x)."""
    g = np.random.default_rng(seed)
    F = np.fft.fft2(g.standard_normal((h, w)))
    fx = np.fft.fftfreq(w)[None, :] * w * sx
    fy = np.fft.fftfreq(h)[:, None] * h * sy
    k = np.sqrt(fx ** 2 + fy ** 2)
    k[0, 0] = 1
    out = np.real(np.fft.ifft2(F / k ** beta))
    out -= out.min()
    return out / out.max()


def band_noise(w, h, f0, f1, sx=1.0, sy=1.0, seed=0):
    """Periodic noise restricted to a frequency band (cycles per tile), normalised to [0,1]."""
    g = np.random.default_rng(seed)
    F = np.fft.fft2(g.standard_normal((h, w)))
    fx = np.fft.fftfreq(w)[None, :] * w / sx
    fy = np.fft.fftfreq(h)[:, None] * h / sy
    k = np.sqrt(fx ** 2 + fy ** 2)
    m = np.exp(-((np.log(np.maximum(k, 1e-3)) - math.log(math.sqrt(f0 * f1))) / (0.5 * math.log(f1 / f0) + 1e-6)) ** 2)
    m[0, 0] = 0
    out = np.real(np.fft.ifft2(F * m))
    out -= out.min()
    return out / out.max()


def blur(img, sigma):
    """Periodic gaussian blur via FFT (sigma in px)."""
    h, w = img.shape[:2]
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    G = np.exp(-2 * (math.pi * sigma) ** 2 * (fx ** 2 + fy ** 2))
    if img.ndim == 3:
        return np.stack([np.real(np.fft.ifft2(np.fft.fft2(img[..., c]) * G)) for c in range(img.shape[2])], -1)
    return np.real(np.fft.ifft2(np.fft.fft2(img) * G))


def sample(img, x, y):
    """Bilinear, wrapping. x, y in pixels."""
    h, w = img.shape[:2]
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    x0 %= w
    y0 %= h
    x1, y1 = (x0 + 1) % w, (y0 + 1) % h
    if img.ndim == 3:
        fx, fy = fx[..., None], fy[..., None]
    return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x1] * fx * (1 - fy) + img[y1, x0] * (1 - fx) * fy +
            img[y1, x1] * fx * fy)


def normal_from(hgt, strength):
    """Height (px units * strength) -> tangent-space normal, periodic gradient. Row 0 = top (v = 1)."""
    gx = (np.roll(hgt, -1, 1) - np.roll(hgt, 1, 1)) * 0.5
    gy = (np.roll(hgt, 1, 0) - np.roll(hgt, -1, 0)) * 0.5  # +y up the image
    nx, ny = -gx * strength, -gy * strength
    ln = np.sqrt(nx ** 2 + ny ** 2 + 1)
    return np.stack([nx / ln, ny / ln, 1 / ln], -1) * 0.5 + 0.5


def lerp(a, b, t):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    t = np.asarray(t, np.float64)
    return a + (b - a) * (t[..., None] if t.ndim and a.ndim else t)


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def worley(w, h, nx, ny, seed=0, jitter=1.0):
    """Periodic jittered-grid cells. Returns F1, F2 (in cell units) and cell id."""
    g = np.random.default_rng(seed)
    pts = g.uniform(0.5 - jitter / 2, 0.5 + jitter / 2, (ny, nx, 2))
    ids = g.permutation(nx * ny).reshape(ny, nx)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    cx, cy = xx / w * nx, yy / h * ny
    ix, iy = np.floor(cx).astype(int), np.floor(cy).astype(int)
    F1 = np.full((h, w), 9.0)
    F2 = np.full((h, w), 9.0)
    ID = np.zeros((h, w), int)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            jx, jy = ix + dx, iy + dy
            p = pts[jy % ny, jx % nx]
            d = np.hypot(jx + p[..., 0] - cx, jy + p[..., 1] - cy)
            closer = d < F1
            F2 = np.where(closer, F1, np.minimum(F2, d))
            ID = np.where(closer, ids[jy % ny, jx % nx], ID)
            F1 = np.where(closer, d, F1)
    return F1, F2, ID


def stamp_line(buf, x0, y0, x1, y1, w0, w1, val, mode="min", wrap=True):
    """Anti-aliased tapered segment into a 2D buffer (min/max/add)."""
    h, w = buf.shape
    pad = max(w0, w1) + 2
    xa, xb = int(math.floor(min(x0, x1) - pad)), int(math.ceil(max(x0, x1) + pad))
    ya, yb = int(math.floor(min(y0, y1) - pad)), int(math.ceil(max(y0, y1) + pad))
    yy, xx = np.mgrid[ya:yb, xa:xb].astype(np.float64) + 0.5
    dx, dy = x1 - x0, y1 - y0
    L2 = dx * dx + dy * dy + 1e-9
    t = np.clip(((xx - x0) * dx + (yy - y0) * dy) / L2, 0, 1)
    d = np.hypot(xx - (x0 + t * dx), yy - (y0 + t * dy))
    wid = w0 + (w1 - w0) * t
    a = np.clip(wid / 2 + 0.5 - d, 0, 1)
    if not wrap:
        m = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
    ys, xs = np.arange(ya, yb) % h, np.arange(xa, xb) % w
    sub = buf[np.ix_(ys, xs)]
    if mode == "min":
        sub = np.minimum(sub, 1 - a * (1 - val)) if val < 1 else sub
        new = sub
    elif mode == "max":
        new = np.maximum(sub, a * val)
    else:
        new = sub + a * val
    buf[np.ix_(ys, xs)] = new


def crack_path(rng, x, y, length, ang, wiggle, step=3.0):
    pts = [(x, y)]
    a = ang
    for _ in range(int(length / step)):
        a += rng.normal(0, wiggle)
        a = ang + (a - ang) * 0.85
        x, y = x + math.cos(a) * step, y + math.sin(a) * step
        pts.append((x, y))
    return pts


def draw_crack(depth, color_mask, rng, x, y, length, ang, wmax, wiggle=0.12):
    pts = crack_path(rng, x, y, length, ang, wiggle)
    n = len(pts) - 1
    for i in range(n):
        t0, t1 = i / n, (i + 1) / n
        w0 = wmax * math.sin(math.pi * t0) ** 0.6 + 0.6
        w1 = wmax * math.sin(math.pi * t1) ** 0.6 + 0.6
        stamp_line(depth, *pts[i], *pts[i + 1], w0, w1, 1.0, "max")
        if color_mask is not None:
            stamp_line(color_mask, *pts[i], *pts[i + 1], w0 * 2.2 + 1, w1 * 2.2 + 1, 0.5, "max")


def tint(gray, col):
    return gray[..., None] * np.asarray(col)[None, None, :]


def pack_rough(r):
    """glTF metallicRoughness: G = roughness, B = metal (0). R kept 1 (unused)."""
    r = np.clip(r, 0.03, 1)
    return np.stack([np.ones_like(r), r, np.zeros_like(r)], -1)


# --------------------------------------------------------------------------- peeled logs (wall)
def log_skin(W, H, seed, honey):
    """One row of the log atlas: u (x) runs along the log (tiles), v (y) spans the visible arc."""
    g = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    knots = []
    for _ in range(g.integers(3, 7)):
        knots.append((g.uniform(0, W), g.uniform(H * 0.1, H * 0.9), g.uniform(8, 24)))
    disp = np.zeros((H, W))
    knot_core = np.zeros((H, W))
    knot_ring = np.zeros((H, W))
    knot_halo = np.zeros((H, W))
    kcrack = np.zeros((H, W))
    for kx, ky, kr in knots:
        dx = (xx - kx + W / 2) % W - W / 2
        dy = yy - ky
        ex = dx * 0.4
        d2 = ex ** 2 + dy ** 2
        fall = np.exp(-d2 / (2 * (kr * 3.5) ** 2))
        disp += dy * (kr ** 2 / (d2 + kr ** 2)) * fall * 2.0
        dd = np.sqrt((dx * 0.7) ** 2 + dy ** 2)
        knot_core = np.maximum(knot_core, smooth(kr * 0.9, kr * 0.5, dd))
        knot_ring = np.maximum(knot_ring, smooth(kr * 1.6, kr * 0.95, dd) * (1 - smooth(kr * 0.9, kr * 0.55, dd)))
        knot_halo = np.maximum(knot_halo, np.exp(-(((dx * 0.25) ** 2 + dy ** 2) / (2 * (kr * 2.2) ** 2))))
        for _ in range(g.integers(1, 4)):  # radial checks out of the knot
            a = g.uniform(0, TAU)
            stamp_line(kcrack, kx + math.cos(a) * kr * 0.4, ky + math.sin(a) * kr * 0.4, kx + math.cos(a) * kr * 1.3,
                       ky + math.sin(a) * kr * 1.3, 1.6, 0.6, 1.0, "max")
    wob = (band_noise(W, H, 1, 6, seed=seed + 1) - 0.5) * 30
    gy = yy + disp + wob
    rings = 0.5 + 0.5 * np.sin(TAU * gy / H * 22 + 4 * band_noise(W, H, 2, 12, sx=2, seed=seed + 2))
    late = rings ** 4
    fibre = fft_noise(W, H, 0.9, sx=12, sy=0.7, seed=seed + 3)
    streak = fft_noise(W, H, 1.1, sx=14, sy=1, seed=seed + 4)  # long darker/lighter streaks
    tone = band_noise(W, H, 1, 4, sx=1, sy=0.5, seed=seed + 5)
    mottle = band_noise(W, H, 4, 20, seed=seed + 9)
    bark_n = fft_noise(W, H, 1.3, sx=9, sy=1, seed=seed + 6)
    bark = smooth(0.72, 0.80, bark_n + 0.2 * (fibre - 0.5))
    knife = band_noise(W, H, 5, 18, sx=10, sy=1, seed=seed + 7)  # draw-knife strokes: long shallow grooves
    depth = np.zeros((H, W))
    cmask = np.zeros((H, W))
    rng = np.random.default_rng(seed + 8)
    for _ in range(rng.integers(3, 6)):
        draw_crack(depth, cmask, rng, rng.uniform(0, W), rng.uniform(H * 0.15, H * 0.85), rng.uniform(W * 0.2, W * 0.75),
                   rng.normal(0, 0.02), rng.uniform(2.0, 4.5), 0.05)
    for _ in range(rng.integers(8, 14)):
        draw_crack(depth, None, rng, rng.uniform(0, W), rng.uniform(0, H), rng.uniform(60, 320), rng.normal(0, 0.03),
                   rng.uniform(0.6, 1.3), 0.08)
    depth = np.maximum(depth, kcrack)
    honey = np.array(honey)
    brown = honey * np.array([0.62, 0.52, 0.45])
    col = lerp(brown, honey * 1.1, np.clip(0.25 + 0.75 * tone * 0.6 + 0.6 * (streak - 0.5) + 0.2, 0, 1))
    col *= ((0.86 + 0.24 * fibre) * (1 - 0.22 * late) * (0.92 + 0.16 * mottle))[..., None]
    col = lerp(col, np.array([0.07, 0.04, 0.024]), bark * 0.85)
    col = lerp(col, col * np.array([0.62, 0.52, 0.46]), knot_halo * 0.55)
    col = lerp(col, honey * np.array([0.42, 0.30, 0.22]), knot_ring * 0.85)
    col = lerp(col, np.array([0.035, 0.018, 0.010]), knot_core)
    col *= (1 - 0.35 * cmask)[..., None]
    col = lerp(col, np.array([0.012, 0.008, 0.006]), np.clip(depth * 1.3, 0, 1))
    hgt = (1.6 * knife + 0.45 * fibre + 0.25 * late + 0.5 * streak - 0.6 * bark * fibre + 0.4 * knot_core
           - 3.0 * np.clip(depth, 0, 1) - 0.5 * blur(depth, 2.0))
    rough = 0.52 + 0.14 * fibre + 0.2 * bark + 0.25 * np.clip(depth, 0, 1) - 0.12 * knot_core + 0.08 * (1 - streak)
    return col, hgt, rough


def logs(W=2048, Hrow=512, rows=4):
    honeys = [(0.33, 0.165, 0.065), (0.29, 0.14, 0.055), (0.36, 0.19, 0.080), (0.27, 0.135, 0.06)]
    A, Hh, R = [], [], []
    for r in range(rows):
        a, h, ro = log_skin(W, Hrow, 40 + r * 11, honeys[r % 4])
        A.append(a)
        Hh.append(h)
        R.append(ro)
    A, Hh, R = np.concatenate(A, 0), np.concatenate(Hh, 0), np.concatenate(R, 0)
    return dict(albedo=A, normal=normal_from(Hh, 1.6), rough=R)


# --------------------------------------------------------------------------- chinking
def chinking(W=1024, H=256):
    """u along the gap (tiles), v across (0 = lower log edge, 1 = upper log edge)."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    v = yy / H
    stroke_n = band_noise(W, H, 2, 8, sx=3, sy=1, seed=91)
    trowel = np.abs(((xx / W * 7 + stroke_n * 1.6 + v * 0.6) % 1.0) - 0.5)
    ridge = smooth(0.46, 0.5, trowel)  # little ridge where one trowel stroke overlaps the next
    grit = fft_noise(W, H, 0.55, seed=92)
    lump = fft_noise(W, H, 1.4, sx=1.5, seed=93)
    pits = smooth(0.80, 0.86, fft_noise(W, H, 0.25, seed=94))
    depth = np.zeros((H, W))
    rng = np.random.default_rng(95)
    for _ in range(9):  # shrinkage cracks along the log edges + a few across
        edge = rng.choice([0.12, 0.88])
        draw_crack(depth, None, rng, rng.uniform(0, W), edge * H + rng.normal(0, 4), rng.uniform(80, 400),
                   rng.normal(0, 0.05), rng.uniform(0.8, 1.6), 0.1)
    for _ in range(14):
        draw_crack(depth, None, rng, rng.uniform(0, W), rng.uniform(0.2, 0.8) * H, rng.uniform(15, 60),
                   math.pi / 2 + rng.normal(0, 0.3), rng.uniform(0.6, 1.1), 0.2)
    edge_dirt = 1 - 0.55 * (smooth(0.25, 0.0, v) + smooth(0.75, 1.0, v))
    g = (0.82 + 0.12 * lump + 0.08 * (grit - 0.5)) * edge_dirt * (1 - 0.35 * pits) * (1 - 0.6 * np.clip(depth, 0, 1))
    col = tint(g, (0.40, 0.36, 0.29))
    hgt = 1.2 * lump + 0.25 * grit + 0.5 * ridge - 1.2 * pits - 2.0 * np.clip(depth, 0, 1)
    rough = 0.88 + 0.08 * grit - 0.1 * ridge
    return dict(albedo=col, normal=normal_from(hgt, 2.2), rough=rough)


# --------------------------------------------------------------------------- floor / ceiling boards
def boards(W=2048, H=2048, n=16, seed=3, base=(0.19, 0.095, 0.042), size_m=3.0, nails=True, wear=True):
    """Boards run along v (y). size_m: tile edge in metres. Returns dict + per-board seams for reference."""
    g = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    pw = W / n
    col_i = np.floor(xx / pw).astype(int)
    lx = (xx - col_i * pw) / pw  # 0..1 across the board
    px_per_m = H / size_m
    alb = np.zeros((H, W, 3))
    hgt = np.zeros((H, W))
    rough = np.zeros((H, W))
    fine = fft_noise(W, H, 0.8, sx=0.15, sy=4, seed=seed + 1)  # fibre streaks along y
    mid = fft_noise(W, H, 1.2, sx=0.4, sy=3, seed=seed + 2)
    scratches = np.zeros((H, W))
    seam = np.zeros((H, W))
    nailmap = np.zeros((H, W))
    for c in range(n):
        x0 = int(round(c * pw))
        x1 = int(round((c + 1) * pw))
        y = g.uniform(0, H)
        start = y
        segs = []
        while True:
            L = g.uniform(0.9, 2.6) * px_per_m
            if (y + L) - start >= H - 0.35 * px_per_m:
                segs.append((y, start + H))
                break
            segs.append((y, y + L))
            y += L
        for (s0, s1) in segs:
            sl = (slice(None), slice(x0, x1))
            yl = yy[sl]
            yrel = (yl - s0) % H
            inside = yrel < (s1 - s0)
            tone = g.uniform(0.68, 1.22)
            hue = np.array([1.0, g.uniform(0.92, 1.05), g.uniform(0.85, 1.1)])
            grey = g.uniform(0.0, 0.35)
            pith_x = g.uniform(-0.6, 1.6)
            pith_d = g.uniform(0.3, 1.2)
            tilt = g.uniform(-0.25, 0.25) / px_per_m
            ring_f = g.uniform(55, 110)
            xb = lx[sl]
            r = np.sqrt((xb - pith_x) ** 2 + (pith_d + tilt * yrel) ** 2)
            r = r + 0.09 * (mid[sl] - 0.5) + 0.02 * (fine[sl] - 0.5)
            ringv = 0.5 + 0.5 * np.sin(TAU * r * ring_f / 4)
            late = ringv ** 6
            b = np.array(base) * hue * tone
            b = b * (1 - grey) + b.mean() * grey
            a = b[None, None, :] * (0.82 + 0.3 * fine[sl][..., None]) * (1 - 0.35 * late[..., None])
            # board ends: a little darker from dirt, joint line
            endd = np.minimum(yrel, (s1 - s0) - yrel)
            a *= (1 - 0.25 * smooth(18, 0, endd))[..., None]
            cup = (lx[sl] - 0.5) ** 2  # boards cup a touch
            h_ = 0.5 * fine[sl] + 0.4 * late - 6 * cup
            ro = 0.42 + 0.12 * fine[sl] + 0.08 * late
            m = inside
            alb[sl][m] = a[m]
            hh = hgt[sl]
            hh[m] = h_[m]
            hgt[sl] = hh
            rr = rough[sl]
            rr[m] = ro[m]
            rough[sl] = rr
            # butt joint
            yj = int(s1) % H
            seam[max(yj - 1, 0):yj + 2, x0:x1] = 1
            if nails:
                for yn in np.arange(s0 + 0.08 * px_per_m, s1 - 0.05 * px_per_m, 0.6 * px_per_m):
                    for xn in (x0 + pw * 0.22, x0 + pw * 0.78):
                        yi, xi = int(yn) % H, int(xn)
                        rr_ = 3.2
                        ys = np.arange(yi - 5, yi + 6) % H
                        xs = np.arange(xi - 5, xi + 6) % W
                        Y, X = np.meshgrid(ys, xs, indexing="ij")
                        d = np.hypot(((Y - yn + H / 2) % H - H / 2), X - xn)
                        nailmap[Y, X] = np.maximum(nailmap[Y, X], np.clip(rr_ - d, 0, 1))
        seam[:, x0:x0 + 2] = 1
    seam = np.clip(blur(seam, 0.7) * 1.6, 0, 1)
    rng = np.random.default_rng(seed + 9)
    if wear:
        for _ in range(260):
            x, y = rng.uniform(0, W), rng.uniform(0, H)
            ang = rng.normal(math.pi / 2, 0.5)
            L = rng.uniform(15, 120)
            stamp_line(scratches, x, y, x + math.cos(ang) * L, y + math.sin(ang) * L, 0.9, 0.4, rng.uniform(0.3, 1), "max")
    patina = band_noise(W, H, 3, 14, seed=seed + 11)
    alb *= (0.85 + 0.3 * patina)[..., None]
    alb *= (1 - 0.75 * seam)[..., None]
    alb = lerp(alb, np.array([0.03, 0.03, 0.032]), nailmap * 0.9)
    alb *= (1 + 0.18 * scratches)[..., None]
    hgt = hgt - 4 * seam - 1.5 * nailmap * 0 + 0.6 * nailmap - 0.5 * scratches
    rough = np.clip(rough + 0.45 * seam - 0.15 * nailmap + 0.1 * scratches, 0, 1)
    return dict(albedo=alb, normal=normal_from(blur(hgt, 0.6), 1.4), rough=rough)


# --------------------------------------------------------------------------- hand-hewn beam (mantel, frame, beams)
def hewn(W=2048, H=1024, base=(0.15, 0.08, 0.038), seed=21):
    """u along the beam (tiles), v across. Rows of overlapping adze scallops across the grain, long grain, checks."""
    g = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    # scallops: each a smooth dish ~ 70 x 130 px (along x tighter), laid in overlapping rows
    hs = np.zeros((H, W))
    edge = np.zeros((H, W))
    sw, sh = 70.0, 170.0
    for row in range(int(H / (sh * 0.7)) + 2):
        yc0 = row * sh * 0.7 + g.uniform(-10, 10)
        x = g.uniform(0, sw)
        while x < W + sw:
            w_ = sw * g.uniform(0.6, 1.5)
            h_ = sh * g.uniform(0.6, 1.4)
            xc, yc = x, yc0 + g.uniform(-45, 45)
            dx = ((xx - xc + W / 2) % W - W / 2) / (w_ / 2)
            dy = (yy - yc) / (h_ / 2)
            r2 = dx * dx + dy * dy
            inside = r2 < 1
            dish = np.where(inside, -(1 - r2) * g.uniform(0.7, 1.2), 0.0)
            newer = inside & (dish < hs + 0.15)
            hs = np.where(inside, np.minimum(hs, dish) * 0.55 + dish * 0.45, hs)
            edge = np.maximum(edge, np.where(inside, smooth(0.75, 1.0, r2), 0))
            x += w_ * g.uniform(0.45, 0.95)
    hs = blur(hs, 3.0) * (0.6 + 0.8 * band_noise(W, H, 1, 4, seed=seed + 9))
    wob = (band_noise(W, H, 1, 5, seed=seed + 1) - 0.5) * 40
    rings = 0.5 + 0.5 * np.sin(TAU * (yy + wob) / H * 26 + 3 * band_noise(W, H, 2, 10, sx=3, seed=seed + 2))
    late = rings ** 6 * 0.6
    fibre = fft_noise(W, H, 0.9, sx=12, sy=0.6, seed=seed + 3)
    streak = fft_noise(W, H, 1.1, sx=12, sy=1, seed=seed + 6)
    tone = band_noise(W, H, 1, 5, seed=seed + 4)
    depth = np.zeros((H, W))
    cm = np.zeros((H, W))
    rng = np.random.default_rng(seed + 5)
    for _ in range(8):
        draw_crack(depth, cm, rng, rng.uniform(0, W), rng.uniform(0.1, 0.9) * H, rng.uniform(200, 1000), rng.normal(0, 0.03),
                   rng.uniform(1.5, 4.0), 0.05)
    col = np.array(base)[None, None, :] * (0.72 + 0.4 * tone[..., None]) * (0.8 + 0.4 * streak[..., None])
    col *= ((0.85 + 0.25 * fibre) * (1 - 0.25 * late) * (1.0 + 0.15 * hs))[..., None]  # dish bottoms darker (wax/grime)
    col *= (1 + 0.05 * edge)[..., None]  # ridges between scallops polished lighter
    col *= (1 - 0.3 * cm)[..., None]
    col = lerp(col, np.array([0.01, 0.007, 0.005]), np.clip(depth * 1.3, 0, 1))
    hgt = 3.2 * hs + 0.6 * fibre + 0.3 * late + 0.4 * streak - 3.0 * np.clip(depth, 0, 1)
    rough = 0.5 + 0.1 * fibre - 0.12 * edge + 0.25 * np.clip(depth, 0, 1) - 0.1 * hs
    return dict(albedo=col, normal=normal_from(blur(hgt, 0.7), 1.3), rough=rough)


# --------------------------------------------------------------------------- firewood atlas
def bark_pine(W, H, seed):
    """Pine/spruce firewood bark: small flaky plates, elongated along the log, shallow dark fissures."""
    F1, F2, ID = worley(W, H, 46, 12, seed=seed, jitter=0.95)
    wx = (band_noise(W, H, 4, 16, seed=seed + 4) - 0.5) * 14
    wy = (band_noise(W, H, 4, 16, seed=seed + 5) - 0.5) * 8
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    F1 = sample(F1, xx + wx, yy + wy)
    F2 = sample(F2, xx + wx, yy + wy)
    IDf = sample(np.asarray(ID, float), xx + wx, yy + wy)
    fis = smooth(0.0, 0.16, F2 - F1)
    flake = fft_noise(W, H, 0.7, sx=4, sy=1, seed=seed + 1)
    layers = band_noise(W, H, 10, 40, sx=3, seed=seed + 2)
    plate_tone = (np.floor(IDf) * 0.61803) % 1.0
    g = (0.6 + 0.4 * flake) * (0.8 + 0.3 * plate_tone) * (0.85 + 0.3 * layers)
    plate_col = lerp(np.array([0.085, 0.065, 0.05]), np.array([0.15, 0.095, 0.06]), plate_tone)
    col = lerp(np.array([0.035, 0.026, 0.02]), plate_col * g[..., None], 0.35 + 0.65 * fis)
    hgt = 2.5 * fis + 0.8 * flake + 0.6 * layers
    rough = 0.9 - 0.05 * fis
    return col, hgt, rough


def bark_birch(W, H, seed):
    g = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    paper = fft_noise(W, H, 1.0, sx=0.3, sy=3, seed=seed + 1)  # papery bands around the trunk (vary along x)
    col = lerp(np.array([0.40, 0.39, 0.35]), np.array([0.60, 0.58, 0.53]), paper)
    col *= (0.85 + 0.2 * fft_noise(W, H, 1.2, seed=seed + 4))[..., None]
    len_m = np.zeros((H, W))
    for _ in range(260):  # dark horizontal lenticels (around the trunk = along y here)
        x, y = g.uniform(0, W), g.uniform(0, H)
        L = g.uniform(12, 55)
        stamp_line(len_m, x, y, x + g.normal(0, 1.5), y + L * 0.5, g.uniform(2.0, 4.5), 1.2, g.uniform(0.6, 1), "max")
    blotch = smooth(0.72, 0.8, fft_noise(W, H, 1.4, seed=seed + 2))
    dark = np.clip(len_m + blotch, 0, 1)
    col = lerp(col, np.array([0.03, 0.025, 0.022]), dark * 0.9)
    peel = smooth(0.8, 0.86, fft_noise(W, H, 1.1, sx=0.5, sy=2, seed=seed + 3))
    col = lerp(col, np.array([0.38, 0.22, 0.13]), peel * 0.6)
    hgt = -1.5 * len_m + 0.4 * paper + 0.6 * peel
    rough = 0.55 + 0.2 * dark
    return col, hgt, rough


def end_grain(S, seed, wood=(0.42, 0.29, 0.16), bark_col=(0.05, 0.035, 0.025), birch=False):
    g = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float64) + 0.5
    cx, cy = S / 2 + g.normal(0, S * 0.05), S / 2 + g.normal(0, S * 0.05)
    dx, dy = xx - cx, yy - cy
    r = np.hypot(dx, dy) / (S / 2)
    th = np.arctan2(dy, dx)
    wob = 0.03 * np.sin(th * 3 + g.uniform(0, 6)) + 0.02 * np.sin(th * 7 + g.uniform(0, 6))
    rr = r + wob * r
    nring = g.uniform(14, 28)
    ring_pos = rr ** 0.8 * nring  # rings get narrower outward
    rings = 0.5 + 0.5 * np.cos(TAU * ring_pos)
    late = rings ** 4
    edge = 0.93 + 0.02 * np.sin(th * 9)
    bark = smooth(edge - 0.01, edge + 0.02, rr)
    sap = smooth(0.55, 0.85, rr) * (1 - bark)
    saw = fft_noise(S, S, 1.0, sx=6, sy=0.3, seed=seed + 1)  # saw marks
    col = np.array(wood)[None, None] * (0.85 + 0.25 * saw[..., None]) * (1 - 0.35 * late[..., None])
    col = col * (1 + 0.15 * sap[..., None]) * (1 - 0.25 * smooth(0.2, 0.0, rr)[..., None])
    depth = np.zeros((S, S))
    for _ in range(g.integers(1, 4)):  # radial checks
        a = g.uniform(0, TAU)
        L = g.uniform(0.3, 0.85) * S / 2
        draw_crack(depth, None, g, cx + math.cos(a) * L * 0.05, cy + math.sin(a) * L * 0.05, L, a, g.uniform(2, 4), 0.06)
    col = lerp(col, np.array([0.02, 0.012, 0.008]), np.clip(depth, 0, 1))
    col = lerp(col, np.array(bark_col), bark)
    if birch:
        col = lerp(col, np.array([0.55, 0.53, 0.48]), smooth(edge - 0.005, edge + 0.01, rr) * (1 - smooth(1.0, 1.02, rr)))
    outside = smooth(0.995, 1.01, rr)
    col = lerp(col, np.array([0.03, 0.02, 0.015]), outside)
    hgt = 0.6 * saw - 0.3 * late - 2.5 * np.clip(depth, 0, 1) + 1.5 * bark
    rough = 0.75 + 0.1 * late + 0.1 * bark
    return col, hgt, rough


def split_face(W, H, seed):
    fibre = fft_noise(W, H, 0.8, sx=12, sy=0.5, seed=seed)
    torn = fft_noise(W, H, 1.3, sx=4, sy=1, seed=seed + 1)
    col = lerp(np.array([0.30, 0.20, 0.11]), np.array([0.50, 0.37, 0.22]), fibre * 0.6 + torn * 0.4)
    hgt = 2.0 * torn + 1.0 * fibre
    return col, hgt, 0.85 - 0.1 * fibre


def firewood(W=2048, H=1024):
    """Atlas: rows 0..255 pine bark, 256..511 birch bark, 512..767 split face, 768..1023 eight end-grain disks."""
    A = np.zeros((H, W, 3))
    Hh = np.zeros((H, W))
    R = np.zeros((H, W))
    c, h, r = bark_pine(W, 256, 61)
    A[0:256], Hh[0:256], R[0:256] = c, h, r
    c, h, r = bark_birch(W, 256, 62)
    A[256:512], Hh[256:512], R[256:512] = c, h, r
    c, h, r = split_face(W, 256, 63)
    A[512:768], Hh[512:768], R[512:768] = c, h, r
    for i in range(8):
        birch = i in (2, 6)
        wood = [(0.45, 0.31, 0.17), (0.38, 0.25, 0.13), (0.50, 0.40, 0.26), (0.33, 0.22, 0.12)][i % 4]
        c, h, r = end_grain(256, 70 + i, wood, birch=birch)
        A[768:1024, i * 256:(i + 1) * 256], Hh[768:1024, i * 256:(i + 1) * 256], R[768:1024, i * 256:(i + 1) * 256] = c, h, r
    return dict(albedo=A, normal=normal_from(Hh, 1.4), rough=R)


# --------------------------------------------------------------------------- fieldstone + grout
def stone(S=1024, seed=31):
    grain = fft_noise(S, S, 0.35, seed=seed)
    mid = fft_noise(S, S, 1.1, seed=seed + 1)
    big = fft_noise(S, S, 1.7, seed=seed + 2)
    g = np.random.default_rng(seed + 3)
    speck = (g.random((S, S)) > 0.985).astype(float)
    speck = np.clip(blur(speck, 0.8) * 4, 0, 1)
    light = (g.random((S, S)) > 0.992).astype(float)
    light = np.clip(blur(light, 1.0) * 5, 0, 1)
    vein = np.zeros((S, S))
    for _ in range(5):
        draw_crack(vein, None, g, g.uniform(0, S), g.uniform(0, S), g.uniform(150, 600), g.uniform(0, TAU),
                   g.uniform(1.5, 4), 0.15)
    pits = smooth(0.78, 0.84, fft_noise(S, S, 0.5, seed=seed + 4))
    gray = (0.48 + 0.18 * mid + 0.14 * (grain - 0.5) + 0.12 * (big - 0.5)) * (1 - 0.55 * speck) * (1 - 0.3 * pits)
    gray = gray + 0.25 * light + 0.12 * np.clip(blur(vein, 0.8), 0, 1)
    col = np.stack([gray * 1.02, gray, gray * 0.95], -1)
    hgt = 2.0 * big + 1.2 * mid + 0.5 * grain - 1.2 * pits + 0.4 * vein
    rough = 0.78 + 0.1 * grain - 0.12 * light - 0.1 * vein
    return dict(albedo=np.clip(col, 0, 1), normal=normal_from(blur(hgt, 0.5), 2.5), rough=rough)


def grout(S=512, seed=33):
    sand = fft_noise(S, S, 0.3, seed=seed)
    lump = fft_noise(S, S, 1.2, seed=seed + 1)
    g = np.random.default_rng(seed + 2)
    peb = np.clip(blur((g.random((S, S)) > 0.995).astype(float), 1.2) * 6, 0, 1)
    gray = (0.30 + 0.08 * lump + 0.08 * (sand - 0.5)) * (1 + 0.4 * peb)
    col = np.stack([gray * 1.05, gray, gray * 0.9], -1)
    hgt = 1.0 * lump + 0.6 * sand + 1.0 * peb
    return dict(albedo=col, normal=normal_from(hgt, 3.0), rough=0.92 - 0.05 * peb)


# --------------------------------------------------------------------------- textiles
def nordic_rug(W=2048, H=1280):
    cream, red, green = np.array([0.56, 0.49, 0.37]), np.array([0.30, 0.022, 0.026]), np.array([0.022, 0.085, 0.045])
    cell = 16
    gx, gy = W // cell, H // cell
    mask = np.zeros((gy, gx), int)
    for b in (2, 3, gy - 4, gy - 3):
        mask[b, :] = 1
    for b in (5, gy - 6):
        mask[b, ::2] = 2
    star = ["...X...X...", "....X.X....", "X...XXX...X", ".X.XX.XX.X.", "..XX...XX..", "XXX.....XXX",
            "..XX...XX..", ".X.XX.XX.X.", "X...XXX...X", "....X.X....", "...X...X..."]
    S = np.array([[c == "X" for c in r] for r in star], int)
    cy_ = gy // 2
    for k, cx_ in enumerate(range(10, gx - 8, 16)):
        mask[cy_ - 5:cy_ + 6, cx_ - 5:cx_ + 6][S == 1] = 1 if k % 2 == 0 else 2
    for cx_ in range(4, gx - 2, 4):
        for r in (9, gy - 10):
            mask[r, cx_] = 2
            mask[r - 1, cx_ - 1:cx_ + 2:2] = 2
            mask[r + 1, cx_ - 1:cx_ + 2:2] = 2
    g = np.random.default_rng(7)
    jit = 1 + 0.08 * g.standard_normal((gy, gx, 1))  # yarn dye lot / stitch variation
    cols = np.stack([cream, red, green])[mask] * jit
    big = np.kron(cols, np.ones((cell, cell, 1)))[:H, :W]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    lx, ly = (xx % cell) / cell, (yy % cell) / cell
    # knit "V": two slanted loops per stitch
    vst = np.clip(1 - np.abs(np.abs(lx - 0.5) * 2 - (1 - ly)) * 2.2, 0, 1)
    loops = 0.55 + 0.45 * np.sin(math.pi * np.clip(np.abs(lx - 0.5) * 2, 0, 1)) * np.sin(math.pi * ly)
    fuzz = fft_noise(W, H, 0.5, seed=8)
    wear = fft_noise(W, H, 1.8, seed=9)
    lum = (0.78 + 0.22 * loops) * (0.9 + 0.12 * fuzz) * (0.88 + 0.2 * wear)
    yv, xv = yy / H, xx / W
    dirt = 1 - 0.12 * np.exp(-(((xv - 0.5) / 0.3) ** 2 + ((yv - 0.5) / 0.35) ** 2))
    col = big * (lum * dirt)[..., None]
    hgt = 1.6 * loops + 0.8 * vst + 0.6 * fuzz
    return dict(albedo=col, normal=normal_from(hgt, 1.2), rough=np.full((H, W), 0.95))


def knit(S=512, base=(0.28, 0.018, 0.022), band=(0.58, 0.52, 0.42)):
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float64)
    cell = 16
    lx, ly = (xx % cell) / cell, (yy % cell) / cell
    loops = 0.5 + 0.5 * np.sin(math.pi * np.clip(np.abs(lx - 0.5) * 2, 0, 1)) * np.sin(math.pi * ly)
    vst = np.clip(1 - np.abs(np.abs(lx - 0.5) * 2 - (1 - ly)) * 2.2, 0, 1)
    img = np.ones((S, S, 3)) * np.array(base)
    bandm = (yy > S * 0.30) & (yy < S * 0.42)
    pat = (((xx // cell) + (yy // cell)) % 4 == 0) & bandm
    img[bandm & ~pat] = np.array(band) * 0.4 + np.array(base) * 0.6
    img[pat] = band
    fuzz = fft_noise(S, S, 0.5, seed=12)
    img *= ((0.7 + 0.3 * loops) * (0.9 + 0.15 * fuzz))[..., None]
    return dict(albedo=img, normal=normal_from(1.5 * loops + 0.7 * vst + 0.5 * fuzz, 1.4), rough=np.full((S, S), 0.95))


def wrap_paper(T=512):
    """2x2 atlas: tartan, red + gold dots, kraft + red stripes, deep green + cream stars; normal = creases."""
    yy, xx = np.mgrid[0:T, 0:T]
    tiles = []
    t1 = np.ones((T, T, 3)) * np.array([0.22, 0.018, 0.022])
    b = ((xx // 32) % 4 == 0) | ((yy // 32) % 4 == 0)
    t1[b] = np.array([0.02, 0.06, 0.035])
    t1[((xx % 128) < 4) | ((yy % 128) < 4)] = np.array([0.50, 0.40, 0.18])
    tiles.append(t1)
    t2 = np.ones((T, T, 3)) * np.array([0.27, 0.012, 0.018])
    d = (((xx + (yy // 48 % 2) * 24) % 48 - 24) ** 2 + (yy % 48 - 24) ** 2) < 36
    t2[d] = np.array([0.70, 0.48, 0.18])
    tiles.append(t2)
    k = 0.85 + 0.15 * fft_noise(T, T, 0.9, seed=11)
    t3 = np.stack([k * 0.28, k * 0.16, k * 0.075], -1)
    t3[(xx % 96) < 6] = np.array([0.30, 0.02, 0.03])
    tiles.append(t3)
    t4 = np.ones((T, T, 3)) * np.array([0.015, 0.055, 0.032])
    cx, cy = (xx + (yy // 64 % 2) * 32) % 64 - 32, yy % 64 - 32
    t4[((np.abs(cx) < 2) & (np.abs(cy) < 10)) | ((np.abs(cy) < 2) & (np.abs(cx) < 10)) |
       ((np.abs(np.abs(cx) - np.abs(cy)) < 2) & (np.abs(cx) < 6))] = np.array([0.55, 0.50, 0.38])
    tiles.append(t4)
    alb = np.concatenate([np.concatenate(tiles[:2], 1), np.concatenate(tiles[2:], 1)], 0)
    S = 2 * T
    g = np.random.default_rng(13)
    crease = np.zeros((S, S))
    for _ in range(70):
        x, y = g.uniform(0, S), g.uniform(0, S)
        a = g.uniform(0, TAU)
        L = g.uniform(20, 140)
        stamp_line(crease, x, y, x + math.cos(a) * L, y + math.sin(a) * L, 1.2, 0.5, g.uniform(0.3, 1), "max")
    wr = fft_noise(S, S, 1.6, seed=14)
    hgt = 2.5 * wr - 1.5 * crease
    alb = alb * (0.92 + 0.1 * wr[..., None]) * (1 - 0.12 * crease[..., None])
    return dict(albedo=alb, normal=normal_from(hgt, 1.2), rough=0.5 + 0.15 * wr + 0.15 * crease)


def frost(T=512):
    """Frost creeping in from the pane corners: dendritic feathers, very subtle."""
    g = np.random.default_rng(17)
    yy, xx = np.mgrid[0:T, 0:T].astype(np.float64) / T
    edge = np.minimum(np.minimum(xx, 1 - xx), np.minimum(yy, 1 - yy))
    corner = np.minimum.reduce([np.hypot(xx, yy), np.hypot(1 - xx, yy), np.hypot(xx, 1 - yy), np.hypot(1 - xx, 1 - yy)])
    n = fft_noise(T, T, 1.0, seed=18)
    cover = np.clip((0.10 - edge * 0.9 - corner * 0.22 + 0.06 * (n - 0.5)) * 9, 0, 1)
    feathers = np.zeros((T, T))
    for _ in range(140):  # little fern strokes growing inward from the corners/edges
        side = g.integers(4)
        t = g.uniform(0, 1) ** 2
        if side == 0:
            x, y, a = t * T * 0.5 if g.random() < 0.5 else T - t * T * 0.5, 1, math.pi / 2
        elif side == 1:
            x, y, a = t * T * 0.5 if g.random() < 0.5 else T - t * T * 0.5, T - 1, -math.pi / 2
        elif side == 2:
            x, y, a = 1, t * T * 0.5 if g.random() < 0.5 else T - t * T * 0.5, 0.0
        else:
            x, y, a = T - 1, t * T * 0.5 if g.random() < 0.5 else T - t * T * 0.5, math.pi
        a += g.normal(0, 0.5)
        L = g.uniform(15, 70) * (1.2 - t)
        pts = crack_path(g, x, y, L, a, 0.15, 2.0)
        for i in range(len(pts) - 1):
            stamp_line(feathers, *pts[i], *pts[i + 1], 1.1, 0.8, 0.7, "max", wrap=False)
            if i % 2 == 0:
                for s in (-1, 1):
                    bx, by = pts[i]
                    ba = a + s * 0.9
                    bl = (len(pts) - i) * 0.7 + 2
                    stamp_line(feathers, bx, by, bx + math.cos(ba) * bl, by + math.sin(ba) * bl, 0.8, 0.4, 0.5, "max",
                               wrap=False)
    a = np.clip(cover * 0.45 + feathers * 0.35 * smooth(0.25, 0.05, edge), 0, 0.6)
    a += smooth(0.06, 0.0, 1 - yy) * 0.25  # rime along the bottom rail
    return np.ones((T, T, 3)) * np.array([0.80, 0.84, 0.90]), np.clip(a, 0, 0.7)


ALL = dict(logs=logs, chinking=chinking, boards=boards, hewn=hewn, firewood=firewood, stone=stone, grout=grout,
           rug=nordic_rug, knit=knit, paper=wrap_paper)


if __name__ == "__main__":  # preview with system python: python3 tree/cabin_textures.py outdir [names...]
    import sys, os, time
    from PIL import Image

    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    names = sys.argv[2:] or list(ALL)

    def srgb(x):
        x = np.clip(x, 0, 1)
        return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055)

    for nm in names:
        t = time.time()
        d = ALL[nm]()
        Image.fromarray((srgb(d["albedo"]) * 255).astype(np.uint8)).save(f"{out}/{nm}_albedo.png")
        Image.fromarray((np.clip(d["normal"], 0, 1) * 255).astype(np.uint8)).save(f"{out}/{nm}_normal.png")
        Image.fromarray((np.clip(d["rough"], 0, 1) * 255).astype(np.uint8)).save(f"{out}/{nm}_rough.png")
        print(nm, round(time.time() - t, 1), "s", flush=True)


# --------------------------------------------------------------------------- decor (detail pass)
def planed_wood(W=1024, H=512, base=(0.42, 0.25, 0.12), seed=41):
    """Smooth planed / varnished pine: u along the grain. Light so vertex colour can stain it darker."""
    g = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    warp = fft_noise(W, H, 1.6, sx=6, seed=seed) * 40
    rings = np.sin((yy + warp) / H * TAU * 14 + 3 * fft_noise(W, H, 1.8, sx=3, seed=seed + 1))
    late = np.clip((rings - 0.55) / 0.45, 0, 1) ** 1.5
    pores = band_noise(W, H, 60, 200, sx=8, seed=seed + 2)
    blot = fft_noise(W, H, 2.0, seed=seed + 3)
    k = 0.86 + 0.22 * blot - 0.30 * late - 0.08 * (pores > 0.62)
    col = tint(k, base) * np.array([1.0, 0.97, 0.92])[None, None]
    hgt = -0.6 * late - 0.4 * (pores > 0.62) + 0.3 * blot
    rough = 0.42 + 0.12 * late + 0.1 * (1 - blot)
    return dict(albedo=np.clip(col, 0, 1), normal=normal_from(blur(hgt, 0.8), 0.9), rough=rough)


def plaid(T=512, seed=43):
    """Woollen tartan (red / green / black / cream), 2/2 twill, fuzz. Tiles; 2 setts per tile."""
    red, grn, blk, crm = (0.33, 0.02, 0.025), (0.025, 0.075, 0.04), (0.012, 0.012, 0.016), (0.62, 0.55, 0.40)
    half_sett = [(red, 26), (blk, 6), (red, 4), (grn, 18), (crm, 3), (grn, 6), (blk, 1)]
    seq = []
    for c_, w_ in half_sett + half_sett[::-1]:
        seq += [c_] * w_
    seq = np.array(seq)                       # 128 px sett
    reps = T // len(seq) + 1
    stripe = np.tile(seq, (reps, 1))[:T]
    yy, xx = np.mgrid[0:T, 0:T]
    warp = stripe[xx]
    weft = stripe[yy]
    tw = ((xx + yy) // 2) % 2 == 0            # 2/2 twill diagonal
    col = np.where(tw[..., None], warp, weft)
    thread = 0.5 + 0.5 * np.cos(np.where(tw, xx, yy) * math.pi)
    fuzz = fft_noise(T, T, 1.2, seed=seed)
    col = col * (0.78 + 0.22 * thread[..., None]) * (0.85 + 0.3 * fuzz[..., None])
    col = blur(col, 0.7)
    hgt = 0.6 * thread + 0.4 * (((xx + yy) % 4) < 2) + 0.5 * fuzz
    return dict(albedo=np.clip(col, 0, 1), normal=normal_from(blur(hgt, 0.6), 1.2), rough=np.full((T, T), 0.97))


def wicker(T=512, seed=44):
    """Willow basket weave: horizontal weavers over/under vertical stakes. u around, v up; tiles."""
    yy, xx = np.mgrid[0:T, 0:T].astype(np.float64)
    rh, sp = T / 24, T / 16                   # weaver height, stake spacing
    row = np.floor(yy / rh)
    fy = (yy % rh) / rh
    prof = np.sin(fy * math.pi) ** 0.6
    over = np.cos((xx / sp + row) * math.pi)  # +1 in front of the stake, -1 behind
    over = np.tanh(over * 3.0)
    hgt = prof * (0.55 + 0.45 * over)
    gap = 1 - prof * (0.75 + 0.25 * over)
    fib = band_noise(T, T, 40, 160, sx=6, seed=seed)
    tone = fft_noise(T, T, 1.6, seed=seed + 1)
    rowtone = np.random.default_rng(seed).uniform(0.8, 1.15, 64)[row.astype(int) % 64]
    k = (0.45 + 0.55 * hgt) * (0.8 + 0.35 * fib) * rowtone * (0.85 + 0.3 * tone)
    col = tint(k, (0.42, 0.27, 0.12)) * (1 - 0.75 * gap ** 3)[..., None]
    return dict(albedo=np.clip(col, 0, 1), normal=normal_from(blur(hgt + 0.15 * fib, 0.8), 2.2),
                rough=0.7 + 0.15 * gap)


def _landscape(S, seed, night=False):
    g = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float64) / S
    x1 = xx[0]

    def ridge(base, amp, oct_):
        h = np.zeros(S)
        for o in range(oct_):
            f = 2 ** o * 2
            h += amp / (o + 1) ** 1.3 * np.sin(x1 * f * TAU / 2 + g.uniform(0, TAU))
        return base + h

    if night:
        top, hor, mnt, hill, snow = (0.01, 0.015, 0.05), (0.10, 0.12, 0.22), (0.05, 0.06, 0.11), (0.03, 0.035, 0.06), (0.30, 0.34, 0.45)
    else:
        top, hor, mnt, hill, snow = (0.10, 0.17, 0.32), (0.75, 0.48, 0.30), (0.20, 0.22, 0.34), (0.12, 0.13, 0.20), (0.80, 0.80, 0.85)
    t = np.clip(yy / 0.62, 0, 1)
    img = lerp(np.array(top) * np.ones((S, S, 3)), np.array(hor) * np.ones((S, S, 3)), t ** 1.4)
    if night:
        st = g.random((S, S)) > 0.9985
        img[st & (yy < 0.5)] = 0.8
        d = np.hypot(xx - 0.72, yy - 0.18)
        img = img + (np.clip((0.06 - d) / 0.004, 0, 1)[..., None] * 0.9 + np.exp(-d / 0.08)[..., None] * 0.15) * np.array([1, 0.97, 0.85])
    r1 = ridge(0.45, 0.06, 5)[None]
    m = yy > r1
    snowcap = np.clip(1 - (yy - r1) / 0.05, 0, 1) * (np.sin(xx * 90) * 0.5 + 0.5 > 0.3)
    img[m] = lerp(np.array(mnt), np.array(snow) * 0.9, 0.0)
    img = np.where(m[..., None], lerp(np.array(mnt) * np.ones((S, S, 3)), np.array(snow) * np.ones((S, S, 3)), snowcap * 0.6), img)
    r2 = ridge(0.58, 0.03, 4)[None]
    img = np.where((yy > r2)[..., None], np.array(hill), img)
    r3 = ridge(0.70, 0.015, 3)[None]
    sn = (yy > r3)
    shade = 0.75 + 0.25 * np.clip((yy - r3) / 0.3, 0, 1)
    img = np.where(sn[..., None], np.array(snow) * shade[..., None], img)
    # pines (smaller further back), drawn back to front
    trees = sorted([(g.uniform(0, 1), g.uniform(0.6, 0.98)) for _ in range(38)], key=lambda q: q[1])
    for (tx, ty) in trees:
        if 0.35 < tx < 0.62 and ty > 0.8:
            continue  # leave room for the cabin
        h = 0.05 + 0.45 * (ty - 0.6) ** 1.2
        w = h * 0.32
        inside = (yy < ty) & (yy > ty - h)
        s = np.clip((ty - yy) / h, 0, 1)
        tier = (s * 4) % 1
        half = w * (1 - s) * (0.55 + 0.45 * (1 - tier))
        tr = inside & (np.abs(xx - tx) < half)
        col = np.array((0.02, 0.05, 0.035)) if not night else np.array((0.01, 0.015, 0.02))
        lit = tr & (xx - tx < -half * 0.2) & (tier > 0.7)
        img[tr] = col
        img[lit] = np.array(snow) * 0.85
    # little cabin with a lit window
    cx_, cy_ = 0.48, 0.86
    body = (np.abs(xx - cx_) < 0.07) & (yy < cy_) & (yy > cy_ - 0.06)
    roof = (yy < cy_ - 0.06) & (yy > cy_ - 0.06 - 0.05 * (1 - np.abs(xx - cx_) / 0.09)) & (np.abs(xx - cx_) < 0.09)
    img[body] = np.array((0.12, 0.05, 0.025))
    img[roof] = np.array(snow) * 0.95
    win = (np.abs(xx - cx_ - 0.02) < 0.012) & (np.abs(yy - cy_ + 0.03) < 0.012)
    img[win] = np.array((1.0, 0.62, 0.22))
    glow = np.exp(-np.hypot(xx - cx_ - 0.02, yy - cy_ + 0.03) / 0.03) * 0.25
    img = img + glow[..., None] * np.array((1.0, 0.55, 0.2))
    return np.clip(img, 0, 1)


def _clock_face(S, seed):
    g = np.random.default_rng(seed)
    yy, xx = (np.mgrid[0:S, 0:S].astype(np.float64) + 0.5) / S * 2 - 1
    r = np.hypot(xx, yy)
    ang = np.arctan2(xx, -yy)  # 0 at 12, clockwise
    age = fft_noise(S, S, 1.8, seed=seed)
    img = tint(0.9 + 0.12 * age - 0.18 * r ** 4, (0.74, 0.66, 0.48))
    ink = np.zeros((S, S))
    px = 2.0 / S
    for rr in (0.80, 0.86):
        ink = np.maximum(ink, np.clip(1 - np.abs(r - rr) / (1.2 * px), 0, 1))
    for i in range(60):
        a = i * TAU / 60
        da = np.abs(((ang - a + math.pi) % TAU) - math.pi) * r
        w = 2.6 * px if i % 5 == 0 else 1.2 * px
        ink = np.maximum(ink, ((da < w) & (r > 0.80) & (r < 0.86)).astype(float))
    # roman numerals, upright towards the rim
    glyphs = {"I": [((0, 0), (0, 1))], "V": [((-0.3, 1), (0, 0)), ((0, 0), (0.3, 1))],
              "X": [((-0.3, 0), (0.3, 1)), ((-0.3, 1), (0.3, 0))]}
    nums = ["XII", "I", "II", "III", "IIII", "V", "VI", "VII", "VIII", "IX", "X", "XI"]
    gh = 0.15
    for i, s_ in enumerate(nums):
        a = i * TAU / 12
        up = np.array((math.sin(a), -math.cos(a)))
        rt = np.array((math.cos(a), math.sin(a)))
        centre = up * 0.63
        widths = [0.6 if c_ != "I" else 0.25 for c_ in s_]
        total = sum(widths) * gh
        xo = -total / 2
        for c_, wc in zip(s_, widths):
            gx = xo + wc * gh / 2
            for (p0, p1) in glyphs[c_]:
                a0 = centre + rt * (gx + p0[0] * gh) + up * ((p0[1] - 0.5) * gh)
                a1 = centre + rt * (gx + p1[0] * gh) + up * ((p1[1] - 0.5) * gh)
                d = a1 - a0
                t = np.clip(((xx - a0[0]) * d[0] + (yy - a0[1]) * d[1]) / (d @ d), 0, 1)
                dist = np.hypot(xx - a0[0] - t * d[0], yy - a0[1] - t * d[1])
                ink = np.maximum(ink, np.clip(1 - (dist - 0.012) / px, 0, 1))
            for zz in (0.0, 1.0):  # serifs
                pass
            xo += wc * gh
    img = img * (1 - 0.92 * ink[..., None])
    img = img * (1 - 0.35 * np.clip((r - 0.93) / 0.07, 0, 1))[..., None]
    return np.clip(img, 0, 1)


def prints(S=512, seed=45):
    """2x2 atlas: [winter print, sepia photo / clock face, night print]. Paper grain, mat, foxing."""
    paper = 0.93 + 0.07 * fft_noise(S, S, 1.0, seed=seed)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float64) / S
    edge = np.minimum(np.minimum(xx, 1 - xx), np.minimum(yy, 1 - yy))
    mat_ = np.array((0.70, 0.64, 0.50))

    def matted(img, m=0.08):
        inner = edge > m
        out = np.where(inner[..., None], img * paper[..., None], mat_ * paper[..., None])
        fox = fft_noise(S, S, 2.2, seed=seed + 7)
        return out * (1 - 0.12 * np.clip((fox - 0.7) / 0.3, 0, 1))[..., None]

    p0 = matted(_landscape(S, seed + 1))
    lum = _landscape(S, seed + 2) @ np.array((0.3, 0.55, 0.15))
    grain = fft_noise(S, S, 0.3, seed=seed + 3)
    sep = tint(np.clip(lum * 1.15 + 0.06 * (grain - 0.5), 0, 1), (1.0, 0.78, 0.52))
    sep = sep * (1 - 0.35 * np.clip(1 - edge / 0.25, 0, 1) ** 2)[..., None]
    p1 = np.where((edge > 0.05)[..., None], sep, np.array((0.80, 0.76, 0.66)) * paper[..., None])
    p2 = _clock_face(S, seed + 4)
    p3 = matted(_landscape(S, seed + 5, night=True), 0.1)
    top = np.concatenate([p0, p1], 1)
    bot = np.concatenate([p2, p3], 1)
    return dict(albedo=np.concatenate([top, bot], 0))
