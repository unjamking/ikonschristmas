"""IKONS Christmas 2026 — the cabin around the tree.

Run:  blender -b --factory-startup -P tree/build_cabin.py
Out:  site/public/models/cabin.glb  (+ dist/ikons_cabin.blend)

Blender Z-up, metres. The tree stands at TREE_POS. Named empties (Anchor_*) tell the website where
the live effects go (fire, candles, garland, wreath). Seeded: same SEED -> same cabin.
"""
import bpy, bmesh, math, random, os
import numpy as np
from mathutils import Vector, Matrix, noise

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "site", "public", "models")
TEX = os.path.join(ROOT, "dist", "cabin_textures")
os.makedirs(OUT, exist_ok=True)
os.makedirs(TEX, exist_ok=True)

SEED = 1225
rng = random.Random(SEED)
UP = Vector((0, 0, 1))

ROOM_X = 3.8          # half width
BACK_Y = 2.3          # inner face of the back wall
FRONT_Y = -3.4        # side walls run to here (camera sits around y = -4.5, outside the room box)
CEIL = 3.4
LOG_R = 0.13
LOG_STEP = 0.235
TREE_POS = Vector((-0.55, 0.35, 0.0))
WIN = dict(x0=-2.35, x1=-0.75, z0=0.85, z1=2.5)
FIRE = dict(x0=0.95, x1=2.65, front=1.92, ox0=1.38, ox1=2.22, oz0=0.30, oz1=1.0)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
COL = bpy.data.collections.new("IKONS_Cabin")
scene.collection.children.link(COL)
ROOT_OB = bpy.data.objects.new("IKONS_Cabin", None)
COL.objects.link(ROOT_OB)


def add(name, data, matrix=None, parent=ROOT_OB):
    ob = bpy.data.objects.new(name, data)
    COL.objects.link(ob)
    ob.parent = parent
    if matrix is not None:
        ob.matrix_basis = matrix
    return ob


def anchor(name, loc):
    return add(name, None, Matrix.Translation(loc))


# --------------------------------------------------------------------------- textures (numpy, tileable)
def fft_noise(n, m, beta, sx, sy, seed):
    g = np.random.default_rng(seed)
    F = np.fft.fft2(g.standard_normal((m, n)))
    fx = np.fft.fftfreq(n)[None, :] * n / max(n, m) * sx
    fy = np.fft.fftfreq(m)[:, None] * m / max(n, m) * sy
    k = np.sqrt(fx ** 2 + fy ** 2)
    k[0, 0] = 1
    out = np.real(np.fft.ifft2(F / k ** beta))
    out -= out.min()
    return out / out.max()


def to_srgb(lin):
    lin = np.clip(lin, 0, 1)
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(lin, 1 / 2.4) - 0.055)


def save(name, arr, alpha=None, noncolor=False, srgb_in=False):
    """arr: HxWx3, linear unless srgb_in/noncolor. Row 0 = top of the image."""
    h, w, _ = arr.shape
    px = np.ones((h, w, 4), np.float32)
    px[..., :3] = arr if (noncolor or srgb_in) else to_srgb(arr)
    if alpha is not None:
        px[..., 3] = alpha
    px = px[::-1]  # Blender stores bottom-up
    img = bpy.data.images.new(name, w, h, alpha=alpha is not None)
    img.pixels.foreach_set(np.clip(px, 0, 1).ravel())
    img.filepath_raw = os.path.join(TEX, name + ".png")
    img.file_format = 'PNG'
    img.save()
    if noncolor:
        img.colorspace_settings.name = 'Non-Color'
    return img


def normal_from(h, strength):
    gy, gx = np.gradient(h)
    nx, ny = -gx * strength, gy * strength
    ln = np.sqrt(nx ** 2 + ny ** 2 + 1)
    return np.stack([nx / ln, ny / ln, 1 / ln], -1) * 0.5 + 0.5


def lerp3(a, b, t):
    return np.asarray(a) + (np.asarray(b) - np.asarray(a)) * t[..., None]


print("textures", flush=True)
# hand-hewn log: honey pine, long grain along u, occasional checks (cracks)
W, Hh = 1024, 256
grain = fft_noise(W, Hh, 1.1, 0.25, 4.0, 1)
fine = fft_noise(W, Hh, 0.8, 1, 1, 2)
checks = np.clip((fft_noise(W, Hh, 1.4, 0.15, 6.0, 3) - 0.78) * 6, 0, 1)
t = 0.55 * grain + 0.45 * fine
log_alb = lerp3((0.20, 0.105, 0.045), (0.42, 0.25, 0.11), t ** 1.3) * (1 - 0.65 * checks[..., None])
LOG_ALB = save("log_albedo", log_alb)
LOG_NRM = save("log_normal", normal_from(0.6 * grain + 0.2 * fine - 0.8 * checks, 9), noncolor=True)
MANTEL_ALB = save("mantel_albedo", log_alb * np.array([0.55, 0.45, 0.40]))

# floor: wide planks running along v, per-plank tone, dark seams
W = Hh = 1024
n_pl = 5
u = np.arange(W)[None, :] / W
v = np.arange(Hh)[:, None] / Hh
pl = np.floor(u * n_pl).astype(int) * np.ones((Hh, 1), int)
tone = np.array([0.85, 1.0, 0.78, 0.93, 1.08])[pl]
off = np.array([0.0, 0.37, 0.71, 0.18, 0.55])[pl]
g2 = fft_noise(W, Hh, 1.2, 4.0, 0.35, 4)
g2 = np.take_along_axis(np.roll(g2, 0, 0), ((np.arange(Hh)[:, None] + (off * Hh).astype(int)) % Hh), 0)
seam_u = np.minimum((u * n_pl) % 1, 1 - (u * n_pl) % 1) * np.ones((Hh, 1))
ends = (np.abs(((v + off) % 1.0) - 0.5) < 0.0015) & (pl % 2 == 0)
seam = (seam_u < 0.006) | ends
fl = lerp3((0.07, 0.035, 0.016), (0.20, 0.11, 0.05), (0.6 * g2 + 0.4 * fft_noise(W, Hh, 0.7, 1, 1, 5)) ** 1.2) * tone[..., None]
fl[seam] *= 0.25
FLOOR_ALB = save("floor_albedo", fl)
FLOOR_NRM = save("floor_normal", normal_from(g2 * 0.5 - seam * 1.0, 6), noncolor=True)

# stone: granular, neutral (colour comes from per-stone vertex colour)
W = Hh = 512
st = 0.5 * fft_noise(W, Hh, 0.6, 1, 1, 6) + 0.5 * fft_noise(W, Hh, 1.3, 1, 1, 7)
STONE_ALB = save("stone_albedo", np.repeat((0.55 + 0.45 * st)[..., None], 3, -1) * 0.8)
STONE_NRM = save("stone_normal", normal_from(st, 5), noncolor=True)
mortar = 0.7 + 0.3 * fft_noise(256, 256, 0.7, 1, 1, 8)
MORTAR_ALB = save("mortar_albedo", np.stack([mortar * 0.42, mortar * 0.39, mortar * 0.34], -1))

# chinking between logs: off-white lime
ch = 0.85 + 0.15 * fft_noise(256, 256, 0.8, 1, 1, 9)
CHINK_ALB = save("chink_albedo", np.stack([ch * 0.62, ch * 0.58, ch * 0.50], -1))


# nordic rug: cream ground, red + green bands, eight-point stars
def nordic_rug(W=1024, Hh=640):
    cream, red, green = np.array([0.62, 0.55, 0.43]), np.array([0.32, 0.025, 0.03]), np.array([0.025, 0.10, 0.05])
    img = np.ones((Hh, W, 3)) * cream
    cell = 8  # one knitted "stitch"
    gx, gy = W // cell, Hh // cell
    mask = np.zeros((gy, gx), int)  # 0 cream, 1 red, 2 green
    for b in (2, 3, gy - 4, gy - 3):
        mask[b, :] = 1
    for b in (5, gy - 6):
        mask[b, ::2] = 2
    star = ["...X...X...", "....X.X....", "X...XXX...X", ".X.XX.XX.X.", "..XX...XX..", "XXX.....XXX",
            "..XX...XX..", ".X.XX.XX.X.", "X...XXX...X", "....X.X....", "...X...X..."]
    S = np.array([[c == "X" for c in r] for r in star], int)
    for cy_ in (gy // 2,):
        for k, cx_ in enumerate(range(10, gx - 8, 16)):
            mask[cy_ - 5:cy_ + 6, cx_ - 5:cx_ + 6][S == 1] = 1 if k % 2 == 0 else 2
    for cx_ in range(4, gx - 2, 4):  # small diamonds rows
        for r in (9, gy - 10):
            mask[r, cx_] = 2
            mask[r - 1, cx_ - 1:cx_ + 2:2] = 2
            mask[r + 1, cx_ - 1:cx_ + 2:2] = 2
    cols = np.stack([cream, red, green])[mask]
    big = np.kron(cols, np.ones((cell, cell, 1)))
    yy, xx = np.mgrid[0:Hh, 0:W]
    stitch = 0.82 + 0.18 * np.abs(np.sin((xx % cell) / cell * math.pi)) * np.abs(np.sin(((yy + (xx // cell % 2) * 4) % cell) / cell * math.pi))
    wool = 0.85 + 0.15 * fft_noise(W, Hh, 0.9, 1, 1, 10)
    return big[:Hh, :W] * (stitch * wool)[..., None]


RUG_ALB = save("rug_albedo", nordic_rug())


def knit(W=512, Hh=512, base=(0.30, 0.02, 0.025), band=(0.62, 0.56, 0.46)):
    """Knitted stocking: v-stitch texture with a cream snowflake band."""
    yy, xx = np.mgrid[0:Hh, 0:W]
    cell = 16
    lx, ly = (xx % cell) / cell, ((yy + (xx // (cell // 2) % 2) * 0) % cell) / cell
    vst = 0.75 + 0.25 * np.clip(1 - np.abs(np.abs(lx - 0.5) * 2 - ly) * 2.2, 0, 1)
    img = np.ones((Hh, W, 3)) * np.array(base)
    bandm = (yy > Hh * 0.30) & (yy < Hh * 0.42)
    pat = ((xx // cell + yy // cell) % 4 == 0) & bandm
    img[bandm & ~pat] = np.array(band) * 0.4 + np.array(base) * 0.6
    img[pat] = band
    return img * vst[..., None]


KNIT_R = save("knit_red", knit())
KNIT_G = save("knit_green", knit(base=(0.02, 0.08, 0.04)))


def wrap_paper():
    """2x2 atlas: tartan, red with gold dots, kraft with red twine stripes, deep green with cream stars."""
    T = 512
    yy, xx = np.mgrid[0:T, 0:T]
    tiles = []
    # tartan
    b = ((xx // 32) % 4 == 0) | ((yy // 32) % 4 == 0)
    t1 = np.ones((T, T, 3)) * np.array([0.25, 0.02, 0.025])
    t1[b] = np.array([0.02, 0.07, 0.04])
    t1[((xx % 128) < 4) | ((yy % 128) < 4)] = np.array([0.55, 0.45, 0.2])
    tiles.append(t1)
    # red + gold dots
    t2 = np.ones((T, T, 3)) * np.array([0.30, 0.012, 0.018])
    d = (((xx + (yy // 48 % 2) * 24) % 48 - 24) ** 2 + (yy % 48 - 24) ** 2) < 36
    t2[d] = np.array([0.75, 0.52, 0.2])
    tiles.append(t2)
    # kraft
    k = 0.85 + 0.15 * fft_noise(T, T, 0.9, 1, 1, 11)
    t3 = np.stack([k * 0.30, k * 0.17, k * 0.08], -1)
    t3[(xx % 96) < 6] = np.array([0.32, 0.02, 0.03])
    tiles.append(t3)
    # green + cream stars (plus shapes)
    t4 = np.ones((T, T, 3)) * np.array([0.015, 0.06, 0.035])
    cx, cy = (xx + (yy // 64 % 2) * 32) % 64 - 32, yy % 64 - 32
    t4[((np.abs(cx) < 2) & (np.abs(cy) < 10)) | ((np.abs(cy) < 2) & (np.abs(cx) < 10)) | ((np.abs(np.abs(cx) - np.abs(cy)) < 2) & (np.abs(cx) < 6))] = np.array([0.6, 0.55, 0.42])
    tiles.append(t4)
    top = np.concatenate(tiles[:2], 1)
    bot = np.concatenate(tiles[2:], 1)
    return np.concatenate([top, bot], 0)


PAPER = save("gift_paper", wrap_paper())


def night_backdrop(W=2048, Hh=1024):
    """Painted view out of the window: moonlit sky, stars, ridgeline, two layers of snowy pines, snow field."""
    yy, xx = np.mgrid[0:Hh, 0:W] / np.array([Hh, W])[:, None, None]
    sky = lerp3((0.004, 0.008, 0.025), (0.035, 0.055, 0.09), yy ** 1.6)
    mx, my = 0.28, 0.22
    d = np.sqrt(((xx - mx) * 2) ** 2 + (yy - my) ** 2)
    sky += np.array([0.30, 0.33, 0.40])[None, None] * np.exp(-d * 9)[..., None] * 0.5
    sky[d < 0.035] = np.array([0.95, 0.93, 0.85])
    g = np.random.default_rng(12)
    for _ in range(900):
        sx_, sy_ = g.integers(0, W), g.integers(0, int(Hh * 0.6))
        sky[sy_, sx_] += g.uniform(0.15, 0.7)
    img = sky

    def ridge(base, amp, freq, seed):
        n = fft_noise(W, 8, 1.6, freq, 1, seed)[0]
        return base - amp * n

    mtn = ridge(0.62, 0.18, 2.0, 13)
    m = yy > mtn[None, :]
    img[m] = lerp3((0.03, 0.045, 0.07), (0.10, 0.12, 0.16), np.clip((yy - mtn[None, :]) * 4, 0, 1))[m]
    for layer, (base, height, col, snow, seed) in enumerate(((0.80, 0.16, (0.012, 0.02, 0.025), 0.12, 14),
                                                             (0.92, 0.24, (0.005, 0.01, 0.012), 0.20, 15))):
        g = np.random.default_rng(seed)
        prof = np.full(W, 2.0)
        n_trees = 70 if layer == 0 else 40
        for _ in range(n_trees):
            cx_ = g.uniform(0, 1)
            hgt = height * g.uniform(0.5, 1.0)
            wid = hgt * 0.32
            xs = np.arange(W) / W
            tri = base - hgt * np.clip(1 - np.abs(xs - cx_) / wid, 0, 1) ** 0.9
            prof = np.minimum(prof, np.where(np.abs(xs - cx_) < wid, tri, 2.0))
        prof = np.minimum(prof, base + 0.01 * fft_noise(W, 8, 1.2, 8, 1, seed)[0])
        m = yy > prof[None, :]
        shade = np.clip((yy - prof[None, :]) * 60, 0, 1)
        tcol = lerp3(np.array(col) + snow, col, shade)
        img[m] = tcol[m]
    snowline = 0.93 + 0.01 * fft_noise(W, 8, 1.4, 3, 1, 16)[0]
    m = yy > snowline[None, :]
    img[m] = lerp3((0.20, 0.24, 0.32), (0.10, 0.12, 0.17), np.clip((yy - snowline[None, :]) * 12, 0, 1))[m]
    return img


BACKDROP = save("night_backdrop", night_backdrop())


def frost(T=512):
    yy, xx = np.mgrid[0:T, 0:T] / T
    edge = np.minimum(np.minimum(xx, 1 - xx), np.minimum(yy, 1 - yy))
    corner = np.minimum(np.hypot(xx, 1 - yy), np.hypot(1 - xx, 1 - yy))
    n = fft_noise(T, T, 1.0, 1, 1, 17)
    a = np.clip((0.16 - edge * 1.0 - corner * 0.35 + 0.08 * n) * 6, 0, 1) * 0.55
    a += np.clip((0.12 - (1 - yy)) * 5, 0, 1) * 0.35  # snow drift line on the bottom rail
    return np.ones((T, T, 3)) * 0.85, np.clip(a, 0, 1)


fr_rgb, fr_a = frost()
FROST = save("frost", fr_rgb, alpha=fr_a)


# --------------------------------------------------------------------------- materials
def mat(name, color=(0.5, 0.5, 0.5), rough=0.6, metal=0.0, albedo=None, normal=None, nstr=1.0, emit=None,
        estr=0.0, alpha=None, vcol=False):
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    if albedo:
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = albedo
        nt.links.new(t.outputs["Color"], b.inputs["Base Color"])
        if alpha == "tex":
            nt.links.new(t.outputs["Alpha"], b.inputs["Alpha"])
    if normal:
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = normal
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = nstr
        nt.links.new(t.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], b.inputs["Normal"])
    if emit is not None:
        b.inputs["Emission Color"].default_value = (*emit, 1)
        b.inputs["Emission Strength"].default_value = estr
        if albedo and estr:
            nt.links.new(nt.nodes["Image Texture"].outputs["Color"], b.inputs["Emission Color"])
    if isinstance(alpha, float):
        b.inputs["Alpha"].default_value = alpha
    return m


M = dict(
    log=mat("LogWood", albedo=LOG_ALB, normal=LOG_NRM, rough=0.72),
    chink=mat("Chinking", albedo=CHINK_ALB, rough=0.95),
    floor=mat("FloorPlanks", albedo=FLOOR_ALB, normal=FLOOR_NRM, rough=0.42),
    ceiling=mat("CeilingPlanks", albedo=FLOOR_ALB, normal=FLOOR_NRM, rough=0.8),
    stone=mat("FieldStone", albedo=STONE_ALB, normal=STONE_NRM, nstr=1.2, rough=0.85),
    mortar=mat("Mortar", albedo=MORTAR_ALB, rough=0.95),
    soot=mat("Soot", color=(0.012, 0.010, 0.009), rough=0.95),
    mantel=mat("MantelBeam", albedo=MANTEL_ALB, normal=LOG_NRM, rough=0.55),
    bark=mat("FirewoodBark", color=(0.05, 0.035, 0.022), rough=0.9, albedo=None, normal=LOG_NRM),
    endgrain=mat("FirewoodEnd", color=(0.36, 0.24, 0.12), rough=0.8),
    embers=mat("Embers", color=(0.05, 0.02, 0.01), rough=0.9, emit=(1.0, 0.32, 0.06), estr=4.0),
    iron=mat("Iron", color=(0.02, 0.02, 0.02), rough=0.55, metal=0.9),
    frame=mat("WindowFrame", albedo=MANTEL_ALB, normal=LOG_NRM, rough=0.6),
    glass=mat("WindowGlass", color=(0.6, 0.7, 0.8), rough=0.04, alpha=0.08),
    frost=mat("Frost", albedo=FROST, rough=0.6, alpha="tex"),
    backdrop=mat("NightBackdrop", albedo=BACKDROP, rough=1.0, emit=(1, 1, 1), estr=1.0),
    snow=mat("Snow", color=(0.75, 0.80, 0.9), rough=0.7),
    pine=mat("PineSilhouette", color=(0.01, 0.022, 0.016), rough=0.9),
    rug=mat("NordicRug", albedo=RUG_ALB, rough=0.95),
    paper=mat("GiftPaper", albedo=PAPER, rough=0.5),
    ribbon_gold=mat("Ribbon_Gold", color=(0.85, 0.62, 0.28), rough=0.3, metal=0.6),
    ribbon_red=mat("Ribbon_Red", color=(0.30, 0.01, 0.02), rough=0.35),
    ribbon_cream=mat("Ribbon_Cream", color=(0.70, 0.64, 0.52), rough=0.35),
    knit_r=mat("Knit_Red", albedo=KNIT_R, rough=0.95),
    knit_g=mat("Knit_Green", albedo=KNIT_G, rough=0.95),
    cuff=mat("Cuff_Wool", color=(0.75, 0.72, 0.66), rough=1.0),
    candle=mat("CandleWax", color=(0.80, 0.72, 0.58), rough=0.5),
    brass=mat("Brass", color=(0.78, 0.56, 0.28), rough=0.3, metal=1.0),
)
for k in ("glass", "frost"):
    M[k].surface_render_method = 'BLENDED'
M["frost"].use_backface_culling = False


def mesh(name, verts, faces, uvs=None, cols=None, smooth=True, material=None, recalc=False):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], [tuple(f) for f in faces])
    if uvs is not None:  # per-vertex uvs
        uvl = me.uv_layers.new(name="UVMap")
        li = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", li)
        uvl.data.foreach_set("uv", np.asarray(uvs, np.float32)[li].ravel())
    if cols is not None:
        ca = me.color_attributes.new("Col", 'FLOAT_COLOR', 'POINT')
        a = np.ones((len(cols), 4), np.float32)
        a[:, :3] = cols
        ca.data.foreach_set("color", a.ravel())
    me.polygons.foreach_set("use_smooth", [smooth] * len(me.polygons))
    if recalc:
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(me)
        bm.free()
    me.validate()
    me.update()
    if material:
        me.materials.append(material)
    return me


class Builder:
    """Accumulates geometry for one merged mesh."""

    def __init__(self):
        self.v, self.f, self.uv, self.c = [], [], [], []

    def box(self, x0, x1, y0, y1, z0, z1, uvscale=1.0, col=None):
        o = len(self.v)
        P = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
        # unshared verts per face for clean planar uvs
        F = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5), (3, 0, 4, 7)]
        for f in F:
            pts = [Vector(P[i]) for i in f]
            n = (pts[1] - pts[0]).cross(pts[2] - pts[0])
            ax = max(range(3), key=lambda i: abs(n[i]))
            a, b = [i for i in range(3) if i != ax]
            base = len(self.v)
            for p in pts:
                self.v.append(p)
                self.uv.append((p[a] * uvscale, p[b] * uvscale))
                self.c.append(col or (1, 1, 1))
            self.f.append(tuple(range(base, base + 4)))

    def cyl(self, a, b, r, sides=12, uvlen=1.2, caps=True, rfn=None, col=None):
        a, b = Vector(a), Vector(b)
        d = (b - a)
        L = d.length
        T = d.normalized()
        ref = UP if abs(T.z) < 0.9 else Vector((1, 0, 0))
        N = T.cross(ref).normalized()
        B = T.cross(N)
        segs = max(1, int(L / 0.4))
        o = len(self.v)
        for i in range(segs + 1):
            s = i / segs
            for k in range(sides + 1):
                ang = 2 * math.pi * k / sides
                rr = r * (rfn(s, ang) if rfn else 1)
                self.v.append(a + d * s + (N * math.cos(ang) + B * math.sin(ang)) * rr)
                self.uv.append((s * L / uvlen, k / sides))
                self.c.append(col or (1, 1, 1))
        for i in range(segs):
            for k in range(sides):
                p = o + i * (sides + 1) + k
                self.f.append((p, p + sides + 1, p + sides + 2, p + 1))
        if caps:
            for end, s in ((a, 0), (b, 1)):
                c0 = len(self.v)
                self.v.append(end)
                self.uv.append((0.5, 0.5))
                self.c.append(col or (1, 1, 1))
                ring = [o + (0 if s == 0 else segs) * (sides + 1) + k for k in range(sides)]
                for k in range(sides):
                    f = (c0, ring[(k + 1) % sides], ring[k]) if s == 0 else (c0, ring[k], ring[(k + 1) % sides])
                    self.f.append(f)

    def blob(self, c, size, e=0.25, nu=10, nv=6, col=None, jitter=0.0):
        """Rounded box / pebble (superellipsoid)."""
        o = len(self.v)
        sx, sy, sz = size
        ph = rng.random() * 9
        for i in range(nv + 1):
            th = -math.pi / 2 + math.pi * i / nv
            for k in range(nu):
                fi = 2 * math.pi * k / nu
                ct, st_ = math.cos(th), math.sin(th)
                cf, sf = math.cos(fi), math.sin(fi)
                sg = lambda x: math.copysign(abs(x) ** e, x)
                p = Vector((sg(ct) * sg(cf) * sx / 2, sg(ct) * sg(sf) * sy / 2, sg(st_) * sz / 2))
                p *= 1 + jitter * noise.noise(p * 12 + Vector((ph, 0, 0)))
                self.v.append(Vector(c) + p)
                self.uv.append((k / nu + ph, i / nv))
                self.c.append(col or (1, 1, 1))
        for i in range(nv):
            for k in range(nu):
                k2 = (k + 1) % nu
                a = o + i * nu
                b = o + (i + 1) * nu
                self.f.append((a + k, a + k2, b + k2, b + k))

    def build(self, name, material, smooth=True, cols=False, recalc=False, parent=ROOT_OB):
        me = mesh(name, self.v, self.f, self.uv, self.c if cols else None, smooth, material, recalc)
        return add(name, me, parent=parent)


# --------------------------------------------------------------------------- log walls
print("walls", flush=True)


def log_wall(axis, coord, lo, hi, holes, z_off, name):
    """Logs along `axis` ('x' or 'y') at the given wall coordinate; holes = [(a0, a1, z0, z1)]."""
    bl = Builder()
    n = int(CEIL / LOG_STEP) + 1
    sign = 1 if coord > 0 else -1
    for i in range(n):
        zc = LOG_R * 0.9 + i * LOG_STEP + z_off
        if zc - LOG_R > CEIL:
            break
        spans = [(lo, hi)]
        for a0, a1, z0, z1 in holes:
            if z0 - LOG_R * 0.5 < zc < z1 + LOG_R * 0.5:
                new = []
                for s0, s1 in spans:
                    if s1 <= a0 or s0 >= a1:
                        new.append((s0, s1))
                    else:
                        if s0 < a0:
                            new.append((s0, a0))
                        if s1 > a1:
                            new.append((a1, s1))
                spans = new
        r = LOG_R * rng.uniform(0.93, 1.07)
        ph = rng.random() * 50
        rfn = lambda s, ang, ph=ph: 1 + 0.035 * noise.noise(Vector((s * 6, ang, ph))) + 0.02 * math.sin(ang * 3 + ph)
        for s0, s1 in spans:
            off = coord + sign * r * 0.5
            if axis == 'x':
                a, b = (s0, off, zc), (s1, off, zc)
            else:
                a, b = (off, s0, zc), (off, s1, zc)
            bl.cyl(a, b, r, 14, uvlen=1.3 + rng.uniform(-0.2, 0.2), rfn=rfn)
    bl.build(name, M["log"])
    # chinking: flat lime strip just behind the logs, cut around openings
    ch = Builder()
    t = 0.06
    pieces = [(lo, hi, 0, CEIL)]
    for a0, a1, z0, z1 in holes:
        pieces = [q for p_ in pieces for q in (
            [p_] if p_[1] <= a0 or p_[0] >= a1 else
            [(p_[0], a0, p_[2], p_[3]), (a1, p_[1], p_[2], p_[3]), (a0, a1, p_[2], z0), (a0, a1, z1, p_[3])])
            if q[1] > q[0] and q[3] > q[2]]
    for u0, u1, w0, w1 in pieces:
        if axis == 'x':
            ch.box(u0, u1, coord + sign * LOG_R * 0.55, coord + sign * (LOG_R * 0.55 + t), w0, w1, 1.0)
        else:
            ch.box(coord + sign * LOG_R * 0.55, coord + sign * (LOG_R * 0.55 + t), u0, u1, w0, w1, 1.0)
    ch.build(name + "_Chinking", M["chink"], smooth=False)


log_wall('x', BACK_Y, -ROOM_X - 0.32, ROOM_X + 0.32, [(WIN["x0"], WIN["x1"], WIN["z0"], WIN["z1"])], 0.0, "Wall_Back")
log_wall('y', -ROOM_X, FRONT_Y, BACK_Y + 0.32, [], LOG_STEP / 2, "Wall_Left")
log_wall('y', ROOM_X, FRONT_Y, BACK_Y + 0.32, [], LOG_STEP / 2, "Wall_Right")

# floor + ceiling
fl = Builder()
fl.box(-ROOM_X - 0.2, ROOM_X + 0.2, FRONT_Y - 4, BACK_Y + 0.2, -0.05, 0.0, 1 / 2.2)
fl.build("Floor", M["floor"], smooth=False)
ce = Builder()
ce.box(-ROOM_X - 0.2, ROOM_X + 0.2, FRONT_Y - 4, BACK_Y + 0.2, CEIL, CEIL + 0.05, 1 / 2.2)
for yb in (-2.2, -0.2, 1.8):
    ce.box(-ROOM_X, ROOM_X, yb - 0.11, yb + 0.11, CEIL - 0.26, CEIL, 1 / 1.3)
ce.build("Ceiling", M["ceiling"], smooth=False)

# --------------------------------------------------------------------------- fireplace
print("fireplace", flush=True)
FX0, FX1, FY = FIRE["x0"], FIRE["x1"], FIRE["front"]
OX0, OX1, OZ0, OZ1 = FIRE["ox0"], FIRE["ox1"], FIRE["oz0"], FIRE["oz1"]
HEARTH_Y, HEARTH_Z = 1.42, 0.16
STONE_COLS = [(0.30, 0.28, 0.25), (0.36, 0.33, 0.29), (0.24, 0.23, 0.22), (0.33, 0.28, 0.22), (0.40, 0.38, 0.34),
              (0.28, 0.25, 0.21)]

core = Builder()  # mortar behind the stones, leaving the firebox open
core.box(FX0 + 0.02, OX0 - 0.03, FY + 0.03, BACK_Y + 0.05, HEARTH_Z, CEIL, 2.0)
core.box(OX1 + 0.03, FX1 - 0.02, FY + 0.03, BACK_Y + 0.05, HEARTH_Z, CEIL, 2.0)
core.box(OX0 - 0.03, OX1 + 0.03, FY + 0.03, BACK_Y + 0.05, OZ1 + 0.1, CEIL, 2.0)
core.box(OX0 - 0.03, OX1 + 0.03, FY + 0.25, BACK_Y + 0.05, HEARTH_Z, OZ1 + 0.1, 2.0)
core.build("Chimney_Mortar", M["mortar"], smooth=False)

stones = Builder()


def stone_col():
    c = rng.choice(STONE_COLS)
    j = rng.uniform(0.85, 1.12)
    return tuple(min(1, x * j) for x in c)


z = HEARTH_Z
while z < CEIL - 0.05:
    h = rng.uniform(0.13, 0.21)
    x = FX0 + rng.uniform(-0.04, 0.02)
    while x < FX1 - 0.03:
        w = rng.uniform(0.16, 0.36)
        x1 = min(x + w, FX1 + 0.02)
        cx, cz = (x + x1) / 2, z + h / 2
        in_open = OX0 - 0.02 < cx < OX1 + 0.02 and cz < OZ1 + 0.02
        if not in_open and x1 - x > 0.06:
            stones.blob((cx, FY - 0.005, cz), (x1 - x - 0.018, 0.09, h - 0.018), e=0.3, col=stone_col(), jitter=0.04)
        x = x1
    # side returns of the chimney breast
    for sx in (FX0, FX1):
        yv = FY + 0.02
        while yv < BACK_Y - 0.02:
            d = rng.uniform(0.15, 0.26)
            y1 = min(yv + d, BACK_Y)
            stones.blob((sx, (yv + y1) / 2, z + h / 2), (0.09, y1 - yv - 0.018, h - 0.018), e=0.3, col=stone_col(), jitter=0.04)
            yv = y1
    z += h
# arch / lintel stone over the opening
stones.blob(((OX0 + OX1) / 2, FY - 0.02, OZ1 + 0.07), (OX1 - OX0 + 0.16, 0.12, 0.16), e=0.25, col=(0.34, 0.31, 0.27), jitter=0.02)
# raised hearth
hx = FX0 - 0.2
while hx < FX1 + 0.2:
    w = rng.uniform(0.28, 0.5)
    x1 = min(hx + w, FX1 + 0.2)
    stones.blob(((hx + x1) / 2, (HEARTH_Y + FY + 0.1) / 2, HEARTH_Z / 2), (x1 - hx - 0.012, FY + 0.1 - HEARTH_Y, HEARTH_Z),
                e=0.18, col=stone_col(), jitter=0.015)
    hx = x1
stones.build("Chimney_Stones", M["stone"], cols=True)

# firebox: sooty recess
fb = Builder()
fb.box(OX0, OX1, FY + 0.22, FY + 0.25, OZ0, OZ1 + 0.1, 2)
fb.box(OX0 - 0.03, OX0, FY - 0.05, FY + 0.25, OZ0, OZ1 + 0.1, 2)
fb.box(OX1, OX1 + 0.03, FY - 0.05, FY + 0.25, OZ0, OZ1 + 0.1, 2)
fb.box(OX0, OX1, FY - 0.05, FY + 0.25, OZ1 + 0.07, OZ1 + 0.1, 2)
fb.box(OX0, OX1, FY - 0.05, FY + 0.25, OZ0 - 0.03, OZ0, 2)
fb.build("Firebox", M["soot"], smooth=False)

# grate + logs + embers
gr = Builder()
for i in range(6):
    xg = OX0 + 0.12 + i * (OX1 - OX0 - 0.24) / 5
    gr.cyl((xg, FY + 0.02, OZ0 + 0.06), (xg, FY + 0.28, OZ0 + 0.06), 0.008, 6, caps=False)
gr.cyl((OX0 + 0.1, FY + 0.06, OZ0 + 0.06), (OX1 - 0.1, FY + 0.06, OZ0 + 0.06), 0.01, 6)
gr.cyl((OX0 + 0.1, FY + 0.25, OZ0 + 0.06), (OX1 - 0.1, FY + 0.25, OZ0 + 0.06), 0.01, 6)
gr.build("Grate", M["iron"])
fw = Builder()
cxm = (OX0 + OX1) / 2
for a, b, r in (((cxm - 0.3, FY + 0.12, OZ0 + 0.12), (cxm + 0.28, FY + 0.2, OZ0 + 0.13), 0.055),
                ((cxm - 0.26, FY + 0.24, OZ0 + 0.13), (cxm + 0.3, FY + 0.16, OZ0 + 0.12), 0.05),
                ((cxm - 0.12, FY + 0.10, OZ0 + 0.2), (cxm + 0.1, FY + 0.26, OZ0 + 0.27), 0.045)):
    fw.cyl(a, b, r, 10, uvlen=0.6, rfn=lambda s, ang: 1 + 0.08 * math.sin(ang * 5 + s * 9))
fw.build("FireLogs", M["bark"])
em = Builder()
em.blob((cxm, FY + 0.18, OZ0 + 0.075), (OX1 - OX0 - 0.2, 0.26, 0.05), e=0.6, nu=16, nv=4, jitter=0.15)
em.build("Embers", M["embers"])
anchor("Anchor_Fire", Vector((cxm, FY + 0.18, OZ0 + 0.1)))

# mantel beam
mb = Builder()
mb.box(FX0 - 0.12, FX1 + 0.12, FY - 0.20, FY + 0.02, 1.18, 1.33, 1 / 1.2)
mb.build("Mantel", M["mantel"], smooth=False)
MANTEL_TOP = 1.33
anchor("Anchor_Garland_L", Vector((FX0 - 0.10, FY - 0.17, MANTEL_TOP)))
anchor("Anchor_Garland_R", Vector((FX1 + 0.10, FY - 0.17, MANTEL_TOP)))
anchor("Anchor_Wreath", Vector(((FX0 + FX1) / 2, FY - 0.08, 2.05)))
for i, dx in enumerate((-0.62, -0.50, 0.55)):
    h = (0.24, 0.16, 0.20)[i]
    c = Builder()
    c.cyl(((FX0 + FX1) / 2 + dx, FY - 0.10, MANTEL_TOP), ((FX0 + FX1) / 2 + dx, FY - 0.10, MANTEL_TOP + h), 0.035, 16,
          uvlen=0.3)
    c.build(f"Candle_{i}", M["candle"])
    anchor(f"Anchor_Candle_{i}", Vector(((FX0 + FX1) / 2 + dx, FY - 0.10, MANTEL_TOP + h + 0.018)))

# woodpile beside the hearth
wp = Builder()
for row in range(4):
    for k in range(5 - row):
        xw = FX1 + 0.42 + (k + row * 0.5) * 0.15 - 0.3
        zw = 0.075 + row * 0.13
        if xw > ROOM_X - 0.25:
            continue
        r = rng.uniform(0.055, 0.075)
        wp.cyl((xw, FY - 0.35, zw), (xw + rng.uniform(-0.02, 0.02), FY + 0.15, zw + rng.uniform(-0.01, 0.01)), r, 9,
               uvlen=0.5, rfn=lambda s, ang: 1 + 0.06 * math.sin(ang * 4 + s * 7))
wp.build("Woodpile", M["bark"])

# --------------------------------------------------------------------------- window
print("window", flush=True)
X0, X1, Z0, Z1 = WIN["x0"], WIN["x1"], WIN["z0"], WIN["z1"]
WY = BACK_Y + LOG_R  # glass plane in the middle of the log wall
fr = Builder()
cw, dpt = 0.11, 0.36
fr.box(X0 - cw, X0, BACK_Y - 0.06, BACK_Y + dpt, Z0 - 0.04, Z1 + cw, 1 / 1.2)
fr.box(X1, X1 + cw, BACK_Y - 0.06, BACK_Y + dpt, Z0 - 0.04, Z1 + cw, 1 / 1.2)
fr.box(X0 - cw, X1 + cw, BACK_Y - 0.06, BACK_Y + dpt, Z1, Z1 + cw, 1 / 1.2)
fr.box(X0 - cw - 0.05, X1 + cw + 0.05, BACK_Y - 0.16, BACK_Y + dpt, Z0 - 0.07, Z0, 1 / 1.2)  # sill
mw = 0.035
for i in (1, 2):
    xm = X0 + (X1 - X0) * i / 3
    fr.box(xm - mw / 2, xm + mw / 2, WY - 0.03, WY + 0.03, Z0, Z1, 1)
for i in (1,):
    zm = Z0 + (Z1 - Z0) * 0.5
    fr.box(X0, X1, WY - 0.03, WY + 0.03, zm - mw / 2, zm + mw / 2, 1)
for x_ in (X0, X1):
    fr.box(x_ - 0.03, x_ + 0.03, WY - 0.035, WY + 0.035, Z0, Z1, 1)
fr.box(X0, X1, WY - 0.035, WY + 0.035, Z0, Z0 + 0.05, 1)
fr.box(X0, X1, WY - 0.035, WY + 0.035, Z1 - 0.05, Z1, 1)
fr.build("WindowFrame", M["frame"], smooth=False)
gl = mesh("WindowGlass", [(X0, WY, Z0), (X1, WY, Z0), (X1, WY, Z1), (X0, WY, Z1)], [(0, 1, 2, 3)],
          [(0, 0), (1, 0), (1, 1), (0, 1)], smooth=False, material=M["glass"])
add("WindowGlass", gl)
# frost: one quad per pane so each pane frosts at its own corners
fv, ff, fu = [], [], []
for i in range(3):
    for j in range(2):
        xa, xb = X0 + (X1 - X0) * i / 3 + 0.02, X0 + (X1 - X0) * (i + 1) / 3 - 0.02
        za, zb = Z0 + (Z1 - Z0) * j / 2 + 0.03, Z0 + (Z1 - Z0) * (j + 1) / 2 - 0.02
        o = len(fv)
        fv += [(xa, WY - 0.04, za), (xb, WY - 0.04, za), (xb, WY - 0.04, zb), (xa, WY - 0.04, zb)]
        fu += [(0, 0), (1, 0), (1, 1), (0, 1)]
        ff.append((o, o + 1, o + 2, o + 3))
add("WindowFrost", mesh("WindowFrost", fv, ff, fu, smooth=False, material=M["frost"]))

# outside: snow field, a few near pines for parallax, painted night backdrop
gv, gf, gu = [], [], []
NX, NY = 30, 18
for j in range(NY + 1):
    for i in range(NX + 1):
        x = -9 + 18 * i / NX
        y = BACK_Y + 0.4 + 7 * j / NY
        z = 0.35 + 0.08 * noise.noise(Vector((x * 0.6, y * 0.6, 3))) + 0.12 * (j / NY)
        gv.append((x, y, z))
        gu.append((x / 4, y / 4))
for j in range(NY):
    for i in range(NX):
        a = j * (NX + 1) + i
        gf.append((a, a + 1, a + NX + 2, a + NX + 1))
add("Outside_Snow", mesh("Outside_Snow", gv, gf, gu, material=M["snow"]))
pn = Builder()
for (px, py, ph) in ((-3.4, 5.2, 3.2), (-1.0, 6.4, 4.0), (0.6, 4.8, 2.6), (-5.2, 6.8, 4.4), (2.4, 7.0, 3.8)):
    for k in range(5):
        r = 0.9 * ph / 3.5 * (1 - k / 5.5)
        z0 = 0.4 + k * ph / 6.2
        cone_v, cone_f = [], []
        sides = 10
        o = len(pn.v)
        for s in range(sides):
            a = 2 * math.pi * s / sides
            rr = r * (1 + 0.15 * math.sin(a * 3 + k))
            pn.v.append(Vector((px + rr * math.cos(a), py + rr * math.sin(a), z0)))
            pn.uv.append((0, 0))
            pn.c.append((1, 1, 1))
        pn.v.append(Vector((px, py, z0 + ph / 3.0)))
        pn.uv.append((0, 0))
        pn.c.append((1, 1, 1))
        for s in range(sides):
            pn.f.append((o + s, o + (s + 1) % sides, o + sides))
pn.build("Outside_Pines", M["pine"], smooth=False, recalc=True)
bd = mesh("Outside_Backdrop", [(-11, 9.5, -0.5), (11, 9.5, -0.5), (11, 9.5, 10.5), (-11, 9.5, 10.5)], [(0, 1, 2, 3)],
          [(0, 0), (1, 0), (1, 1), (0, 1)], smooth=False, material=M["backdrop"])
add("Outside_Backdrop", bd)
anchor("Anchor_Moon", Vector((-11 + 22 * 0.28, 9.4, -0.5 + 11 * (1 - 0.22))))
anchor("Anchor_Window", Vector(((X0 + X1) / 2, WY, (Z0 + Z1) / 2)))

# --------------------------------------------------------------------------- rug, gifts, stockings
print("decor", flush=True)
rg = Builder()
rcx, rcy, rw, rh = (FX0 + FX1) / 2, HEARTH_Y - 0.85, 2.1, 1.35
rg.box(rcx - rw / 2, rcx + rw / 2, rcy - rh / 2, rcy + rh / 2, 0.0, 0.014, 1)
# re-map uvs to the full rug texture on the top face
for i, p in enumerate(rg.v):
    rg.uv[i] = ((p.x - (rcx - rw / 2)) / rw, (p.y - (rcy - rh / 2)) / rh)
rg.build("Rug", M["rug"], smooth=False)


def gift(cx, cy, w, d, h, tile, ribbon, rot):
    b = Builder()
    b.box(-w / 2, w / 2, -d / 2, d / 2, 0, h, 1)
    u0, v0 = (tile % 2) * 0.5, (1 - tile // 2) * 0.5 - 0.5 + 0.5
    for i, p in enumerate(b.v):  # planar map each face into its atlas tile, ~0.25 m per tile
        a, c = b.uv[i]
        b.uv[i] = (u0 + (a / 0.5 % 1) * 0.5, (tile // 2) * -0.5 + 0.5 + (c / 0.5 % 1) * 0.5)
    m = Matrix.Translation((cx, cy, 0)) @ Matrix.Rotation(rot, 4, 'Z')
    ob = b.build(f"Gift_{len(gifts)}", M["paper"], smooth=False)
    ob.matrix_basis = m
    rb = Builder()
    t, e = 0.022, 0.004
    rb.box(-t / 2, t / 2, -d / 2 - e, d / 2 + e, -0.001, h + e)
    rb.box(-w / 2 - e, w / 2 + e, -t / 2, t / 2, -0.001, h + e)
    for s in (-1, 1):  # little loop bow on top
        rb.blob((s * 0.035, 0, h + 0.022), (0.07, 0.02, 0.04), e=0.6, nu=10, nv=6)
    rb.blob((0, 0, h + 0.012), (0.025, 0.025, 0.02), e=0.6, nu=8, nv=4)
    ro = rb.build(f"GiftRibbon_{len(gifts)}", M[ribbon])
    ro.matrix_basis = m
    gifts.append(ob)


gifts = []
T = TREE_POS
for (dx, dy, w, d, h, tile, rib, rot) in ((0.55, -0.75, 0.34, 0.28, 0.22, 1, "ribbon_gold", 0.3),
                                          (0.95, -0.35, 0.26, 0.26, 0.26, 0, "ribbon_cream", -0.2),
                                          (-0.35, -0.85, 0.42, 0.22, 0.15, 2, "ribbon_red", 0.15),
                                          (-0.85, -0.45, 0.24, 0.24, 0.34, 3, "ribbon_gold", 0.5),
                                          (0.20, -0.95, 0.22, 0.20, 0.12, 0, "ribbon_gold", -0.4),
                                          (1.05, -0.80, 0.2, 0.2, 0.18, 3, "ribbon_red", 0.9),
                                          (-1.10, 0.05, 0.3, 0.3, 0.2, 1, "ribbon_cream", 0.2)):
    gift(T.x + dx, T.y + dy, w, d, h, tile, rib, rot)


def puffy(name, outline, thick, material, res=0.006, bulge_pow=0.5):
    """Inflate a 2D outline (x, z in metres, in the XZ plane) into a soft pillow-like solid."""
    pts = np.asarray(outline)
    lo, hi = pts.min(0) - res * 2, pts.max(0) + res * 2
    nx, nz = int((hi[0] - lo[0]) / res) + 1, int((hi[1] - lo[1]) / res) + 1
    X, Z = np.meshgrid(lo[0] + np.arange(nx) * res, lo[1] + np.arange(nz) * res)
    inside = np.zeros_like(X, bool)  # even-odd point in polygon
    for (x1, z1), (x2, z2) in zip(pts, np.roll(pts, -1, 0)):
        cond = ((z1 > Z) != (z2 > Z)) & (X < (x2 - x1) * (Z - z1) / (z2 - z1 + 1e-12) + x1)
        inside ^= cond
    dist = np.where(inside, 1e9, 0.0)  # chamfer distance transform
    for _ in range(int(max(nx, nz) / 2)):
        nd = dist.copy()
        nd[1:] = np.minimum(nd[1:], dist[:-1] + 1)
        nd[:-1] = np.minimum(nd[:-1], dist[1:] + 1)
        nd[:, 1:] = np.minimum(nd[:, 1:], dist[:, :-1] + 1)
        nd[:, :-1] = np.minimum(nd[:, :-1], dist[:, 1:] + 1)
        if np.array_equal(nd, dist):
            break
        dist = nd
    hgt = np.clip(dist / max(dist.max(), 1), 0, 1) ** bulge_pow * thick / 2
    V, F, U = [], [], []
    idx = -np.ones((2, nz, nx), int)
    for side, sgn in ((0, -1), (1, 1)):
        for j in range(nz):
            for i in range(nx):
                if dist[j, i] > 0 or (j > 0 and dist[j - 1, i] > 0) or (i > 0 and dist[j, i - 1] > 0) or \
                        (j > 0 and i > 0 and dist[j - 1, i - 1] > 0):
                    idx[side, j, i] = len(V)
                    V.append((X[j, i], sgn * hgt[j, i], Z[j, i]))
                    U.append(((X[j, i] - lo[0]) / (hi[0] - lo[0]), (Z[j, i] - lo[1]) / (hi[1] - lo[1])))
        for j in range(nz - 1):
            for i in range(nx - 1):
                q = [idx[side, j, i], idx[side, j, i + 1], idx[side, j + 1, i + 1], idx[side, j + 1, i]]
                if min(q) >= 0 and (dist[j, i] > 0 or dist[j, i + 1] > 0 or dist[j + 1, i] > 0 or dist[j + 1, i + 1] > 0):
                    F.append(tuple(q) if side else tuple(reversed(q)))
    me = mesh(name, V, F, U, material=material)
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=res * 0.01)  # zero-height rims weld the two halves
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    me.update()
    return me


STOCKING = [(0.00, 0.00), (0.15, 0.00), (0.15, -0.30), (0.17, -0.36), (0.25, -0.40), (0.29, -0.45), (0.28, -0.50),
            (0.22, -0.53), (0.08, -0.53), (0.02, -0.50), (0.00, -0.44)]
CUFF = [(-0.015, 0.02), (0.165, 0.02), (0.165, -0.075), (-0.015, -0.075)]
for i, (sx, m_) in enumerate(((FX0 + 0.08, "knit_r"), (FX1 - 0.38, "knit_g"))):
    mm = Matrix.Translation((sx, FY - 0.24, 1.17))
    s = add(f"Stocking_{i}", puffy(f"Stocking_{i}", STOCKING, 0.07, M[m_]), mm)
    add(f"StockingCuff_{i}", puffy(f"StockingCuff_{i}", CUFF, 0.085, M["cuff"], bulge_pow=0.35), mm)
anchor("Anchor_Tree", TREE_POS)

# --------------------------------------------------------------------------- export
print("export", flush=True)
bpy.ops.object.select_all(action='DESELECT')
for ob in COL.all_objects:
    ob.select_set(True)
bpy.ops.export_scene.gltf(filepath=os.path.join(OUT, "cabin.glb"), export_format='GLB', use_selection=True,
                          export_yup=True, export_apply=True, export_vertex_color='ACTIVE',
                          export_image_format='WEBP', export_image_quality=88, export_extras=True)
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(ROOT, "dist", "ikons_cabin.blend"), compress=True)
tris = sum(sum(len(p.vertices) - 2 for p in ob.data.polygons) for ob in COL.all_objects if ob.type == 'MESH')
print(f"CABIN DONE tris={tris:,}", flush=True)
