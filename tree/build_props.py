"""IKONS Christmas 2026 — hero props for the cabin: a rocking chair and a sleeping golden retriever in its bed.

Run:  blender -b --factory-startup -P tree/build_props.py [-- --only chair|dog]
Out:  site/public/models/props.glb  (+ dist/ikons_props.blend, textures in dist/props_textures/)

Blender Z-up, metres. glTF: Blender (x, y, z) -> glTF (x, z, -y). Both props face Blender -Y (= glTF +Z).

Nodes
  RockingChair          origin = floor contact point of the rockers at rest (centre between them).
                        extras: rockRadius, rockCentreHeight, rockMaxAngleDeg, rockAxis.
                        Rolling on the arc: for angle a about local X, pivot = (0, R, 0) (glTF), and the chair
                        translates by R*a along the rocking direction (it rolls; nothing sinks through the floor).
  DogBed                origin = floor centre of the bed (DogBed_Bolster, DogBed_Cushion, DogBed_Toy are static).
    Dog_Body            origin = belly/floor centre of the torso (scale ~2% on local up/side to breathe)
      Dog_Head          origin = neck pivot (rotate about local X; negative = nose up)
        Dog_Ear_L/R     origin = ear base (small rotation about local X/Z = twitch)
      Dog_Tail          origin = tail root
Seeded: same SEED -> same props.
"""
import bpy, bmesh, math, random, os, sys, json, time
import numpy as np
from mathutils import Vector, Matrix, Euler, noise
from mathutils.bvhtree import BVHTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "site", "public", "models")
TEX = os.path.join(ROOT, "dist", "props_textures")
os.makedirs(OUT, exist_ok=True)
os.makedirs(TEX, exist_ok=True)

ARGV = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
ONLY = ARGV[ARGV.index("--only") + 1] if "--only" in ARGV else "all"
NOEXPORT = "--noexport" in ARGV
SEED = 2612
rng = random.Random(SEED)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
COL = bpy.data.collections.new("IKONS_Props")
scene.collection.children.link(COL)


def add(name, data, matrix=None, parent=None):
    ob = bpy.data.objects.new(name, data)
    COL.objects.link(ob)
    if parent is not None:
        ob.parent = parent
    if matrix is not None:
        ob.matrix_basis = matrix
    return ob


# --------------------------------------------------------------------------- texture helpers (numpy, tileable)
def fft_noise(n, m, beta, sx, sy, seed):
    """Tileable fractal noise. Features are long along the axis with the LARGER weight (sx: columns, sy: rows)."""
    g = np.random.default_rng(seed)
    F = np.fft.fft2(g.standard_normal((m, n)))
    fx = np.fft.fftfreq(n)[None, :] * n * sx
    fy = np.fft.fftfreq(m)[:, None] * m * sy
    k = np.sqrt(fx ** 2 + fy ** 2)
    k[0, 0] = 1
    out = np.real(np.fft.ifft2(F / k ** beta))
    out -= out.min()
    return out / out.max()


def to_srgb(lin):
    lin = np.clip(lin, 0, 1)
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(lin, 1 / 2.4) - 0.055)


def save(name, arr, noncolor=False, alpha=None):
    """arr: HxWx3 (linear colour, or raw data if noncolor). Row 0 = top of the image."""
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, -1)
    h, w, _ = arr.shape
    px = np.ones((h, w, 4), np.float32)
    px[..., :3] = arr if noncolor else to_srgb(arr)
    if alpha is not None:
        px[..., 3] = alpha
    px = px[::-1]
    img = bpy.data.images.new(name, w, h, alpha=alpha is not None)
    img.pixels.foreach_set(np.clip(px, 0, 1).ravel())
    img.filepath_raw = os.path.join(TEX, name + ".png")
    img.file_format = 'PNG'
    img.save()
    if noncolor:
        img.colorspace_settings.name = 'Non-Color'
    return img


def half(a):
    """2x2 box downsample (keeps the texture tileable)."""
    return 0.25 * (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2])


def nmap(name, h, strength, down=1):
    """Normal map from height, built at full res then downsampled (smaller WebP, same look at distance)."""
    n = normal_from(h, strength)
    for _ in range(down):
        n = half(n)
    n = (n - 0.5) * 2
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return save(name, n * 0.5 + 0.5, True)


def normal_from(h, strength):
    """Tangent-space normal from a height map (rows = -v)."""
    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 0.5
    gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 0.5
    nx, ny = -gx * strength, gy * strength
    ln = np.sqrt(nx ** 2 + ny ** 2 + 1)
    return np.stack([nx / ln, ny / ln, 1 / ln], -1) * 0.5 + 0.5


def lerp3(a, b, t):
    return np.asarray(a) + (np.asarray(b) - np.asarray(a)) * t[..., None]


def blur(a, r):
    """Cheap tileable box blur (r passes of 3-tap)."""
    for _ in range(r):
        a = (a + np.roll(a, 1, 0) + np.roll(a, -1, 0) + np.roll(a, 1, 1) + np.roll(a, -1, 1)) / 5
    return a


# --------------------------------------------------------------------------- textures
def tex_wood(N=1024):
    """Oiled cherry/oak: grain runs along v (image rows), u across. 1 tile ~ 0.35 m."""
    yy, xx = np.mgrid[0:N, 0:N] / N
    warp = fft_noise(N, N, 1.8, 1.0, 5.0, 11)        # slow drift of the grain lines, long along v
    long = fft_noise(N, N, 1.1, 1.0, 14.0, 12)       # streaks along v
    fine = fft_noise(N, N, 0.9, 1.0, 30.0, 13)
    rings = np.sin((xx * 7 + warp * 0.9 + 0.12 * long) * 2 * math.pi)  # straight / rift grain lines
    lines = np.clip(np.abs(rings) ** 6, 0, 1)
    pores = np.clip((fft_noise(N, N, 0.35, 1.0, 9.0, 14) - 0.62) * 5, 0, 1)
    t = np.clip(0.55 * long + 0.25 * fine + 0.2 * warp, 0, 1)
    alb = lerp3((0.052, 0.022, 0.009), (0.165, 0.080, 0.032), t ** 1.15)
    alb *= (1 - 0.30 * lines - 0.35 * pores)[..., None]
    h = 0.35 * long + 0.3 * fine - 0.8 * blur(pores, 1) - 0.1 * lines
    rough = 0.42 + 0.18 * pores + 0.10 * (1 - t) + 0.05 * fine
    return save("wood_albedo", alb), nmap("wood_normal", h, 5.0, 1), save("wood_rough", rough, True)


def tex_tartan(N=1024):
    """Wool tartan, 2/2 twill. Red ground, green + navy blocks, cream and gold over-checks. 1 tile ~ 0.30 m."""
    red, dred = np.array([0.26, 0.009, 0.012]), np.array([0.13, 0.006, 0.008])
    green, navy = np.array([0.018, 0.075, 0.035]), np.array([0.010, 0.014, 0.040])
    cream, gold = np.array([0.62, 0.52, 0.36]), np.array([0.50, 0.30, 0.04])
    sett = [(red, 22), (navy, 4), (red, 4), (green, 18), (red, 3), (cream, 2), (red, 3), (green, 18), (red, 4),
            (navy, 4), (red, 22), (gold, 2), (dred, 8), (cream, 2), (dred, 8), (gold, 2)]
    seq = []
    for c, k in sett:
        seq += [c] * k
    seq = seq + seq[::-1]  # symmetric sett
    tp = 4  # pixels per thread
    nthr = N // tp
    seq = np.array([seq[i % len(seq)] for i in range(nthr)])
    idx = np.arange(N) // tp
    warp_c = seq[idx][None, :, :] * np.ones((N, 1, 1))
    weft_c = seq[idx][:, None, :] * np.ones((1, N, 1))
    ix, iy = np.meshgrid(idx, idx)
    over = ((ix + iy) % 4) < 2  # 2/2 twill
    col = np.where(over[..., None], warp_c, weft_c)
    # thread relief: cylinders across the visible float
    yy, xx = np.mgrid[0:N, 0:N]
    fx = (xx % tp + 0.5) / tp
    fy = (yy % tp + 0.5) / tp
    bump = np.where(over, np.sin(fx * math.pi), np.sin(fy * math.pi)) ** 0.7
    # float shaping along the 2-thread float
    fl = np.where(over, ((iy - ix) % 4 + fy) / 2, ((iy - ix - 2) % 4 + fx) / 2)
    bump *= 0.6 + 0.4 * np.sin(np.clip(fl, 0, 1) * math.pi)
    fuzz = fft_noise(N, N, 0.7, 1, 1, 21)
    slub = fft_noise(N, N, 1.2, 1.0, 0.15, 22)
    col = col * (0.80 + 0.22 * bump + 0.12 * (fuzz - 0.5) + 0.12 * (slub - 0.5))[..., None]
    h = bump + 0.3 * fuzz
    rough = 0.82 + 0.12 * fuzz
    return save("tartan_albedo", col), nmap("tartan_normal", h, 1.6, 1), rough


NORDIC = [  # 32x32 stitch chart, rows top->bottom. . red  c cream  g green
    "................................",
    "................................",
    "................................",
    "cccccccccccccccccccccccccccccccc",
    "c.c.c.c.c.c.c.c.c.c.c.c.c.c.c.c.",
    "cccccccccccccccccccccccccccccccc",
    "cccccccccccccccccccccccccccccccc",
    "ccc...ccccccccc...ccccccccc...cc",
    "cc.....ccccccc.....ccccccc.....c",
    "cccc.ccc...ccccc.ccc...ccccc.ccc",
    "c.c.c.c.c.c.c.c.c.c.c.c.c.c.c.c.",
    "cc.c...c.c.c.c.c.c...c.c.c.c.c.c",
    "c...g...c...c...g...c...c...g...",
    "...ggg.....c...ggg.....c...ggg..",
    "..ggggg...ccc.ggggg...ccc.ggggg.",
    ".ggggggg.ccccggggggg.ccccggggggg",
    "..ggggg...ccc.ggggg...ccc.ggggg.",
    "...ggg.....c...ggg.....c...ggg..",
    "c...g...c...c...g...c...c...g...",
    "cc.c...c.c.c.c.c.c...c.c.c.c.c.c",
    "c.c.c.c.c.c.c.c.c.c.c.c.c.c.c.c.",
    "cccc.ccc...ccccc.ccc...ccccc.ccc",
    "cc.....ccccccc.....ccccccc.....c",
    "ccc...ccccccccc...ccccccccc...cc",
    "cccccccccccccccccccccccccccccccc",
    "cccccccccccccccccccccccccccccccc",
    "c.c.c.c.c.c.c.c.c.c.c.c.c.c.c.c.",
    "cccccccccccccccccccccccccccccccc",
    "................................",
    "................................",
    "................................",
    "................................",
]


def tex_knit(N=1024):
    """Stockinette V-stitches with a Nordic chart (rows 0..31). 32 stitches per tile (~0.24 m, chunky wool).
    Rows 28..31 + 0..2 of the chart are plain red: scarves / hats map their v into that band."""
    cols = {".": (0.30, 0.012, 0.016), "c": (0.60, 0.53, 0.40), "g": (0.020, 0.080, 0.040)}
    S = N // 32  # px per stitch (32)
    chart = np.array([[cols[c] for c in row] for row in NORDIC])  # 32x32x3
    yy, xx = np.mgrid[0:N, 0:N]
    sx, sy = xx // S, yy // S
    lx, ly = (xx % S + 0.5) / S, (yy % S + 0.5) / S
    col = chart[sy % 32, sx % 32]
    # each stitch = two legs leaning in (V). leg axis from top-outer to bottom-centre.
    side = np.where(lx < 0.5, -1.0, 1.0)
    px_ = np.abs(lx - 0.5) * 2  # 0 centre .. 1 edge
    # distance to a slanted ellipse: centre at (0.5, 0.5), slanted so the V points down
    ax = px_ - (0.30 + 0.38 * (1 - ly))  # leg centreline moves outward toward the top
    leg = np.clip(1 - (ax / 0.34) ** 2 - ((ly - 0.5) / 0.62) ** 2, 0, 1) ** 0.6
    ply = 0.5 + 0.5 * np.sin((ly * 3.0 + px_ * 1.2 * side * side + side * 0.2) * 2 * math.pi)  # yarn twist
    h = leg * (0.85 + 0.15 * ply)
    fuzz = fft_noise(N, N, 0.6, 1, 1, 31)
    halo = blur(fft_noise(N, N, 1.0, 1, 1, 32), 2)
    shade = (0.55 + 0.45 * h) * (0.9 + 0.2 * (fuzz - 0.5)) * (0.92 + 0.16 * (halo - 0.5))
    alb = col * shade[..., None]
    return save("knit_albedo", alb), nmap("knit_normal", h + 0.15 * fuzz, 2.6, 1)


def tex_sherpa(N=512, name="sherpa", lo=(0.20, 0.155, 0.10), hi=(0.46, 0.39, 0.29)):
    """Cream sherpa fleece: tight curly nubs."""
    a = fft_noise(N, N, 0.9, 1, 1, 41)
    b = fft_noise(N, N, 1.4, 1, 1, 42)
    yy, xx = np.mgrid[0:N, 0:N] / N
    curls = np.sin((xx * 60 + 4 * b) * 2 * math.pi) * np.sin((yy * 60 + 4 * a) * 2 * math.pi)
    h = np.clip(0.5 + 0.5 * curls, 0, 1) ** 1.5 * 0.6 + 0.4 * a
    alb = lerp3(lo, hi, np.clip(0.3 + 0.7 * h, 0, 1))
    return save(name + "_albedo", alb), nmap(name + "_normal", h, 4.0, 1)


def tex_fur(N=1024):
    """Golden retriever coat detail, 1 tile ~ 9 cm. Strands run along v (rows), tips toward +v. Albedo is the
    LIGHTEST coat tone; vertex colours darken it per region so belly/feathering stay cream-gold. Large-scale
    contrast is kept low so the per-bone UV seams vanish; direction lives in the fine strands + normal map."""
    s_fine = fft_noise(N, N, 0.55, 1.0, 60.0, 51)   # single hairs
    s_mid = fft_noise(N, N, 0.9, 1.0, 18.0, 52)     # strand bundles
    locks = fft_noise(N, N, 1.25, 1.0, 5.0, 53)     # locks / clumps
    big = fft_noise(N, N, 1.8, 1.0, 1.5, 54)
    h = 0.40 * s_fine + 0.35 * s_mid + 0.35 * locks
    h = (h - h.min()) / (h.max() - h.min())
    gap = np.clip(1 - h * 1.6, 0, 1) ** 2  # shadowed roots between locks
    t = np.clip(0.55 * s_fine + 0.45 * s_mid + 0.10 * (big - 0.5), 0, 1)
    alb = lerp3((0.30, 0.10, 0.020), (0.84, 0.43, 0.11), t ** 0.9)
    alb *= (1 - 0.45 * gap)[..., None]
    rough = 0.60 + 0.25 * gap + 0.10 * (1 - s_fine)
    hn = 0.55 * s_fine + 0.30 * s_mid + 0.45 * locks
    return save("fur_albedo", alb), nmap("fur_normal", hn, 9.0, 1), save("fur_rough", rough, True)


def tex_fur_cards(N=512, cols=4, name="fur_cards", tint=(0.72, 0.38, 0.10)):
    """Hair-clump cards: 4 variants side by side; root at v=0 (bottom), tips at v=1. RGB = lightest coat tone
    darkening toward the root; A = strand coverage (alpha-tested at 0.5)."""
    g = np.random.default_rng(71)
    A = np.zeros((N, N), np.float32)
    L = np.zeros((N, N), np.float32)
    cw = N // cols
    for k in range(cols):
        for sidx in range(30):
            x0 = (0.06 + 0.88 * g.random()) * cw + k * cw
            ln = 0.50 + 0.48 * g.random() ** 0.7
            bend = (g.random() - 0.5) * 0.45 * cw
            # strands converge toward the clump centre at the tip
            conv = ((k + 0.5) * cw - x0) * 0.35 * g.random()
            w0 = 0.9 + 1.3 * g.random()
            br = 0.80 + 0.22 * g.random()
            ph = g.random() * 6.3
            for t in np.linspace(0, 1, 150):
                cx = x0 + bend * t * t + conv * t + 1.6 * math.sin(t * 7 + ph)
                cy = (1 - t * ln) * (N - 1)
                r = w0 * (1 - 0.88 * t)
                x0i, x1i = int(max(cx - r - 2, k * cw)), int(min(cx + r + 3, (k + 1) * cw))
                y0i, y1i = int(max(cy - r - 2, 0)), int(min(cy + r + 3, N))
                if x1i <= x0i or y1i <= y0i:
                    continue
                yy, xx = np.mgrid[y0i:y1i, x0i:x1i]
                a = np.clip(r + 0.6 - np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2), 0, 1)
                lum = br * (0.70 + 0.30 * t ** 0.7)
                sub = A[y0i:y1i, x0i:x1i]
                m = a > sub
                L[y0i:y1i, x0i:x1i][m] = lum
                A[y0i:y1i, x0i:x1i] = np.maximum(sub, a)
    L = np.where(A > 0, L, blur(L, 2) * 1.2)
    alb = np.clip(L, 0, 1.1)[..., None] * np.array(tint)
    return save(name, np.clip(alb, 0, 1), alpha=np.clip(A * 1.15, 0, 1))


def tex_nose(N=256):
    """Dog nose leather: cobbled pebbles."""
    yy, xx = np.mgrid[0:N, 0:N] / N
    g = np.random.default_rng(61)
    pts = g.random((420, 2))
    d = np.full((N, N), 9.0)
    for p in pts:
        dx = np.abs(xx - p[0]); dx = np.minimum(dx, 1 - dx)
        dy = np.abs(yy - p[1]); dy = np.minimum(dy, 1 - dy)
        d = np.minimum(d, np.sqrt(dx * dx + dy * dy))
    h = np.clip(1 - d * 30, 0, 1) ** 0.5
    alb = lerp3((0.008, 0.006, 0.005), (0.026, 0.020, 0.017), h)
    return save("nose_albedo", alb), save("nose_normal", normal_from(h, 3.0), True)


log("textures")
WOOD_A, WOOD_N, WOOD_R = tex_wood()
TART_A, TART_N, _ = tex_tartan()
KNIT_A, KNIT_N = tex_knit()
SHER_A, SHER_N = tex_sherpa()
FUR_A, FUR_N, FUR_R = tex_fur()
NOSE_A, NOSE_N = tex_nose()
CARD_A = tex_fur_cards()
if ONLY == "tex":
    sys.exit(0)


# --------------------------------------------------------------------------- materials
def mat(name, albedo=None, normal=None, nstr=1.0, rough=0.6, rough_tex=None, color=(1, 1, 1), sheen=0.0,
        spec=0.5, vcol=True, sheen_tint=(1, 1, 1)):
    """Principled + optional albedo/normal/roughness maps. Base colour = albedo x vertex colour 'Col'
    (exported as COLOR_0; three.js multiplies it in when vertexColors is on, which GLTFLoader does)."""
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Specular IOR Level"].default_value = spec
    if sheen:  # glTF sheenColorFactor = Sheen Tint (the weight only gates export) -> bake weight into the tint
        b.inputs["Sheen Weight"].default_value = 1.0
        b.inputs["Sheen Roughness"].default_value = 0.4
        b.inputs["Sheen Tint"].default_value = (*[sheen * c for c in sheen_tint], 1)
    m.use_backface_culling = True
    src = None
    if albedo:
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = albedo
        src = t.outputs["Color"]
    if vcol:
        vc = nt.nodes.new("ShaderNodeVertexColor")
        vc.layer_name = "Col"
        if src is not None:
            mx = nt.nodes.new("ShaderNodeMix")
            mx.data_type = 'RGBA'
            mx.blend_type = 'MULTIPLY'
            mx.inputs["Factor"].default_value = 1.0
            nt.links.new(src, mx.inputs[6])
            nt.links.new(vc.outputs["Color"], mx.inputs[7])
            src = mx.outputs[2]
        else:
            src = vc.outputs["Color"]
    if src is not None:
        nt.links.new(src, b.inputs["Base Color"])
    if normal:
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = normal
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = nstr
        nt.links.new(t.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], b.inputs["Normal"])
    if rough_tex:
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = rough_tex
        sp = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(t.outputs["Color"], sp.inputs["Color"])
        nt.links.new(sp.outputs["Green"], b.inputs["Roughness"])
    return m


M = dict(
    wood=mat("Prop_Wood", WOOD_A, WOOD_N, 0.45, rough_tex=WOOD_R, spec=0.5),
    tartan=mat("Prop_Tartan", TART_A, TART_N, 1.0, rough=0.88, sheen=0.15),
    knit=mat("Prop_Knit", KNIT_A, KNIT_N, 1.2, rough=0.92, sheen=0.25),
    sherpa=mat("Prop_Sherpa", SHER_A, SHER_N, 1.0, rough=0.95, sheen=0.3, sheen_tint=(0.9, 0.82, 0.7)),
    fur=mat("Dog_Fur", FUR_A, FUR_N, 1.3, rough_tex=FUR_R, sheen=0.2, spec=0.3, sheen_tint=(0.95, 0.66, 0.32)),
    nose=mat("Dog_Nose", NOSE_A, NOSE_N, 0.3, rough=0.42, vcol=False),
    velvet=mat("Prop_Velvet", None, SHER_N, 0.35, rough=0.75, color=(0.20, 0.005, 0.010), sheen=0.6,
               sheen_tint=(0.75, 0.22, 0.22), vcol=False),
    cards=mat("Dog_FurCards", CARD_A, None, rough=0.72, sheen=0.2, spec=0.3, sheen_tint=(0.95, 0.66, 0.32)),
)
_nt = M["cards"].node_tree
_tx = next(n for n in _nt.nodes if n.type == 'TEX_IMAGE')
_rd = _nt.nodes.new("ShaderNodeMath")
_rd.operation = 'ROUND'
_nt.links.new(_tx.outputs["Alpha"], _rd.inputs[0])
_nt.links.new(_rd.outputs[0], _nt.nodes["Principled BSDF"].inputs["Alpha"])
M["cards"].use_backface_culling = False


# --------------------------------------------------------------------------- geometry helpers
def mesh(name, verts, faces, uvs=None, cols=None, smooth=True, material=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], [tuple(f) for f in faces])
    if uvs is not None:  # per-vertex uvs
        uvl = me.uv_layers.new(name="UVMap")
        li = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", li)
        uvl.data.foreach_set("uv", np.asarray(uvs, np.float32)[li].ravel())
    ca = me.color_attributes.new("Col", 'FLOAT_COLOR', 'POINT')
    a = np.ones((len(me.vertices), 4), np.float32)
    if cols is not None:
        a[:, :3] = np.asarray(cols, np.float32)[:, :3]
    ca.data.foreach_set("color", a.ravel())
    me.color_attributes.active_color = ca
    me.polygons.foreach_set("use_smooth", [smooth] * len(me.polygons))
    me.validate()
    me.update()
    if material:
        me.materials.append(material)
    return me


def frames(pts, ref):
    """Parallel-transport frames along a polyline. Returns tangents, normals (start ~ ref), binormals."""
    P = [Vector(p) for p in pts]
    closed = (P[0] - P[-1]).length < 1e-6
    T = []
    for i in range(len(P)):
        if closed and i in (0, len(P) - 1):
            a, b = P[-2], P[1]
        else:
            a, b = P[max(i - 1, 0)], P[min(i + 1, len(P) - 1)]
        T.append((b - a).normalized())
    N = []
    n = Vector(ref)
    n = (n - T[0] * n.dot(T[0])).normalized()
    for i in range(len(P)):
        if i:
            axis = T[i - 1].cross(T[i])
            if axis.length > 1e-8:
                ang = T[i - 1].angle(T[i])
                n = Matrix.Rotation(ang, 3, axis.normalized()) @ n
            n = (n - T[i] * n.dot(T[i])).normalized()
        N.append(n.copy())
    B = [T[i].cross(N[i]) for i in range(len(P))]
    return P, T, N, B


class Builder:
    """Accumulates geometry (verts, faces, per-vertex uv, per-vertex tone) for one merged mesh."""

    def __init__(self):
        self.v, self.f, self.uv, self.c = [], [], [], []

    def sweep(self, pts, prof, sides=12, e=1.0, ref=(1, 0, 0), uvk=1 / 0.35, caps=True, tone=(1, 1, 1),
              tone_fn=None, twist=0.0, uvf=None):
        """Tube along pts. prof(s) -> (rx, ry): half-widths along N and B. e<1: rounded-rect section.
        UV: v along the path (wood grain), u around. tone_fn(s, ang, p) -> rgb multiplier."""
        P, T, N, B = frames(pts, ref)
        L = [0.0]
        for i in range(1, len(P)):
            L.append(L[-1] + (P[i] - P[i - 1]).length)
        tot = L[-1]
        ou, ov = rng.random(), rng.random()
        o = len(self.v)
        sg = lambda x: math.copysign(abs(x) ** e, x)
        for i, p in enumerate(P):
            s = L[i] / tot if tot else 0
            rx, ry = prof(s)
            per = math.pi * (rx + ry)
            for k in range(sides + 1):
                ang = 2 * math.pi * k / sides + twist
                q = p + N[i] * sg(math.cos(ang)) * rx + B[i] * sg(math.sin(ang)) * ry
                self.v.append(q)
                self.uv.append(uvf(L[i], ang) if uvf else (ou + k / sides * per * uvk, ov + L[i] * uvk))
                c = tone_fn(s, ang, q) if tone_fn else tone
                self.c.append(c)
        n = len(P)
        for i in range(n - 1):
            for k in range(sides):
                a = o + i * (sides + 1) + k
                self.f.append((a, a + 1, a + sides + 2, a + sides + 1))
        if caps:
            for i, rev in ((0, True), (n - 1, False)):
                c0 = len(self.v)
                self.v.append(P[i])
                self.uv.append((ou, ov + L[i] * uvk))
                self.c.append(tone_fn(1.0 * (i > 0), 0, P[i]) if tone_fn else tone)
                ring = [o + i * (sides + 1) + k for k in range(sides)]
                for k in range(sides):
                    a, b = ring[k], ring[(k + 1) % sides]
                    self.f.append((c0, b, a) if rev else (c0, a, b))
        return self

    def turned(self, a, b, knots, sides=12, bow=None, tone=(1, 1, 1), uvk=1 / 0.35, steps=None):
        """Lathe-turned part from a to b. knots: [(s, r), ...]; samples densely where the radius changes."""
        a, b = Vector(a), Vector(b)
        ks = np.array([k[0] for k in knots])
        rs = np.array([k[1] for k in knots])
        if steps is None:
            ss = sorted(set([0.0, 1.0] + [float(x) for x in ks] +
                            [float(x) for x in np.linspace(0, 1, 9)]))
        else:
            ss = list(np.linspace(0, 1, steps))
        # smooth the knot polyline a little (cosine interp)
        def r_at(s):
            j = int(np.clip(np.searchsorted(ks, s) - 1, 0, len(ks) - 2))
            t = (s - ks[j]) / max(ks[j + 1] - ks[j], 1e-6)
            t = 0.5 - 0.5 * math.cos(math.pi * np.clip(t, 0, 1))
            return rs[j] + (rs[j + 1] - rs[j]) * t
        d = b - a
        side = d.cross(Vector((0, 0, 1)))
        if side.length < 1e-6:
            side = Vector((1, 0, 0))
        side.normalize()
        bdir = d.cross(side).normalized()
        pts = []
        for s in ss:
            p = a + d * s
            if bow:
                p = p + bdir * bow * math.sin(math.pi * s)
            pts.append(p)
        return self.sweep(pts, lambda s: (r_at(s), r_at(s)), sides, 1.0, ref=side, uvk=uvk, tone=tone)

    def add_mesh(self, verts, faces, uvs, tone=(1, 1, 1)):
        o = len(self.v)
        self.v += [Vector(v) for v in verts]
        self.uv += list(uvs)
        self.c += [tone] * len(verts)
        self.f += [tuple(i + o for i in f) for f in faces]
        return self

    def build(self, name, material, parent=None, smooth=True):
        me = mesh(name, self.v, self.f, self.uv, self.c, smooth, material)
        return add(name, me, parent=parent)


def superellipsoid(c, size, e1=0.3, e2=0.3, nu=32, nv=16, deform=None, uvfn=None):
    """Closed superellipsoid (e1 horizontal / e2 vertical roundness). deform(p, (u,v)) -> p.
    Returns verts, faces, uvs. Poles fanned."""
    sx, sy, sz = size
    sg = lambda x, e: math.copysign(abs(x) ** e, x)
    V, F, U = [], [], []
    for i in range(1, nv):
        th = -math.pi / 2 + math.pi * i / nv
        for k in range(nu):
            fi = 2 * math.pi * k / nu
            p = Vector((sg(math.cos(th), e2) * sg(math.cos(fi), e1) * sx / 2,
                        sg(math.cos(th), e2) * sg(math.sin(fi), e1) * sy / 2,
                        sg(math.sin(th), e2) * sz / 2))
            if deform:
                p = deform(p, (k / nu, i / nv))
            V.append(Vector(c) + p)
            U.append(uvfn(p) if uvfn else (k / nu, i / nv))
    for i in range(nv - 2):
        for k in range(nu):
            k2 = (k + 1) % nu
            a, b = i * nu, (i + 1) * nu
            F.append((a + k, a + k2, b + k2, b + k))
    for pole, ring, rev in ((-1, 0, True), (1, (nv - 2) * nu, False)):
        p = Vector((0, 0, pole * sz / 2))
        if deform:
            p = deform(p, (0.5, 0 if pole < 0 else 1))
        V.append(Vector(c) + p)
        U.append(uvfn(p) if uvfn else (0.5, 0 if pole < 0 else 1))
        ci = len(V) - 1
        for k in range(nu):
            a, b = ring + k, ring + (k + 1) % nu
            F.append((ci, b, a) if not rev else (ci, a, b))
    return V, F, U


def pillow(w, d, t, n=22, pinch=0.08, p=2.2, a=0.55, wrinkle=0.0, seed=0, corner_ears=0.0):
    """Stuffed pillow: two quilted faces sharing a seam. Centred at origin, seam in the XY plane.
    Returns verts, faces, uvs (planar, metres)."""
    V, F, U = [], [], []
    idx = {}
    ph = Vector((seed * 3.1, seed * 1.7, seed * 0.3))
    for side in (1, -1):
        for j in range(n + 1):
            for i in range(n + 1):
                u, v = -1 + 2 * i / n, -1 + 2 * j / n
                border = i in (0, n) or j in (0, n)
                if border and (i, j) in idx:
                    continue
                f = (max(0.0, 1 - abs(u) ** p) * max(0.0, 1 - abs(v) ** p)) ** a
                x = u * w / 2 * (1 - pinch * (1 - v * v) * abs(u) ** 2)
                y = v * d / 2 * (1 - pinch * (1 - u * u) * abs(v) ** 2)
                cx = corner_ears * (abs(u * v) ** 6)
                x *= 1 + cx
                y *= 1 + cx
                z = side * t / 2 * f
                if wrinkle:
                    z += wrinkle * f ** 0.5 * (noise.noise(Vector((x * 9, y * 9, side)) + ph)) * t
                V.append(Vector((x, y, z)))
                U.append((x, y))
                idx[(i, j) if border else (i, j, side)] = len(V) - 1
        for j in range(n):
            for i in range(n):
                def g(ii, jj):
                    return idx[(ii, jj)] if (ii in (0, n) or jj in (0, n)) else idx[(ii, jj, side)]
                q = (g(i, j), g(i + 1, j), g(i + 1, j + 1), g(i, j + 1))
                F.append(q if side > 0 else q[::-1])
    return V, F, U


def transform(V, mtx):
    return [mtx @ Vector(v) for v in V]


def knot_fn(knots):
    ks = np.array([k[0] for k in knots])
    rs = np.array([k[1] for k in knots])

    def r_at(s):
        j = int(np.clip(np.searchsorted(ks, s) - 1, 0, len(ks) - 2))
        t = (s - ks[j]) / max(ks[j + 1] - ks[j], 1e-6)
        t = 0.5 - 0.5 * math.cos(math.pi * float(np.clip(t, 0, 1)))
        return rs[j] + (rs[j + 1] - rs[j]) * t
    return r_at


def bezier(pts, n):
    """Polyline through a Bezier with control points pts (any degree)."""
    P = [Vector(p) for p in pts]
    out = []
    for i in range(n + 1):
        t = i / n
        Q = P[:]
        while len(Q) > 1:
            Q = [Q[j].lerp(Q[j + 1], t) for j in range(len(Q) - 1)]
        out.append(Q[0])
    return out


# =========================================================================== ROCKING CHAIR
ROCK_R = 1.0          # rocker arc radius (m); arc centre at (0, 0, ROCK_R) in Blender chair space
ROCK_X = 0.262        # rocker centre-plane |x|
ROCK_Y0, ROCK_Y1 = -0.46, 0.50
SEAT_Z = 0.43         # seat top, centre


def rocker_bottom(y):
    return ROCK_R - math.sqrt(ROCK_R ** 2 - y * y)


def build_chair():
    log("chair")
    root = add("RockingChair", None)
    root.empty_display_size = 0.3
    wood = Builder()
    tone = lambda k=0.07: tuple([0.84 * (1 + rng.uniform(-k, k))] * 3)

    # --- rockers: bottom edge exactly on the arc (so the site can roll the chair), ends curl up a touch
    for sx in (-1, 1):
        pts, hs = [], []
        n = 40
        for i in range(n + 1):
            s = i / n
            y = ROCK_Y0 + (ROCK_Y1 - ROCK_Y0) * s
            zb = rocker_bottom(y)
            if y > 0.36:
                zb += 0.9 * (y - 0.36) ** 2       # back heel curls up
            if y < -0.38:
                zb += 0.6 * (y + 0.38) ** 2
            h = 0.058 - 0.026 * abs(2 * s - 1) ** 2
            pts.append(Vector((sx * ROCK_X, y, zb + h / 2 + 0.002)))  # +0.002: profile pad (see prof)
            hs.append(h)

        def prof(s, hs=hs):
            h = hs[min(int(round(s * 40)), 40)]
            end = min(s, 1 - s)
            k = math.sqrt(max(0.0, 1 - max(0.0, (0.03 - end) / 0.03) ** 2)) if end < 0.03 else 1.0
            return 0.0145 * (0.6 + 0.4 * k), h / 2 * k + 0.002
        wood.sweep(pts, prof, sides=12, e=0.32, ref=(1, 0, 0), tone=tone())

    # --- seat: saddled plank, wider at the front, waterfall front edge
    def seat_def(p, uv):
        y = p.y
        p.x *= 1 + 0.07 * (-y / 0.22)
        if p.z > 0:
            for cx in (-0.105, 0.105):
                p.z -= 0.009 * math.exp(-((p.x - cx) ** 2 / 0.006 + (p.y - 0.01) ** 2 / 0.012))
            p.z -= 0.006 * max(0.0, (-p.y - 0.15) / 0.07) ** 2   # front roll-over
        return p
    V, F, U = superellipsoid((0, 0, 0), (0.47, 0.44, 0.042), e1=0.22, e2=0.45, nu=40, nv=10, deform=seat_def,
                             uvfn=lambda p: (p.y / 0.35 + 0.3, p.x / 0.35 + 0.1))
    tilt = Matrix.Translation((0, -0.025, SEAT_Z - 0.021)) @ Matrix.Rotation(math.radians(-4.0), 4, 'X')
    wood.add_mesh(transform(V, tilt), F, U, tone=tone())
    seat_top = lambda x, y: SEAT_Z - 0.0 - math.tan(math.radians(4.0)) * (y + 0.025)

    # --- legs (turned), set into rockers and seat
    leg_k = [(0, 0.019), (0.08, 0.022), (0.12, 0.019), (0.30, 0.020), (0.55, 0.0245), (0.72, 0.021),
             (0.78, 0.024), (0.83, 0.019), (0.93, 0.0195), (1, 0.018)]
    legs = {}
    for sx in (-1, 1):
        for yy, top in ((-0.205, (0.214, -0.19)), (0.205, (0.204, 0.165))):
            a = Vector((sx * ROCK_X, yy, rocker_bottom(yy) + 0.035))
            b = Vector((sx * top[0], top[1], seat_top(sx * top[0], top[1]) - 0.02))
            wood.turned(a, b, leg_k, sides=10, tone=tone())
            legs[(sx, yy > 0)] = (a, b)
    # stretchers
    st_k = [(0, 0.0115), (0.12, 0.013), (0.5, 0.0155), (0.88, 0.013), (1, 0.0115)]
    for sx in (-1, 1):
        fa, fb = legs[(sx, False)]
        ba, bb = legs[(sx, True)]
        wood.turned(fa.lerp(fb, 0.33), ba.lerp(bb, 0.33), st_k, sides=10, tone=tone())
    fa, fb = legs[(-1, False)]
    ga, gb = legs[(1, False)]
    wood.turned(fa.lerp(fb, 0.24), ga.lerp(gb, 0.24),
                [(0, 0.011), (0.2, 0.013), (0.42, 0.0125), (0.47, 0.017), (0.5, 0.0125), (0.53, 0.017),
                 (0.58, 0.0125), (0.8, 0.013), (1, 0.011)], sides=10, tone=tone())
    ba, bb = legs[(-1, True)]
    ca, cb = legs[(1, True)]
    wood.turned(ba.lerp(bb, 0.40), ca.lerp(cb, 0.40), st_k, sides=10, tone=tone())

    # --- back posts with finials (bowed for the lumbar), raked back
    post_k = knot_fn([(0, 0.0205), (0.55, 0.019), (0.86, 0.0165), (0.885, 0.0125), (0.90, 0.0185),
                      (0.915, 0.012), (0.935, 0.0205), (0.965, 0.0215), (0.985, 0.014), (1.0, 0.003)])
    posts = {}
    for sx in (-1, 1):
        body = bezier([(sx * 0.206, 0.162, SEAT_Z - 0.06), (sx * 0.222, 0.205, 0.72), (sx * 0.246, 0.372, 1.02)], 16)
        tip = body[-1] + (body[-1] - body[-2]).normalized() * 0.075
        pts = body + [body[-1].lerp(tip, t) for t in (0.2, 0.4, 0.55, 0.7, 0.8, 0.9, 0.95, 1.0)]
        wood.sweep(pts, lambda s: (post_k(s), post_k(s)), sides=10, e=1.0, ref=(1, 0, 0), tone=tone())
        posts[sx] = body

    # --- crest rail: steam-bent, arched top edge, leaning back with the posts
    rake = math.radians(16)
    face_n = Vector((0, math.cos(rake), -math.sin(rake)))
    pts = []
    for i in range(25):
        x = -0.262 + 0.524 * i / 24
        w = 1 - (x / 0.262) ** 2
        pts.append(Vector((x, 0.352 + 0.034 * w, 0.975 + 0.016 * w)))
    wood.sweep(pts, lambda s: (0.0125, 0.034 + 0.017 * (1 - (2 * s - 1) ** 2)), sides=16, e=0.38,
               ref=face_n, tone=tone())

    # --- back spindles, fanned, with a gentle lumbar bow
    sp_k = [(0, 0.0095), (0.2, 0.0122), (0.4, 0.0118), (0.75, 0.0094), (1, 0.0082)]
    for i, xt in enumerate(np.linspace(-0.168, 0.168, 7)):
        xb = xt * 0.88
        w = 1 - (xt / 0.262) ** 2
        a = Vector((xb, 0.142, seat_top(xb, 0.142) - 0.015))
        b = Vector((xt, 0.352 + 0.034 * w - 0.008, 0.975 + 0.016 * w - 0.02))
        wood.turned(a, b, sp_k, sides=8, bow=-0.022, tone=tone(0.04), steps=9)

    # --- arms: flat, wide pads worn pale on top toward the front
    for sx in (-1, 1):
        pts = bezier([(sx * 0.222, 0.262, 0.655), (sx * 0.262, 0.08, 0.655), (sx * 0.292, -0.16, 0.645),
                      (sx * 0.292, -0.285, 0.632)], 26)

        def aprof(s):
            w = 0.027 + 0.014 * max(0.0, (s - 0.55) / 0.45) ** 1.5
            end = 1 - s
            k = math.sqrt(max(0.0, 1 - ((0.05 - end) / 0.05) ** 2)) if end < 0.05 else 1.0
            return w * (0.35 + 0.65 * k), 0.0115 * (0.5 + 0.5 * k)

        base = tone()[0]

        def atone(s, ang, q, base=base):
            top = max(0.0, math.sin(ang))
            wear = top * max(0.0, (s - 0.35) / 0.65) ** 1.2
            b = min(1.0, base * (1 + 0.32 * wear))
            return (b, b * (1 + 0.02 * wear), b * (1 + 0.06 * wear))
        wood.sweep(pts, aprof, sides=12, e=0.42, ref=(1, 0, 0), tone_fn=atone)
        # front arm post (vase turned) + one plain arm spindle
        wood.turned((sx * 0.232, -0.195, seat_top(0.232, -0.195) - 0.015), (sx * 0.284, -0.205, 0.64),
                    [(0, 0.013), (0.1, 0.017), (0.16, 0.014), (0.42, 0.021), (0.62, 0.0145), (0.72, 0.018),
                     (0.78, 0.0125), (1, 0.0125)], sides=12, tone=tone())
        for yy in (-0.06, 0.08):
            xa = 0.225 + 0.005 * (yy < 0)
            wood.turned((sx * xa, yy, seat_top(xa, yy) - 0.012),
                        (sx * (0.264 - 0.012 * (yy > 0)), yy - 0.01, 0.648),
                        [(0, 0.0085), (0.3, 0.0105), (1, 0.0075)], sides=8, tone=tone(0.04), steps=6)
    wood_ob = wood.build("Chair_Wood", M["wood"], parent=root)

    # --- seat cushion: tartan, quilted pad squashed where you sit
    V, F, U = pillow(0.44, 0.40, 0.058, n=20, pinch=0.05, p=3.2, a=0.32, wrinkle=0.08, seed=3)
    for v in V:
        if v.z > 0:
            v.z -= 0.012 * math.exp(-(v.x ** 2 / 0.02 + (v.y - 0.02) ** 2 / 0.02))
    U = [(u / 0.30, v / 0.30) for u, v in U]
    m = Matrix.Translation((0, -0.035, SEAT_Z + 0.020)) @ Matrix.Rotation(math.radians(-4.0), 4, 'X')
    cush = Builder().add_mesh(transform(V, m), F, U, tone=(0.92, 0.92, 0.92))
    cush.build("Chair_Cushion", M["tartan"], parent=root)

    # --- Nordic knit pillow leaning on the spindles
    V, F, U = pillow(0.36, 0.36, 0.13, n=20, pinch=0.10, p=2.0, a=0.62, wrinkle=0.10, seed=5, corner_ears=0.06)
    U = [(u / 0.24 + 0.5, v / 0.24 + 0.08) for u, v in U]
    m = (Matrix.Translation((0.035, 0.118, SEAT_Z + 0.215)) @ Matrix.Rotation(math.radians(9), 4, 'Z') @
         Matrix.Rotation(math.radians(70), 4, 'X') @ Matrix.Rotation(math.radians(-6), 4, 'Y'))
    knit = Builder().add_mesh(transform(V, m), F, U, tone=(0.95, 0.95, 0.95))
    pill_ob = knit.build("Chair_Pillow", M["knit"], parent=root)

    root["rockRadius"] = ROCK_R
    root["rockCentreHeight"] = ROCK_R
    root["rockMaxAngleDeg"] = 14.0
    root["rockAxis"] = "local X (glTF); front faces local +Z"
    root["rockFormula"] = "rotation.x = a; position = rest + (0, R*(1-cos a), R*(a - sin a))  [glTF local axes, a>0 tips forward]"
    return root, wood_ob, pill_ob


def eval_to_mesh(ob, name=None):
    """Bake modifiers/sim state of ob into a fresh mesh datablock."""
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
    if name:
        me.name = name
    return me


BLANKET_AT = tuple(json.loads(os.environ.get("BLANKET_AT", "[0.39, -0.03, 0.72]")))
BLANKET_ROT = tuple(json.loads(os.environ.get("BLANKET_ROT", "[0, 0, 90]")))
BLANKET_WD = tuple(json.loads(os.environ.get("BLANKET_WD", "[0.74, 0.95]")))


def drape_blanket(root, colliders):
    """Knit throw tossed over the crest rail: real cloth sim, baked to mesh."""
    log("blanket cloth sim")
    W, D = BLANKET_WD
    nx, ny = int(round(W / 0.025)), int(round(D / 0.025))
    V, F, U = [], [], []
    for j in range(ny + 1):
        for i in range(nx + 1):
            x, y = -W / 2 + W * i / nx, -D / 2 + D * j / ny
            V.append((x, y, 0.0))
            U.append((x / 0.24 + 0.5, y / 0.24 + 0.15))
    for j in range(ny):
        for i in range(nx):
            a = j * (nx + 1) + i
            F.append((a, a + 1, a + nx + 2, a + nx + 1))
    me = mesh("Blanket_sim", V, F, U, smooth=True, material=M["knit"])
    m = (Matrix.Translation(BLANKET_AT) @ Matrix.Rotation(math.radians(BLANKET_ROT[2]), 4, 'Z') @
         Matrix.Rotation(math.radians(BLANKET_ROT[1]), 4, 'Y') @ Matrix.Rotation(math.radians(BLANKET_ROT[0]), 4, 'X'))
    ob = add("Blanket_sim", me, m, parent=None)
    for c in colliders:
        cm = c.modifiers.new("Collision", 'COLLISION')
        c.collision.thickness_outer = 0.006
        c.collision.cloth_friction = 12
        c.collision.damping = 0.6
    cl = ob.modifiers.new("Cloth", 'CLOTH')
    s = cl.settings
    s.quality = 10
    s.mass = 0.35
    s.air_damping = 3.0
    s.tension_stiffness = 14
    s.compression_stiffness = 14
    s.shear_stiffness = 8
    s.bending_stiffness = 0.9
    s.tension_damping = 5
    s.bending_damping = 1.0
    cs = cl.collision_settings
    cs.collision_quality = 5
    cs.distance_min = 0.005
    cs.use_self_collision = True
    cs.self_distance_min = 0.005
    cs.self_friction = 8
    cl.point_cache.frame_start = 1
    cl.point_cache.frame_end = 90
    for f in range(1, 91):
        scene.frame_set(f)
    sol = ob.modifiers.new("Solidify", 'SOLIDIFY')
    sol.thickness = 0.009
    sol.offset = 0.0
    sol.use_rim = True
    sm = ob.modifiers.new("Smooth", 'CORRECTIVE_SMOOTH')
    sm.factor = 0.4
    sm.iterations = 2
    me2 = eval_to_mesh(ob, "Chair_Blanket")
    me2.transform(m)
    scene.frame_set(1)
    bpy.data.objects.remove(ob)
    for c in colliders:
        c.modifiers.remove(c.modifiers["Collision"])
    out = add("Chair_Blanket", me2, parent=root)
    me2.polygons.foreach_set("use_smooth", [True] * len(me2.polygons))
    ca = me2.color_attributes.get("Col")
    if ca is not None:
        a = np.full(len(ca.data) * 4, 0.95, np.float32)
        ca.data.foreach_set("color", a)
    return out


# --------------------------------------------------------------------------- vertex AO (multiplied into 'Col')
def hemi_dirs(n, seed):
    g = np.random.default_rng(seed)
    out = []
    for i in range(n):  # stratified cosine-weighted
        u1 = (i + g.random()) / n
        u2 = g.random()
        r, ph = math.sqrt(u1), 2 * math.pi * u2
        out.append((r * math.cos(ph), r * math.sin(ph), math.sqrt(max(0.0, 1 - u1))))
    return out


def bake_ao(objs, dist=0.12, rays=28, strength=0.85, floor=True, gamma=1.0):
    """Ambient occlusion per vertex against all objs (+ the floor plane z=0), multiplied into Col."""
    allv, allp = [], []
    for ob in objs:
        mw = ob.matrix_world
        o = len(allv)
        allv += [mw @ v.co for v in ob.data.vertices]
        allp += [[i + o for i in p.vertices] for p in ob.data.polygons]
    bvh = BVHTree.FromPolygons(allv, allp, epsilon=0.0)
    D = hemi_dirs(rays, 7)
    for ob in objs:
        me = ob.data
        mw = ob.matrix_world
        m3 = mw.to_3x3().inverted().transposed()
        ca = me.color_attributes["Col"]
        col = np.empty(len(ca.data) * 4, np.float32)
        ca.data.foreach_get("color", col)
        col = col.reshape(-1, 4)
        for vi, v in enumerate(me.vertices):
            p = mw @ v.co
            n = (m3 @ v.normal).normalized()
            t = n.orthogonal().normalized()
            b = n.cross(t)
            org = p + n * 0.0012
            occ = 0.0
            for dx, dy, dz in D:
                d = t * dx + b * dy + n * dz
                hit = bvh.ray_cast(org, d, dist)
                if hit[0] is not None:
                    occ += 1 - (hit[3] / dist) ** 0.5
                elif floor and d.z < -1e-4:
                    tt = -org.z / d.z
                    if 0 <= tt < dist:
                        occ += 1 - (tt / dist) ** 0.5
            ao = (1 - occ / rays) ** gamma
            col[vi, :3] *= 1 - strength * (1 - ao)
        ca.data.foreach_set("color", col.ravel())



# =========================================================================== SDF sculpting (numpy -> OpenVDB quads)
import openvdb as vdb


def smin(a, b, k):
    if k <= 0:
        return np.minimum(a, b)
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * k * 0.25


def smax(a, b, k):
    return -smin(-a, -b, k)


def rotz(deg):
    return np.array(Matrix.Rotation(math.radians(deg), 3, 'Z'))


class Ell:
    """Ellipsoid. rot: 3x3 (columns = local axes in world)."""

    def __init__(self, c, r, rot=None):
        self.c, self.r = np.array(c, np.float32), np.array(r, np.float32)
        self.rot = np.eye(3, dtype=np.float32) if rot is None else np.array(rot, np.float32)

    def bbox(self):
        m = float(self.r.max())
        return self.c - m, self.c + m

    def __call__(self, X, Y, Z):
        dx, dy, dz = X - self.c[0], Y - self.c[1], Z - self.c[2]
        q = [(dx * self.rot[0, i] + dy * self.rot[1, i] + dz * self.rot[2, i]) / self.r[i] for i in range(3)]
        k0 = np.sqrt(q[0] ** 2 + q[1] ** 2 + q[2] ** 2)
        k1 = np.sqrt((q[0] / self.r[0]) ** 2 + (q[1] / self.r[1]) ** 2 + (q[2] / self.r[2]) ** 2)
        return k0 * (k0 - 1.0) / np.maximum(k1, 1e-6)


class RBox:
    """Rounded box: half-size b, corner radius r. rot: 3x3 (columns = local axes in world)."""

    def __init__(self, c, b, r, rot=None):
        self.c, self.b, self.r = np.array(c, np.float32), np.array(b, np.float32), r
        self.rot = np.eye(3, dtype=np.float32) if rot is None else np.array(rot, np.float32)

    def bbox(self):
        m = float(np.linalg.norm(self.b)) + self.r
        return self.c - m, self.c + m

    def __call__(self, X, Y, Z):
        dx, dy, dz = X - self.c[0], Y - self.c[1], Z - self.c[2]
        q = [np.abs(dx * self.rot[0, i] + dy * self.rot[1, i] + dz * self.rot[2, i]) - self.b[i] for i in range(3)]
        out = np.sqrt(sum(np.maximum(x, 0) ** 2 for x in q))
        return out + np.minimum(np.maximum(q[0], np.maximum(q[1], q[2])), 0) - self.r


class Cone:
    """Round cone (capsule with radius ra at a, rb at b)."""

    def __init__(self, a, b, ra, rb=None):
        self.a, self.b = np.array(a, np.float32), np.array(b, np.float32)
        self.ra, self.rb = ra, (ra if rb is None else rb)

    def bbox(self):
        m = max(self.ra, self.rb)
        return np.minimum(self.a, self.b) - m, np.maximum(self.a, self.b) + m

    def __call__(self, X, Y, Z):
        ba = self.b - self.a
        L2 = float(ba @ ba)
        px, py, pz = X - self.a[0], Y - self.a[1], Z - self.a[2]
        t = np.clip((px * ba[0] + py * ba[1] + pz * ba[2]) / L2, 0, 1)
        r = self.ra + (self.rb - self.ra) * t
        return np.sqrt((px - t * ba[0]) ** 2 + (py - t * ba[1]) ** 2 + (pz - t * ba[2]) ** 2) - r


class Fn:
    def __init__(self, fn, lo, hi):
        self.fn, self.lo, self.hi = fn, np.array(lo, np.float32), np.array(hi, np.float32)

    def bbox(self):
        return self.lo, self.hi

    def __call__(self, X, Y, Z):
        return self.fn(X, Y, Z)


class Grid:
    def __init__(self, lo, hi, h):
        self.lo = np.array(lo, np.float32)
        self.h = h
        self.n = (np.ceil((np.array(hi, np.float32) - self.lo) / h).astype(int) + 1)
        self.ax = [self.lo[i] + h * np.arange(self.n[i], dtype=np.float32) for i in range(3)]
        self.d = np.full(tuple(self.n), 1.0, np.float32)

    def block(self, lo, hi):
        i0 = np.clip(np.floor((np.asarray(lo) - self.lo) / self.h).astype(int), 0, self.n - 1)
        i1 = np.clip(np.ceil((np.asarray(hi) - self.lo) / self.h).astype(int) + 1, 1, self.n)
        sl = tuple(slice(int(i0[k]), int(i1[k])) for k in range(3))
        X, Y, Z = np.meshgrid(self.ax[0][sl[0]], self.ax[1][sl[1]], self.ax[2][sl[2]], indexing='ij')
        return sl, X, Y, Z

    def apply(self, prims):
        """prims: list of (prim, k, mode) with mode in union|sub|inter|fn (fn: prim(grid) edits in place)."""
        for item in prims:
            prim, k, mode = item
            if mode == "fn":
                prim(self)
                continue
            lo, hi = prim.bbox()
            pad = k + 3 * self.h
            if mode == "inter":
                sl, X, Y, Z = self.block(self.lo, self.lo + self.h * (self.n - 1))
            else:
                sl, X, Y, Z = self.block(lo - pad, hi + pad)
            if X.size == 0:
                continue
            dp = prim(X, Y, Z)
            D = self.d[sl]
            if mode == "union":
                self.d[sl] = smin(D, dp, k)
            elif mode == "sub":
                self.d[sl] = smax(D, -dp, k)
            elif mode == "inter":
                self.d[sl] = smax(D, dp, k)
        return self

    def full(self):
        return self.block(self.lo, self.lo + self.h * (self.n - 1))


def sdf_mesh(G):
    """Iso-surface (d=0) of the grid as quads. Returns verts (world), faces."""
    g = vdb.FloatGrid(1.0)
    g.copyFromArray(np.ascontiguousarray(G.d, np.float32))
    pts, quads = g.convertToQuads(isovalue=0.0)
    V = G.lo[None, :] + pts.astype(np.float64) * G.h
    F = quads.astype(np.int64)
    # outward winding
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    vol = np.sum(np.einsum('ij,ij->i', a, np.cross(b, c)))
    if vol < 0:
        F = F[:, ::-1]
    return V, F


def taubin(V, F, iters=6, lam=0.5, mu=-0.53, weights=None):
    """Taubin smoothing on a quad mesh (no shrink). weights: per-vertex 0..1 (0 = pinned)."""
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 3]], F[:, [3, 0]]])
    E = np.concatenate([E, E[:, ::-1]])
    deg = np.bincount(E[:, 0], minlength=len(V)).astype(np.float64)
    deg[deg == 0] = 1
    w = np.ones(len(V)) if weights is None else weights
    for _ in range(iters):
        for f in (lam, mu):
            acc = np.zeros_like(V)
            np.add.at(acc, E[:, 0], V[E[:, 1]])
            V = V + (f * w)[:, None] * (acc / deg[:, None] - V)
    return V


def vnormals(V, F):
    n = np.zeros_like(V)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]) + np.cross(V[F[:, 2]] - V[F[:, 0]], V[F[:, 3]] - V[F[:, 0]])
    for i in range(4):
        np.add.at(n, F[:, i], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def decimate_ob(ob, target_tris):
    tris = sum(len(p.vertices) - 2 for p in ob.data.polygons)
    if tris <= target_tris:
        return ob
    dm = ob.modifiers.new("Dec", 'DECIMATE')
    dm.ratio = target_tris / tris
    dm.use_collapse_triangulate = True
    me = eval_to_mesh(ob)
    ob.modifiers.remove(dm)
    old = ob.data
    ob.data = me
    bpy.data.meshes.remove(old)
    return ob


def raw_object(name, V, F, material=None, parent=None, matrix=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in V], [], [tuple(int(i) for i in f) for f in F])
    me.validate()
    me.update()
    if material:
        me.materials.append(material)
    ob = add(name, me, matrix, parent)
    return ob



# =========================================================================== DOG + BED
# Golden retriever pup, ~7 months, asleep in a round tartan bed: chest down, chin resting on the front
# bolster, left fore-paw over the rim, hindquarters curled round to its left, plumed tail wrapped to the nose.
# A red knit scarf hides the head/body seam; a slouchy knit Santa hat flops over its left ear.
BED_R0, BED_TUBE_W, BED_TUBE_H = 0.31, 0.088, 0.100   # bolster ring radius, tube half-width, half-height
BED_FLOOR = 0.072                                     # cushion top (centre)


def vnoise(P, seed=0):
    """Vectorised 3D value noise in [-1, 1]. P: (n, 3)."""
    i = np.floor(P).astype(np.int64)
    f = P - i
    u = f * f * (3 - 2 * f)

    def h(ix, iy, iz):
        n = (ix * 73856093) ^ (iy * 19349663) ^ (iz * 83492791) ^ (seed * 2654435761)
        n = (n * 1103515245 + 12345) & 0x7fffffff
        n = (n ^ (n >> 13)) * 1274126177 & 0x7fffffff
        return (n & 0xffff) / 32767.5 - 1.0
    out = 0
    for dx in (0, 1):
        wx = u[:, 0] if dx else 1 - u[:, 0]
        for dy in (0, 1):
            wy = u[:, 1] if dy else 1 - u[:, 1]
            for dz in (0, 1):
                wz = u[:, 2] if dz else 1 - u[:, 2]
                out = out + wx * wy * wz * h(i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz)
    return out


def fbm(P, oct=3, seed=0):
    a, s, tot = 1.0, 1.0, 0.0
    out = 0
    for o in range(oct):
        out = out + a * vnoise(P * s, seed + o)
        tot += a
        a *= 0.5
        s *= 2.03
    return out / tot


# ---- head frame: origin at the skull centre; local axes F (forward), R (dog's right), U (up)
HEAD_C = np.array([-0.035, -0.222, 0.296])
_Rw = np.array(Matrix.Rotation(math.radians(12), 3, 'Z') @ Matrix.Rotation(math.radians(10), 3, 'Y') @
               Matrix.Rotation(math.radians(9), 3, 'X'))
HM = _Rw @ np.array([[0, -1, 0], [-1, 0, 0], [0, 0, 1]], np.float64).T  # columns F, R, U in world


def H(q):
    return HEAD_C + HM @ np.asarray(q, np.float64)


def hell(c, r, rot=None):
    return Ell(H(c), r, HM if rot is None else HM @ np.asarray(rot))


def hcone(a, b, ra, rb=None):
    return Cone(H(a), H(b), ra, rb)


def hbox(c, b, r):
    return RBox(H(c), b, r, HM)


def field_at(prims, P):
    """Evaluate the union part of a prim list at points P (n, 3)."""
    X, Y, Z = (np.asarray(P[:, i], np.float32) for i in range(3))
    D = np.full(len(P), 1.0, np.float32)
    for prim, k, mode in prims:
        if mode == "union":
            D = smin(D, prim(X, Y, Z), k)
        elif mode == "sub":
            D = smax(D, -prim(X, Y, Z), k)
    return D


def project(prims, P, iters=8):
    """Pull points onto the zero level set along the field gradient."""
    P = np.array(P, np.float64)
    e = 1e-4
    for _ in range(iters):
        d = field_at(prims, P)
        g = np.stack([(field_at(prims, P + np.eye(3)[i] * e) - d) / e for i in range(3)], 1)
        P = P - (d / np.maximum((g * g).sum(1), 1e-9))[:, None] * g
    return P


def to_head(P):
    return (np.asarray(P) - HEAD_C) @ HM


# ---- body skeleton (world, bed space). The spine curls counter-clockwise (seen from above) from the chest at
# the front-left, round the back of the bed, to the hips at the back-right; tail returns down the right side.
SPINE = [((-0.052, -0.140, 0.228), 0.060), ((-0.088, -0.048, 0.182), 0.092), ((-0.100, 0.072, 0.170), 0.090),
         ((-0.045, 0.170, 0.160), 0.080), ((0.062, 0.196, 0.155), 0.086), ((0.150, 0.150, 0.146), 0.066)]
TAIL = [((0.150, 0.150, 0.148), 0.032), ((0.222, 0.060, 0.124), 0.027), ((0.226, -0.062, 0.112), 0.023),
        ((0.165, -0.160, 0.110), 0.018), ((0.075, -0.208, 0.114), 0.012)]
LEG_FR = [((-0.135, -0.060, 0.172), 0.045), ((-0.142, -0.092, 0.110), 0.032), ((-0.128, -0.228, 0.095), 0.023)]
LEG_FL = [((-0.040, -0.072, 0.172), 0.045), ((-0.012, -0.110, 0.114), 0.032), ((0.022, -0.262, 0.160), 0.023)]
PAW_FR = ((-0.124, -0.264, 0.090), 0.0)    # (centre, pitch)
PAW_FL = ((0.028, -0.306, 0.205), -0.35)
HIND = [((0.075, 0.150, 0.168), 0.055), ((0.012, 0.040, 0.172), 0.034), ((0.110, -0.002, 0.120), 0.023)]
PAW_HL = ((0.060, -0.090, 0.098), 0.0)
BODY_ORIGIN = Vector((-0.02, 0.06, BED_FLOOR))
NECK_PIVOT = Vector((-0.045, -0.170, 0.255))


def paw(c, fwd, pitch=0.0, size=1.0):
    """Paw: pad mass + four toe knuckles on the front edge. fwd: horizontal direction the toes point."""
    f = np.array(fwd, np.float64)
    f /= np.linalg.norm(f)
    side = np.cross(f, [0, 0, 1])
    side /= np.linalg.norm(side)
    up = np.cross(side, f)
    rm = np.array(Matrix.Rotation(pitch, 3, Vector(side)))
    f, up = rm @ f, rm @ up
    c = np.asarray(c, np.float64)
    rot = np.stack([side, f, up], 1)
    out = [(Ell(c, (0.028 * size, 0.036 * size, 0.019 * size), rot), 0.012, "union")]
    for k, (sx, fx) in enumerate(((-0.017, 0.022), (-0.006, 0.030), (0.006, 0.030), (0.017, 0.022))):
        tc = c + side * sx * size + f * fx * size - up * 0.003
        out.append((Ell(tc, (0.0095 * size, 0.012 * size, 0.012 * size), rot), 0.006, "union"))
    for sx in (-0.0115, 0.0, 0.0115):  # creases between toes
        a = c + side * sx * size + f * 0.018 * size + up * 0.014 * size
        b = c + side * sx * size + f * 0.046 * size + up * 0.002 * size
        out.append((Cone(a, b, 0.0030 * size), 0.004, "sub"))
    return out


def chain(pts, k=0.02):
    return [(Cone(pts[i][0], pts[i + 1][0], pts[i][1], pts[i + 1][1]), k, "union") for i in range(len(pts) - 1)]


def body_prims():
    P = []
    P += chain(SPINE, 0.045)
    P.append((Ell((-0.090, -0.062, 0.152), (0.088, 0.104, 0.076), rotz(-6)), 0.035, "union"))     # deep chest
    P.append((Ell((-0.060, -0.134, 0.172), (0.060, 0.050, 0.062), rotz(10)), 0.03, "union"))       # bib / ruff
    P.append((Ell((0.070, 0.120, 0.188), (0.064, 0.095, 0.054), rotz(35)), 0.045, "union"))        # left thigh
    P.append((Ell((0.090, 0.215, 0.120), (0.075, 0.060, 0.050), rotz(-20)), 0.045, "union"))       # right hip down
    P.append((Ell((-0.075, 0.110, 0.128), (0.090, 0.110, 0.060), rotz(25)), 0.05, "union"))        # belly on the bed
    P += chain(HIND, 0.025)
    P.append((Cone(HIND[-1][0], PAW_HL[0], 0.021, 0.019), 0.02, "union"))
    P += paw(PAW_HL[0], (-0.45, -1, 0), 0.0, 0.92)
    for leg, pw, fwd in ((LEG_FR, PAW_FR, (0.05, -1, 0)), (LEG_FL, PAW_FL, (0.18, -1, 0))):
        P += chain(leg, 0.022)
        P.append((Cone(leg[-1][0], pw[0], leg[-1][1], 0.021), 0.015, "union"))
        P += paw(pw[0], fwd, pw[1])
    # neck into the head (overlaps the head mesh; hidden by the scarf)
    P.append((Cone(SPINE[0][0], H((-0.045, 0.0, -0.035)), 0.058, 0.048), 0.03, "union"))
    return P


def tail_prims():
    P = chain(TAIL, 0.02)
    # plume: feathering hangs outward / down from the tail
    for i in range(len(TAIL) - 1):
        a, b = np.array(TAIL[i][0]), np.array(TAIL[i + 1][0])
        m = (a + b) / 2
        out = np.array([m[0], m[1], 0.0])
        out /= np.linalg.norm(out) + 1e-9
        t = (b - a) / np.linalg.norm(b - a)
        side = np.cross(t, [0, 0, 1])
        side /= np.linalg.norm(side)
        rot = np.stack([t, side, np.cross(t, side)], 1)
        w = 0.050 - 0.006 * i
        P.append((Ell(m + out * 0.020 - np.array([0, 0, 0.006]), (np.linalg.norm(b - a) * 0.70, w, 0.024), rot),
                  0.02, "union"))
    return P


# closed eye: lash line from the inner corner (near the stop) to the outer corner, sagging into a soft arc
CREASE = [(0.070, 0.016, 0.010), (0.065, 0.026, 0.0035), (0.057, 0.036, 0.0020), (0.048, 0.044, 0.0055),
          (0.043, 0.048, 0.011)]


def head_base_prims():
    return [
        (hell((-0.012, 0.0, 0.006), (0.068, 0.057, 0.043)), 0.0, "union"),          # cranium (broad, flat-ish)
        (hell((-0.050, 0.0, 0.018), (0.026, 0.030, 0.024)), 0.02, "union"),          # occiput
        (hell((0.012, 0.036, -0.018), (0.038, 0.026, 0.031)), 0.028, "union"),       # cheeks
        (hell((0.012, -0.036, -0.018), (0.038, 0.026, 0.031)), 0.028, "union"),
        (hell((0.046, 0.023, 0.020), (0.022, 0.020, 0.015)), 0.016, "union"),        # brows -> the stop
        (hell((0.046, -0.023, 0.020), (0.022, 0.020, 0.015)), 0.016, "union"),
        (hbox((0.083, 0.0, -0.018), (0.031, 0.017, 0.012), 0.016), 0.026, "union"),  # muzzle: straight top, blunt front
        (hell((0.090, 0.019, -0.036), (0.030, 0.015, 0.015)), 0.010, "union"),       # flews
        (hell((0.090, -0.019, -0.036), (0.030, 0.015, 0.015)), 0.010, "union"),
        (hell((0.054, 0.0, -0.046), (0.046, 0.022, 0.013)), 0.022, "union"),         # lower jaw
        (hcone((-0.03, 0.0, -0.02), (-0.075, 0.0, -0.05), 0.046, 0.05), 0.03, "union"),  # neck stub
        (hell((0.126, 0.0, -0.006), (0.010, 0.015, 0.011)), 0.010, "union"),         # nose base
    ] + [(hell((0.054, 0.030 * sd, 0.009), (0.014, 0.018, 0.011)), 0.008, "union") for sd in (1, -1)]  # lids


_HB = None


def eye_lines():
    """Lash lines, projected onto the actual head surface (world)."""
    global _HB
    _HB = _HB or head_base_prims()
    out = {}
    for sd in (1, -1):
        pts = np.array([H((f, r * sd, u)) for f, r, u in CREASE])
        out[sd] = project(_HB, pts)
    return out


def head_prims():
    P = head_base_prims() + [
        (hcone((0.098, 0.0, -0.034), (0.127, 0.0, -0.020), 0.0016), 0.003, "sub"),   # philtrum / lip line
        (hcone((0.058, 0.030, -0.042), (0.110, 0.0110, -0.036), 0.0018), 0.004, "sub"),  # mouth corners
        (hcone((0.058, -0.030, -0.042), (0.110, -0.0110, -0.036), 0.0018), 0.004, "sub"),
    ]
    for sd, pts in eye_lines().items():  # carve the lash crease into the closed lids
        for i in range(len(pts) - 1):
            P.append((Cone(pts[i], pts[i + 1], 0.0017), 0.0025, "sub"))
    return P


def nose_prims():
    P = [(hell((0.131, 0.0, -0.004), (0.0105, 0.0140, 0.0098)), 0.0, "union"),
         (hell((0.125, 0.0, 0.002), (0.011, 0.0132, 0.0068)), 0.006, "union")]
    for sd in (1, -1):
        P.append((hell((0.1400, 0.0072 * sd, -0.005), (0.0048, 0.0036, 0.0025),
                       np.array(Matrix.Rotation(math.radians(-25 * sd), 3, 'Z'))), 0.002, "sub"))
    P.append((hcone((0.142, 0.0, -0.003), (0.139, 0.0, -0.015), 0.0010), 0.002, "sub"))
    return P


def ear_prims(sd):
    """Ear flap = a band hugging the head surface, cut by a 2D outline in the head's side plane."""
    head = head_base_prims()

    def fn(X, Y, Z):
        sh = X.shape
        D = np.full(sh, 1.0, np.float32)
        for prim, k, mode in head:
            if mode == "union":
                D = smin(D, prim(X, Y, Z), k)
        Q = np.stack([X, Y, Z], -1).reshape(-1, 3)
        q = to_head(Q).reshape(sh + (3,))
        qf, qr, qu = q[..., 0], q[..., 1] * sd, q[..., 2]
        # outline: round cone in (f, u) from base (-0.006, 0.030) r .036 to tip (0.024, -0.062) r .022
        a, b = np.array([-0.012, 0.010]), np.array([0.014, -0.058])
        ra, rb = 0.028, 0.021
        ba = b - a
        t = np.clip(((qf - a[0]) * ba[0] + (qu - a[1]) * ba[1]) / (ba @ ba), 0, 1)
        r = ra + (rb - ra) * t
        o2 = np.sqrt((qf - a[0] - t * ba[0]) ** 2 + (qu - a[1] - t * ba[1]) ** 2) - r
        band = np.abs(D - 0.0068) - 0.0062
        side = 0.012 - qr
        return smax(smax(band, o2, 0.009), side, 0.004)
    c = H((0.008, 0.06 * sd, -0.015))
    return [(Fn(fn, c - 0.11, c + 0.11), 0.0, "union")]


def bed_prims(dog_prims):
    def bolster(X, Y, Z):
        r = np.sqrt(X * X + Y * Y)
        ang = np.arctan2(Y, X)
        # elliptical tube, gently stuffed lobes between 12 stitched seams, flat on the floor, thin base inside
        lobes = 0.0028 * (np.abs(np.cos(ang * 6)) ** 12)
        dr, dz = (r - BED_R0) / BED_TUBE_W, (Z - BED_TUBE_H) / BED_TUBE_H
        k0 = np.sqrt(dr * dr + dz * dz)
        d = (k0 - 1) * min(BED_TUBE_W, BED_TUBE_H) + lobes
        base = np.maximum(r - BED_R0, Z - 0.016)
        d = smin(d, base, 0.03)
        return smax(d, -Z, 0.006)
    P = [(Fn(bolster, (-0.42, -0.42, -0.01), (0.42, 0.42, 0.23)), 0.0, "union")]
    for prim, k, mode in dog_prims:  # where the pup lies, the bed gives
        if mode == "union":
            P.append((prim, max(k, 0.012) + 0.012, "sub"))
    return P


def cushion_prims(dog_prims):
    def pad(X, Y, Z):
        r = np.sqrt(X * X + Y * Y)
        top = BED_FLOOR - 0.010 * (r / 0.25) ** 2
        # rounded-edge disc tucked under the bolster
        e = np.maximum(r - 0.245, 0)
        d = np.sqrt(e * e + np.maximum(Z - (top - 0.022), 0) ** 2) - 0.022
        return smax(d, -(Z - 0.012), 0.01)
    P = [(Fn(pad, (-0.30, -0.30, 0.0), (0.30, 0.30, 0.11)), 0.0, "union")]
    for prim, k, mode in dog_prims:
        if mode == "union":
            P.append((prim, max(k, 0.012) + 0.012, "sub"))
    return P


# ---------------------------------------------------------------- fur UV / colour
class Bones:
    def __init__(self):
        self.a, self.b, self.r, self.up, self.off, self.reg = [], [], [], [], [], []

    def chain(self, pts, region, up=(0, 0, 1), flip=False):
        pts = pts[::-1] if flip else pts
        off = 0.0
        for i in range(len(pts) - 1):
            a, b = np.array(pts[i][0], np.float64), np.array(pts[i + 1][0], np.float64)
            self.a.append(a); self.b.append(b)
            self.r.append(0.5 * (pts[i][1] + pts[i + 1][1]))
            self.up.append(np.array(up, np.float64)); self.off.append(off); self.reg.append(region)
            off += np.linalg.norm(b - a)
        return self

    def arrays(self):
        return [np.array(x) for x in (self.a, self.b, self.r, self.up, self.off)]

    def owner(self, P):
        A, B, R, _, _ = self.arrays()
        best, bi = np.full(len(P), 1e9), np.zeros(len(P), int)
        for i in range(len(A)):
            ba = B[i] - A[i]
            t = np.clip(((P - A[i]) @ ba) / (ba @ ba), 0, 1)
            d = np.linalg.norm(P - (A[i] + t[:, None] * ba), axis=1) - R[i]
            m = d < best
            best[m], bi[m] = d[m], i
        return bi

    def flow(self, P, bi):
        A, B, _, _, _ = self.arrays()
        d = B[bi] - A[bi]
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def uv(self, P, bi, tile):
        A, B, R, UP, OFF = self.arrays()
        a, b, r, up, off = A[bi], B[bi], R[bi], UP[bi], OFF[bi]
        ba = b - a
        L = np.linalg.norm(ba, axis=1)
        t = np.clip(np.einsum('ij,ij->i', P - a, ba) / L ** 2, -0.3, 1.3)
        T = ba / L[:, None]
        N = up - T * np.einsum('ij,ij->i', up, T)[:, None]
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
        Bn = np.cross(T, N)
        q = P - (a + t[:, None] * ba)
        ang = np.arctan2(np.einsum('ij,ij->i', q, Bn), np.einsum('ij,ij->i', q, N))  # 0 = up, seam underneath
        return ang * np.maximum(r, 0.012) / tile, (off + t * L) / tile, 2 * math.pi * np.maximum(r, 0.012) / tile


def fur_uvs(ob, bones, tile=0.09, seed=0):
    """Per-loop cylindrical UVs around each face's owning bone (fur grain along +v = root->tip)."""
    me = ob.data
    nV = len(me.vertices)
    co = np.empty(nV * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    mw = np.array(ob.matrix_world)
    W = co @ mw[:3, :3].T + mw[:3, 3]
    lv = np.empty(len(me.loops), np.int64); me.loops.foreach_get("vertex_index", lv)
    ls = np.empty(len(me.polygons), np.int64); me.polygons.foreach_get("loop_start", ls)
    lt = np.empty(len(me.polygons), np.int64); me.polygons.foreach_get("loop_total", lt)
    poly_of_loop = np.repeat(np.arange(len(me.polygons)), lt)
    cen = np.zeros((len(me.polygons), 3))
    np.add.at(cen, poly_of_loop, W[lv])
    cen /= lt[:, None]
    fo = bones.owner(cen)
    bi = fo[poly_of_loop]
    u, v, per = bones.uv(W[lv], bi, tile)
    # wrap fix: inside a face keep u continuous
    for _ in range(2):
        um = np.zeros(len(me.polygons)); np.add.at(um, poly_of_loop, u); um /= lt
        d = u - um[poly_of_loop]
        u = np.where(d > per / 2, u - per, np.where(d < -per / 2, u + per, u))
    rr = np.random.default_rng(seed)
    jit = rr.random((len(bones.a), 2))
    u = u + jit[bi, 0]
    v = v + jit[bi, 1]
    uvl = me.uv_layers.new(name="UVMap")
    uvl.data.foreach_set("uv", np.stack([u, v], 1).astype(np.float32).ravel())
    return W


def set_cols(ob, cols):
    me = ob.data
    ca = me.color_attributes.get("Col") or me.color_attributes.new("Col", 'FLOAT_COLOR', 'POINT')
    a = np.ones((len(me.vertices), 4), np.float32)
    a[:, :3] = cols
    ca.data.foreach_set("color", a.ravel())
    me.color_attributes.active_color = ca


def world_verts(ob):
    co = np.empty(len(ob.data.vertices) * 3)
    ob.data.vertices.foreach_get("co", co)
    mw = np.array(ob.matrix_world)
    return co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]


def world_normals(ob):
    n = np.empty(len(ob.data.vertices) * 3)
    ob.data.vertices.foreach_get("normal", n)
    mw = np.array(ob.matrix_world)
    n = n.reshape(-1, 3) @ np.linalg.inv(mw[:3, :3])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)


GOLD = np.array([0.74, 0.60, 0.44])        # multiplier on the fur albedo for the main coat
CREAM = np.array([1.00, 0.95, 0.86])       # feathering / belly / chest
RED = np.array([0.52, 0.36, 0.25])         # ears, saddle
MUZ = np.array([0.86, 0.76, 0.64])


def sculpt(name, prims, lo, hi, h, smooth=4, fur=None, target=None):
    """SDF -> smoothed quads -> optional fur displacement. Returns (V, F) numpy (world)."""
    t0 = time.time()
    G = Grid(lo, hi, h).apply(prims)
    V, F = sdf_mesh(G)
    V = taubin(V, F, smooth)
    if fur is not None:
        bones, amp_fn, seed = fur
        bi = bones.owner(V)
        fl = bones.flow(V, bi)
        Nn = vnormals(V, F)
        # clumps: high frequency across the flow, stretched along it
        Q = V * 70.0
        Q = Q - fl * np.einsum('ij,ij->i', Q, fl)[:, None] * 0.72
        n1 = fbm(Q, 3, seed)
        n2 = fbm(V * 22.0, 2, seed + 7)
        amp = amp_fn(V, Nn, bi)
        V = V + Nn * (amp * (0.65 * n1 + 0.35 * n2))[:, None]
        V = taubin(V, F, 1, 0.3, -0.31)
    log(f"  sculpt {name}: {len(F)} quads in {time.time() - t0:.1f}s")
    return V, F


def fur_cards(ob, bones, n, len_fn, seed, lift=(0.18, 0.5), wk=0.62, droop=0.35, roll=40, base=None):
    """Alpha-tested hair-clump cards rooted on ob's surface, combed along the bones (+ a little gravity).
    Returns local-space (V, F, UV, C, N) to merge into ob."""
    me = ob.data
    me.calc_loop_triangles()
    tri = np.empty(len(me.loop_triangles) * 3, np.int64)
    me.loop_triangles.foreach_get("vertices", tri)
    tri = tri.reshape(-1, 3)
    tmi = np.empty(len(me.loop_triangles), np.int64)
    me.loop_triangles.foreach_get("material_index", tmi)
    tri = tri[tmi == me.materials.find((base or M["fur"]).name)]
    W, Nv = world_verts(ob), world_normals(ob)
    ca = me.color_attributes["Col"]
    col = np.empty(len(ca.data) * 4, np.float32)
    ca.data.foreach_get("color", col)
    col = col.reshape(-1, 4)[:, :3]
    if "Base" in me.attributes:  # soften baked AO on the hair: cards catch light above the crevices
        bs = np.empty(len(ca.data) * 4, np.float32)
        me.attributes["Base"].data.foreach_get("color", bs)
        bs = bs.reshape(-1, 4)[:, :3]
        col = bs * (0.55 + 0.45 * np.clip(col / np.maximum(bs, 1e-4), 0, 1))
    a, b, c = W[tri[:, 0]], W[tri[:, 1]], W[tri[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    g = np.random.default_rng(seed)
    pick = g.choice(len(tri), n, p=area / area.sum())
    r1, r2 = g.random(n), g.random(n)
    su = np.sqrt(r1)
    bw = np.stack([1 - su, su * (1 - r2), su * r2], 1)
    T = tri[pick]
    P = np.einsum('ij,ijk->ik', bw, W[T])
    Nn = np.einsum('ij,ijk->ik', bw, Nv[T])
    Nn /= np.linalg.norm(Nn, axis=1, keepdims=True)
    C = np.einsum('ij,ijk->ik', bw, col[T])
    bi = bones.owner(P)
    reg = np.array(bones.reg)[bi]
    L = len_fn(P, Nn, reg) * (0.75 + 0.5 * g.random(n))
    keep = L > 0.003
    P, Nn, C, L, bi = P[keep], Nn[keep], C[keep], L[keep], bi[keep]
    m = len(P)
    fl = bones.flow(P, bi)
    d = fl + droop * np.array([0, 0, -1.0])
    d -= Nn * np.einsum('ij,ij->i', d, Nn)[:, None]
    bad = np.linalg.norm(d, axis=1) < 1e-4
    d[bad] = np.cross(Nn[bad], [0.3, 0.2, 0.9])
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    la = g.uniform(*lift, m)
    dv = d * np.cos(la)[:, None] + Nn * np.sin(la)[:, None]
    sd = np.cross(dv, Nn)
    sd /= np.linalg.norm(sd, axis=1, keepdims=True)
    ro = np.radians(g.uniform(-roll, roll, m))
    sd = sd * np.cos(ro)[:, None] + np.cross(dv, sd) * np.sin(ro)[:, None]
    flipw = np.einsum('ij,ij->i', np.cross(sd, dv), Nn) < 0   # front face (custom normal side) faces out
    sd[flipw] *= -1
    w = (L * wk * g.uniform(0.75, 1.2, m))[:, None]
    root = P - Nn * 0.0015
    tip = root + dv * L[:, None]
    V = np.stack([root - sd * w / 2, root + sd * w / 2, tip + sd * w * 0.45, tip - sd * w * 0.45], 1).reshape(-1, 3)
    k = g.integers(0, 4, m)
    u0, u1 = k / 4 + 0.004, (k + 1) / 4 - 0.004
    UV = np.stack([np.stack([u0, np.zeros(m)], 1), np.stack([u1, np.zeros(m)], 1),
                   np.stack([u1, np.ones(m)], 1), np.stack([u0, np.ones(m)], 1)], 1).reshape(-1, 2)
    Cr = np.clip(C * 0.85, 0, 1)
    Ct = np.clip(C * 1.0, 0, 1)
    Cc = np.stack([Cr, Cr, Ct, Ct], 1).reshape(-1, 3)
    nt = Nn + 0.35 * dv
    nt /= np.linalg.norm(nt, axis=1, keepdims=True)
    NN = np.stack([Nn, Nn, nt, nt], 1).reshape(-1, 3)
    F = (np.arange(m)[:, None] * 4 + np.array([0, 1, 2, 3])[None, :])
    inv = np.linalg.inv(np.array(ob.matrix_world))
    V = V @ inv[:3, :3].T + inv[:3, 3]
    NN = NN @ np.array(ob.matrix_world)[:3, :3]
    NN /= np.linalg.norm(NN, axis=1, keepdims=True)
    return V, F, UV, Cc, NN


def merge_geo(ob, V, F, UV, C, N, material):
    """Append quads (with per-vertex uv/colour/normal) to ob's mesh under `material`; keep smooth normals."""
    me = ob.data
    n0 = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("normal", n0)
    if me.materials.find(material.name) < 0:
        me.materials.append(material)
    mi = me.materials.find(material.name)
    bm = bmesh.new()
    bm.from_mesh(me)
    uvl = bm.loops.layers.uv.active or bm.loops.layers.uv.new("UVMap")
    cl = bm.verts.layers.float_color.get("Col")
    bv = []
    for i, v in enumerate(V):
        x = bm.verts.new(tuple(v))
        x[cl] = (*C[i], 1.0)
        bv.append(x)
    for f in F:
        fc = bm.faces.new([bv[i] for i in f])
        fc.material_index = mi
        fc.smooth = True
        for lp, vi in zip(fc.loops, f):
            lp[uvl].uv = tuple(UV[vi])
    bm.to_mesh(me)
    bm.free()
    nrm = np.concatenate([n0.reshape(-1, 3), np.asarray(N)])
    me.normals_split_custom_set_from_vertices([tuple(x) for x in nrm])


def join_into(target, others):
    objs = [target] + list(others)
    with bpy.context.temp_override(active_object=target, object=target, selected_objects=objs,
                                   selected_editable_objects=objs):
        bpy.ops.object.join()
    return target


def push_out(prims, P, off, iters=12, deep=-0.035):
    """Move points out of the prims' union until they sit `off` above its surface (deeply buried points stay)."""
    P = np.array(P, np.float64)
    e = 1e-4
    d0 = field_at(prims, P)
    live = d0 > deep
    for _ in range(iters):
        d = field_at(prims, P)
        g = np.stack([(field_at(prims, P + np.eye(3)[i] * e) - d) / e for i in range(3)], 1)
        g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
        step = np.clip(off - d, 0, None) * live
        P = P + g * step[:, None]
    return P


def smooth_path(P, it=3):
    P = np.array(P, np.float64)
    for _ in range(it):
        P[1:-1] = 0.25 * P[:-2] + 0.5 * P[1:-1] + 0.25 * P[2:]
    return P


KNIT_RED_V = (-0.085, 0.120)   # v-range of the plain red rows of the knit chart (wraps through 0)


def build_scarf(BP, HP):
    """Red knit scarf: a band round the neck, a knot on the left side, two tails draping onto the cushion."""
    a = np.array(SPINE[0][0])
    b = H((-0.045, 0.0, -0.035))
    ax = (b - a) / np.linalg.norm(b - a)
    c = a + (b - a) * 0.30
    e1 = np.cross(ax, [0, 0, 1.0]); e1 /= np.linalg.norm(e1)
    e2 = np.cross(ax, e1)
    n = 56
    ang = np.linspace(0, 2 * math.pi, n + 1)
    ring = np.array([c + (e1 * math.cos(t) + e2 * math.sin(t)) * 0.05 for t in ang])
    body_head = [x for x in BP + HP if x[2] == "union"]
    ring = push_out(body_head, ring, 0.004)
    # where an ear hangs over the neck, tuck the scarf under it
    ears_p = ear_prims(1) + ear_prims(-1)
    dE = field_at(ears_p, ring)
    rad = ring - c
    rad -= np.outer(rad @ ax, ax)
    rad /= np.maximum(np.linalg.norm(rad, axis=1, keepdims=True), 1e-9)
    ring = ring - rad * (np.clip((0.022 - dE) / 0.022, 0, 1) * 0.028)[:, None]
    ring = smooth_path(ring, 3)
    ring[-1] = ring[0]
    sc = Builder()
    vr = KNIT_RED_V
    uvf = lambda L, an: (L / 0.24, vr[0] + (vr[1] - vr[0]) * (0.5 + 0.5 * math.cos(an)))
    sc.sweep([Vector(p) for p in ring], lambda s: (0.026 * (1 + 0.18 * math.sin(s * 2 * math.pi * 5)), 0.0055), sides=12,
             e=0.55, ref=tuple(ax), caps=False, uvf=uvf, twist=0.0)
    # knot on the dog's left, facing the camera
    k = int(np.argmax((ring - c) @ np.array([0.75, -0.45, 0.35])))
    kp = ring[k] + (ring[k] - c) / np.linalg.norm(ring[k] - c) * 0.008
    V, F, U = superellipsoid((0, 0, 0), (0.046, 0.040, 0.034), e1=0.8, e2=0.8, nu=14, nv=8,
                             deform=lambda p, uv: p * (1 + 0.08 * noise.noise(p * 60)),
                             uvfn=lambda p: (p.x / 0.24, vr[0] + (vr[1] - vr[0]) * (0.5 + p.z / 0.04)))
    sc.add_mesh([Vector(kp) + v for v in V], F, U)
    # tails: over the left forearm, down onto the cushion
    bed_floor = [(Fn(lambda X, Y, Z: Z - (BED_FLOOR + 0.004), (-0.4, -0.4, -0.1), (0.4, 0.4, 0.3)), 0.0, "union")]
    for j, end in enumerate(((0.105, -0.150, 0.080), (0.125, -0.095, 0.080))):
        ctrl = [kp, kp + np.array([0.035, 0.005 + 0.02 * j, -0.035]), np.array([0.075 + 0.01 * j, -0.12 + 0.02 * j, 0.12]),
                np.array(end)]
        pts = np.array([tuple(v) for v in bezier([tuple(x) for x in ctrl], 15)])
        pts = pts + np.array([[0.006 * math.sin(i * 0.9 + j), 0.006 * math.cos(i * 0.7), 0] for i in range(16)])
        pts = push_out(body_head, pts, 0.010, deep=-0.08)
        pts = push_out(bed_floor, pts, 0.004, deep=-1)
        pts = smooth_path(pts, 3)
        sc.sweep([Vector(p) for p in pts], lambda s: (0.025 * (1 - 0.1 * s), 0.0065), sides=10, e=0.7,
                 ref=(0, 0, 1), caps=True, uvf=uvf)
    me = mesh("Scarf", sc.v, sc.f, sc.uv, [(0.95, 0.95, 0.95)] * len(sc.v), True, M["knit"])
    return add("Scarf", me), ring


def build_hat():
    """Slouchy velvet Santa hat perched on the crown, flopping over the left ear; sherpa brim + pompom."""
    loc = [(-0.016, 0.0, 0.024), (-0.020, 0.0, 0.070), (-0.026, -0.030, 0.100), (-0.030, -0.080, 0.088),
           (-0.022, -0.100, 0.040), (-0.012, -0.096, 0.004)]
    path = bezier([tuple(H(q)) for q in loc], 22)
    P = np.array([tuple(v) for v in path])
    R0 = 0.047
    rs = np.array([R0 * (1 - i / 22) ** 0.85 + 0.0065 for i in range(23)])
    hp = head_base_prims()
    for _ in range(4):  # the floppy end rests on the head instead of passing through it
        P[6:] = push_out(hp, P[6:], 0.0, iters=1)
    e = 1e-4
    d = field_at(hp, P)
    g = np.stack([(field_at(hp, P + np.eye(3)[i] * e) - d) / e for i in range(3)], 1)
    g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
    lift = np.clip(rs + 0.004 - d, 0, None)
    lift[:6] = 0
    P = smooth_path(P + g * lift[:, None], 2)
    path = [Vector(p) for p in P]
    hb = Builder()
    prof = lambda s: (R0 * (1 - s) ** 0.85 + 0.0065, R0 * (1 - s) ** 0.85 + 0.0065)
    hb.sweep(path, prof, sides=18, e=1.0, ref=tuple(HM[:, 0]), caps=True,
             uvf=lambda L, an: (an * 0.05 / 0.10, L / 0.10))
    hat = mesh("Hat", hb.v, hb.f, hb.uv, [(0.95, 0.95, 0.95)] * len(hb.v), True, M["velvet"])
    # brim
    T0 = (path[1] - path[0]).normalized()
    ref = Vector(HM[:, 0])
    e1 = (ref - T0 * ref.dot(T0)).normalized()
    e2 = T0.cross(e1)
    ring = [path[0] + T0 * 0.002 + (e1 * math.cos(t) + e2 * math.sin(t)) * (R0 + 0.004)
            for t in np.linspace(0, 2 * math.pi, 41)]
    sb = Builder()
    sb.sweep(ring, lambda s: (0.0125 * (1 + 0.08 * math.sin(s * 2 * math.pi * 9)), 0.0125), sides=12, ref=tuple(T0), caps=False,
             uvf=lambda L, an: (L / 0.16, an * 0.0125 / 0.16))
    tip = path[-1]
    V, F, U = superellipsoid((0, 0, 0), (0.036, 0.036, 0.034), e1=1.0, e2=1.0, nu=18, nv=10,
                             deform=lambda p, uv: p * (1 + 0.10 * noise.noise(p * 140)),
                             uvfn=lambda p: (p.x / 0.16, p.y / 0.16 + p.z / 0.16))
    sb.add_mesh([tip + v for v in V], F, U)
    trim = mesh("HatTrim", sb.v, sb.f, sb.uv, [(0.95, 0.95, 0.95)] * len(sb.v), True, M["sherpa"])
    return add("Hat", hat), add("HatTrim", trim), np.array(path)


def build_stocking(root):
    """A chewed little knit stocking dropped beside the bed (front-right), lying flat on the floor."""
    at = np.array([0.335, -0.335, 0.0])
    yaw = math.radians(-35)
    rz = np.array(Matrix.Rotation(yaw, 3, 'Z'))
    L = lambda p: at + rz @ np.array(p, np.float64)
    flat = 0.62

    def ell(c, r, a=0.0):
        return Ell(L(c), (r[0], r[1], r[2] * flat), rz @ np.array(Matrix.Rotation(math.radians(a), 3, 'Z')))
    sock = [(ell((0, 0.02, 0.018), (0.030, 0.045, 0.028)), 0.0, "union"),
            (ell((0.004, -0.045, 0.017), (0.028, 0.042, 0.027)), 0.02, "union"),
            (ell((0.030, -0.085, 0.016), (0.040, 0.026, 0.026), 25), 0.022, "union"),   # foot
            (ell((-0.004, -0.075, 0.016), (0.024, 0.024, 0.025)), 0.015, "union"),       # heel
            (Fn(lambda X, Y, Z: -Z, (-1, -1, -1), (1, 1, 1)), 0.004, "inter")]
    for bp in ((0.066, -0.092, 0.03), (0.058, -0.070, 0.03), (-0.028, 0.005, 0.03)):  # nibbled
        sock.append((Ell(L(bp), (0.007, 0.007, 0.012)), 0.004, "sub"))
    lo, hi = at - 0.16, at + 0.16
    lo[2], hi[2] = -0.01, 0.06
    V, F = sculpt("stocking", sock, lo, hi, 0.0022, smooth=3)
    V = V + vnormals(V, F) * (0.0012 * fbm(V * 90, 2, 31))[:, None]
    ob = raw_object("DogBed_Toy", V, F, M["knit"], root)
    decimate_ob(ob, 900)
    W = world_verts(ob)
    q = (W - at) @ rz
    lv = np.empty(len(ob.data.loops), np.int64); ob.data.loops.foreach_get("vertex_index", lv)
    uv = np.stack([q[lv, 0] / 0.24 + 0.3, q[lv, 1] / 0.24 + 0.62], 1)
    ob.data.uv_layers.new(name="UVMap").data.foreach_set("uv", uv.astype(np.float32).ravel())
    set_cols(ob, np.full((len(W), 3), 0.92))
    ob.data.polygons.foreach_set("use_smooth", [True] * len(ob.data.polygons))
    cuff = [(Cone(L((0, 0.062, 0.017)), L((0, 0.088, 0.017)), 0.030), 0.0, "union"),
            (Fn(lambda X, Y, Z: (Z - 0.034) * 1.0, (-1, -1, -1), (1, 1, 1)), 0.008, "inter"),
            (Fn(lambda X, Y, Z: -Z, (-1, -1, -1), (1, 1, 1)), 0.004, "inter")]
    V, F = sculpt("cuff", cuff, lo, hi, 0.0022, smooth=3)
    V = V + vnormals(V, F) * (0.002 * fbm(V * 120, 2, 33))[:, None]
    cf = raw_object("DogBed_ToyCuff", V, F, M["sherpa"], root)
    decimate_ob(cf, 500)
    W = world_verts(cf)
    lv = np.empty(len(cf.data.loops), np.int64); cf.data.loops.foreach_get("vertex_index", lv)
    cf.data.uv_layers.new(name="UVMap").data.foreach_set("uv", (W[lv, :2] / 0.16).astype(np.float32).ravel())
    set_cols(cf, np.full((len(W), 3), 0.9))
    cf.data.polygons.foreach_set("use_smooth", [True] * len(cf.data.polygons))
    join_into(ob, [cf])
    return ob


def build_dog():
    log("dog + bed")
    root = add("DogBed", None)
    root.empty_display_size = 0.3
    BP, HP, TP = body_prims(), head_prims(), tail_prims()

    # ---------------- bed: tartan bolster ring + cream sherpa cushion
    V, F = sculpt("bolster", bed_prims(BP + HP + TP), (-0.43, -0.43, -0.012), (0.43, 0.43, 0.235), 0.004, smooth=5)
    Nn = vnormals(V, F)
    V = V + Nn * (0.0018 * fbm(V * 28, 3, 5))[:, None]  # fabric puckers
    bed = raw_object("DogBed_Bolster", V, F, M["tartan"], root)
    decimate_ob(bed, 5200)
    me = bed.data
    W = world_verts(bed)
    lv = np.empty(len(me.loops), np.int64); me.loops.foreach_get("vertex_index", lv)
    lt = np.empty(len(me.polygons), np.int64); me.polygons.foreach_get("loop_total", lt)
    pol = np.repeat(np.arange(len(me.polygons)), lt)
    P = W[lv]
    ang = np.arctan2(P[:, 1], P[:, 0])
    rr = np.linalg.norm(P[:, :2], axis=1)
    tub = np.arctan2(P[:, 2] - BED_TUBE_H, rr - BED_R0)
    u = ang * BED_R0 / 0.30
    v = tub * 0.10 / 0.30
    per = 2 * math.pi * BED_R0 / 0.30
    for _ in range(2):  # seam at the back (ang = +-pi): keep faces continuous
        um = np.zeros(len(me.polygons)); np.add.at(um, pol, u); um /= lt
        d = u - um[pol]
        u = np.where(d > per / 2, u - per, np.where(d < -per / 2, u + per, u))
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", np.stack([u, v], 1).astype(np.float32).ravel())
    set_cols(bed, np.full((len(me.vertices), 3), 0.92))
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))

    V, F = sculpt("cushion", cushion_prims(BP + HP + TP), (-0.31, -0.31, -0.005), (0.31, 0.31, 0.12), 0.004, smooth=4)
    Nn = vnormals(V, F)
    V = V + Nn * (0.002 * fbm(V * 35, 3, 8))[:, None]
    cush = raw_object("DogBed_Cushion", V, F, M["sherpa"], root)
    decimate_ob(cush, 1800)
    W = world_verts(cush)
    lv = np.empty(len(cush.data.loops), np.int64); cush.data.loops.foreach_get("vertex_index", lv)
    cush.data.uv_layers.new(name="UVMap").data.foreach_set("uv", (W[lv, :2] / 0.16).astype(np.float32).ravel())
    set_cols(cush, np.full((len(cush.data.vertices), 3), 0.95))
    cush.data.polygons.foreach_set("use_smooth", [True] * len(cush.data.polygons))

    # ---------------- dog: body
    bones = Bones()
    bones.chain(SPINE, "back")
    bones.chain(LEG_FR + [(PAW_FR[0], 0.02)], "leg").chain(LEG_FL + [(PAW_FL[0], 0.02)], "leg")
    bones.chain(HIND + [(PAW_HL[0], 0.018)], "hind")
    bones.chain([(H((-0.06, 0, -0.03)), 0.05), (SPINE[0][0], 0.058)], "neck")

    def body_amp(V, N, bi):
        reg = np.array(bones.reg)[bi]
        a = np.full(len(V), 0.0035)
        a[reg == "leg"] = 0.0022
        a[reg == "hind"] = 0.0035
        under = np.clip(-N[:, 2], 0, 1)
        a += 0.004 * under  # belly / feather fringe
        return a
    V, F = sculpt("body", BP, (-0.27, -0.36, 0.03), (0.27, 0.32, 0.32), 0.0034, smooth=4, fur=(bones, body_amp, 3))
    body = raw_object("Dog_Body", V - np.array(BODY_ORIGIN), F, M["fur"], root, Matrix.Translation(BODY_ORIGIN))
    decimate_ob(body, 9000)

    # ---------------- head
    hb = Bones()
    hb.chain([(H((0.13, 0.0, -0.01)), 0.03), (H((0.04, 0.0, 0.02)), 0.05), (H((-0.07, 0.0, 0.0)), 0.055)], "head",
             up=tuple(HM[:, 2]))

    def head_amp(V, N, bi):
        q = to_head(V)
        a = np.full(len(V), 0.0018)
        a = np.where(q[:, 0] > 0.035, 0.0005, a)  # short fur on the muzzle / around the eyes
        return a
    hlo, hhi = HEAD_C - 0.16, HEAD_C + 0.16
    V, F = sculpt("head", HP, hlo, hhi, 0.0019, smooth=3, fur=(hb, head_amp, 9))
    head = raw_object("Dog_Head", V - np.array(NECK_PIVOT), F, M["fur"], body,
                      Matrix.Translation(NECK_PIVOT - BODY_ORIGIN))
    decimate_ob(head, 5600)
    # nose (own material, joined into the head node)
    V, F = sculpt("nose", nose_prims(), H((0.133, 0, -0.005)) - 0.03, H((0.133, 0, -0.005)) + 0.03, 0.0012, smooth=3)
    nose = raw_object("Dog_Nose", V - np.array(NECK_PIVOT), F, M["nose"], body, Matrix.Translation(NECK_PIVOT - BODY_ORIGIN))
    decimate_ob(nose, 600)
    nose.parent = head
    nose.matrix_world = head.matrix_world.copy()

    # ---------------- ears
    ears = {}
    for sd, nm in ((1, "Dog_Ear_R"), (-1, "Dog_Ear_L")):
        base = Vector(H((-0.012, 0.052 * sd, 0.024)))
        eb = Bones().chain([(H((-0.012, 0.056 * sd, 0.020)), 0.02), (H((0.014, 0.068 * sd, -0.062)), 0.02)], "ear",
                           up=tuple(HM[:, 1] * sd))
        V, F = sculpt(nm, ear_prims(sd), H((0.008, 0.06 * sd, -0.015)) - 0.1, H((0.008, 0.06 * sd, -0.015)) + 0.1,
                      0.0017, smooth=4, fur=(eb, lambda V, N, bi: np.full(len(V), 0.0016), 11 + sd))
        ob = raw_object(nm, V - np.array(base), F, M["fur"], head, Matrix.Translation(base - NECK_PIVOT))
        decimate_ob(ob, 1100)
        ears[sd] = (ob, eb)

    # ---------------- tail
    tb = Bones().chain(TAIL, "tail")
    V, F = sculpt("tail", TP, (-0.02, -0.29, 0.04), (0.31, 0.23, 0.22), 0.003, smooth=4,
                  fur=(tb, lambda V, N, bi: 0.004 + 0.005 * np.clip(-N[:, 2], 0, 1), 17))
    tail = raw_object("Dog_Tail", V - np.array(TAIL[0][0]), F, M["fur"], body,
                      Matrix.Translation(Vector(TAIL[0][0]) - BODY_ORIGIN))
    decimate_ob(tail, 2600)

    # ---------------- fur uv + colours
    for ob, bn, seed in [(body, bones, 1), (head, hb, 2), (tail, tb, 3)] + [(e[0], e[1], 4 + i) for i, e in enumerate(ears.values())]:
        fur_uvs(ob, bn, 0.09, seed)
    dog_colours(body, head, tail, ears, bones)
    scarf, ring = build_scarf(BP, HP)
    hat, trim, hat_path = build_hat()
    for ob in (scarf, hat, trim):
        ob.data.polygons.foreach_set("use_smooth", [True] * len(ob.data.polygons))
    scarf.matrix_world = Matrix.Identity(4)
    join_into(body, [scarf])
    join_into(head, [hat, trim])

    def near(P, path, r):
        d = np.full(len(P), 9.0)
        for i in range(len(path) - 1):
            ba = path[i + 1] - path[i]
            t = np.clip(((P - path[i]) @ ba) / max(ba @ ba, 1e-12), 0, 1)
            d = np.minimum(d, np.linalg.norm(P - (path[i] + t[:, None] * ba), axis=1))
        return d < r
    for ob in (body, head, nose, tail, ears[1][0], ears[-1][0]):
        ob.data.polygons.foreach_set("use_smooth", [True] * len(ob.data.polygons))
        if ob.data.color_attributes.get("Col") is None:
            set_cols(ob, np.ones((len(ob.data.vertices), 3)))
    nose.data.uv_layers.new(name="UVMap")
    uvn = nose.data.uv_layers[0]
    Wn = world_verts(nose)
    lv = np.empty(len(nose.data.loops), np.int64); nose.data.loops.foreach_get("vertex_index", lv)
    qn = to_head(Wn[lv])
    uvn.data.foreach_set("uv", np.stack([qn[:, 1] / 0.03, qn[:, 2] / 0.03], 1).astype(np.float32).ravel())

    toy = build_stocking(root)
    log("dog AO")
    parts = [bed, cush, toy, body, head, nose, tail, ears[1][0], ears[-1][0]]
    for ob in (body, head, tail, ears[1][0], ears[-1][0]):
        cl = np.empty(len(ob.data.vertices) * 4, np.float32)
        ob.data.color_attributes["Col"].data.foreach_get("color", cl)
        ob.data.attributes.new("Base", 'FLOAT_COLOR', 'POINT').data.foreach_set("color", cl)
    bake_ao(parts, dist=0.09, rays=24, strength=0.85)

    join_into(head, [nose])
    log("fur cards")

    def body_len(P, N, reg):
        L = np.full(len(P), 0.026)
        L = np.where(N[:, 2] < -0.15, 0.040, L)                  # belly fringe
        L = np.where(reg == "neck", 0.040, L)                    # ruff / bib
        L = np.where(reg == "leg", 0.016 + 0.02 * (N[:, 1] > 0.3), L)  # feathering on the back of the forelegs
        L = np.where(reg == "hind", 0.034, L)                    # breeches
        for pc in (PAW_FR[0], PAW_FL[0], PAW_HL[0]):
            L = np.where(np.linalg.norm(P - np.array(pc), axis=1) < 0.045, 0.0, L)   # clean paws
        L = np.where(P[:, 2] < BED_FLOOR + 0.012, 0.0, L)        # nothing buried in the cushion
        L = np.where(near(P, ring, 0.040), 0.0, L)               # under the scarf
        return L

    def head_len(P, N, reg):
        q = to_head(P)
        L = np.full(len(P), 0.017)
        L = np.where(q[:, 2] < -0.03, 0.024, L)                  # throat
        L = np.where(q[:, 0] > 0.025, 0.011, L)                  # short coat on the face
        L = np.where((q[:, 0] > 0.070) | ((q[:, 0] > 0.04) & (q[:, 2] > -0.005) & (np.abs(q[:, 1]) < 0.03)), 0.0, L)
        for pts in eye_lines().values():
            L = np.where(near(P, pts, 0.012), 0.0, L)               # keep the closed eyes readable
        L = np.where(near(P, ring, 0.040) | near(P, hat_path[:8], 0.055), 0.0, L)  # under scarf / hat
        return L

    def ear_len(P, N, reg):
        q = to_head(P)
        out = (N @ HM[:, 1]) * np.sign(q[:, 1]) > 0.1            # outer face only
        return (0.018 + 0.024 * np.clip((-q[:, 2] - 0.01) / 0.05, 0, 1)) * out * ~near(P, hat_path, 0.03)

    def tail_len(P, N, reg):
        return 0.050 + 0.040 * np.clip(-N[:, 2] + 0.3, 0, 1)

    for ob, bn, n, fn, sd, kw in [(body, bones, 1700, body_len, 21, {}), (head, hb, 600, head_len, 22, dict(droop=0.15, lift=(0.08, 0.3))),
                                  (tail, tb, 480, tail_len, 23, dict(droop=0.9, lift=(0.12, 0.4)))] + \
                                 [(e[0], e[1], 140, ear_len, 24 + i, dict(droop=0.6, lift=(0.05, 0.25)))
                                  for i, e in enumerate(ears.values())]:
        merge_geo(ob, *fur_cards(ob, bn, n, fn, sd, **kw), M["cards"])
    for ob in (body, head, tail, ears[1][0], ears[-1][0]):
        if "Base" in ob.data.attributes:
            ob.data.attributes.remove(ob.data.attributes["Base"])
    root["breed"] = "golden retriever (young), asleep; red knit scarf + velvet Santa hat"
    body["anim"] = "breathe: scale local X and Y by ~1.02 at ~0.25 Hz (origin = belly on the cushion)"
    head["anim"] = "lift: rotate about local X, negative = nose up (try -0.12 rad); origin = neck"
    tail["anim"] = "wag: rotate about local Y +-0.2 rad (sweeps over the cushion); thump: about local X; origin = tail root"
    ears[1][0]["anim"] = "twitch: rotate about local Z, negative = flick outward (~-0.2 rad); origin = ear base"
    ears[-1][0]["anim"] = "twitch: rotate about local Z, positive = flick outward (~0.2 rad); origin = ear base"
    return root


def dog_colours(body, head, tail, ears, bones):
    def patch(W, seed, f=14.0):
        return fbm(W * f, 2, seed)
    # body
    W, N = world_verts(body), world_normals(body)
    bi = bones.owner(W)
    reg = np.array(bones.reg)[bi]
    up = np.clip(N[:, 2], -1, 1)
    c = np.tile(GOLD, (len(W), 1))
    lite = np.clip(-up * 0.9 + 0.15, 0, 1)                    # underside / chest feathering lighter
    lite = np.maximum(lite, (reg == "neck") * np.clip(-N[:, 1] * 0.8, 0, 1) * 0.8)  # bib
    lite = np.maximum(lite, np.isin(reg, ["leg", "hind"]) * 0.35)
    dark = np.clip(up - 0.3, 0, 1) * (reg == "back")          # saddle darker
    c = c + (CREAM - c) * lite[:, None]
    c = c + (RED - c) * (0.55 * dark)[:, None]
    c *= (1 + 0.06 * patch(W, 1))[:, None]
    set_cols(body, np.clip(c, 0, 1))
    # tail: plume lighter underneath and toward the tip
    W, N = world_verts(tail), world_normals(tail)
    c = np.tile(GOLD, (len(W), 1))
    lite = np.clip(-N[:, 2] * 0.8 + 0.25, 0, 1)
    c = c + (CREAM - c) * lite[:, None]
    c *= (1 + 0.10 * patch(W, 2))[:, None]
    set_cols(tail, np.clip(c, 0, 1))
    # head
    W, N = world_verts(head), world_normals(head)
    q = to_head(W)
    c = np.tile(GOLD * 1.04, (len(W), 1))
    muz = np.clip((q[:, 0] - 0.05) / 0.03, 0, 1)
    c = c + (MUZ - c) * muz[:, None]
    c = c + (CREAM - c) * (np.clip(-q[:, 2] / 0.04, 0, 1) * 0.6)[:, None]            # chin / throat
    c = c + (RED - c) * (np.clip((q[:, 2] - 0.03) / 0.03, 0, 1) * 0.35)[:, None]       # crown
    # dark lid line + lashes, dark lip edge
    for sd, pts in eye_lines().items():
        P = np.array(pts)
        best = np.full(len(W), 9.0)
        for i in range(len(P) - 1):
            ba = P[i + 1] - P[i]
            t = np.clip(((W - P[i]) @ ba) / (ba @ ba), 0, 1)
            best = np.minimum(best, np.linalg.norm(W - (P[i] + t[:, None] * ba), axis=1))
        k = np.clip(1 - (best - 0.0022) / 0.0030, 0, 1)
        c = c * (1 - 0.92 * k)[:, None]
    lip = np.clip(1 - np.abs(q[:, 2] + 0.040) / 0.004, 0, 1) * (q[:, 0] > 0.05) * (np.abs(q[:, 1]) < 0.035)
    c = c * (1 - 0.8 * lip)[:, None]
    nose_ring = np.clip(1 - (np.linalg.norm(q - np.array([0.128, 0, -0.005]), axis=1) - 0.016) / 0.005, 0, 1)
    c = c * (1 - 0.7 * nose_ring)[:, None]
    c *= (1 + 0.06 * patch(W, 3, 20))[:, None]
    set_cols(head, np.clip(c, 0, 1))
    for sd, (ob, eb) in ears.items():
        W = world_verts(ob)
        q = to_head(W)
        c = np.tile(RED, (len(W), 1))
        edge = np.clip((-q[:, 2] - 0.02) / 0.04, 0, 1) * 0.4
        c = c + (GOLD - c) * edge[:, None]
        c *= (1 + 0.08 * patch(W, 4 + sd, 25))[:, None]
        set_cols(ob, np.clip(c, 0, 1))


# =========================================================================== SANTA (finale: knocks on the window, waves)
# Separate file: blender -b --factory-startup -P tree/build_props.py -- --only santa  ->  site/public/models/santa.glb
# Blender: faces -Y (glTF +Z), origin = ground between the boots. Rest pose: arms hanging.
#   Santa                 root (walk / turn)
#     Santa_LegL/R        origin = hip (swing about local X to walk)
#     Santa_Body          origin = hips (lean about local X)
#       Santa_Head        origin = neck (nod about X, tilt about Z, turn about Y)
#       Santa_ArmR/L      origin = shoulder
#         Santa_ForearmR/L  origin = elbow (glove + fur cuff ride along)
# Cloth: Poly Haven CC0 scans (velour_velvet, polar_fleece, fabric_leather_02; fetched once into dist/polyhaven/).
# Hair: thin multi-segment strand ribbons combed over sculpted SDF volumes (beard, moustache, brows, hair),
# gathered into locks that wave together; trims get short plush strands.
def unit(v):
    v = np.asarray(v, np.float64)
    return v / np.linalg.norm(v)


def nrm(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)


def torus(c, U, R, r):
    c, U = np.asarray(c, np.float64), unit(U)

    def f(X, Y, Z):
        qx, qy, qz = X - c[0], Y - c[1], Z - c[2]
        h = qx * U[0] + qy * U[1] + qz * U[2]
        rad = np.sqrt(np.maximum(qx * qx + qy * qy + qz * qz - h * h, 0))
        return np.sqrt((rad - R) ** 2 + h * h) - r
    m = R + r + 0.01
    return Fn(f, c - m, c + m)


def box_uv(ob, s):
    me = ob.data
    W = world_verts(ob)
    lv = np.empty(len(me.loops), np.int64); me.loops.foreach_get("vertex_index", lv)
    lt = np.empty(len(me.polygons), np.int64); me.polygons.foreach_get("loop_total", lt)
    fn = np.empty(len(me.polygons) * 3); me.polygons.foreach_get("normal", fn)
    ax = np.repeat(np.abs(fn.reshape(-1, 3)).argmax(1), lt)
    P = W[lv]
    u = np.where(ax == 0, P[:, 1], P[:, 0])
    v = np.where(ax == 2, P[:, 1], P[:, 2])
    uvl = me.uv_layers.get("UVMap") or me.uv_layers.new(name="UVMap")
    uvl.data.foreach_set("uv", (np.stack([u, v], 1) / s).astype(np.float32).ravel())


def fluff(V, F, amp, freq, seed):
    V = V + vnormals(V, F) * (amp * fbm(V * freq, 3, seed))[:, None]
    return taubin(V, F, 1, 0.3, -0.31)


def ph_tex(asset, kind, name, fn=None, noncolor=False, N=512):
    """A Poly Haven CC0 texture (1k jpg, downloaded once to dist/polyhaven/), box-filtered to N px and
    optionally re-graded by fn(linear rgb) -> linear rgb, saved as a props texture."""
    p = os.path.join(ROOT, "dist", "polyhaven", asset, f"{asset}_{kind}_1k.jpg")
    if not os.path.exists(p):
        import urllib.request
        os.makedirs(os.path.dirname(p), exist_ok=True)
        urllib.request.urlretrieve(f"https://dl.polyhaven.org/file/ph-assets/Textures/jpg/1k/{asset}/{asset}_{kind}_1k.jpg", p)
    img = bpy.data.images.load(p)
    img.scale(N, N)
    a = np.array(img.pixels[:], np.float32).reshape(N, N, 4)[::-1, :, :3]
    bpy.data.images.remove(img)
    if noncolor:
        return save(name, a, True)
    lin = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
    return save(name, fn(lin) if fn else lin)


def regrade(target, contrast=1.0):
    """Keep the scan's light/dark variation, move its mean colour to `target` (linear)."""
    def f(lin):
        L = lin.mean(-1, keepdims=True)
        m = L.mean()
        return np.clip(np.asarray(target) * (1 + contrast * (L / m - 1)), 0, 1)
    return f


def tex_strands(N=512, cols=4):
    """Hair-ribbon atlas: `cols` variants side by side, each a few fine tapering strands; root at v=0, tips at
    v=1. RGB = strand shade (rounded across each strand, darker at the root); A = coverage."""
    g = np.random.default_rng(73)
    A = np.zeros((N, N), np.float32)
    L = np.zeros((N, N), np.float32)
    cw = N // cols
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
    v = 1 - yy / (N - 1)           # 0 root .. 1 tip
    for k in range(cols):          # columns get lighter left to right: strands() picks darker ones for inner layers
        ns = 2 + (k % 2)
        for s in range(ns + 1):
            thin = s == ns                    # one wisp per variant
            x0 = k * cw + cw * (0.5 + s) / (ns + 0.6) + g.uniform(-3, 3)
            ln = g.uniform(0.82, 1.0) if not thin else g.uniform(0.55, 0.9)
            w0 = (cw / (ns + 0.6)) * (0.26 if thin else g.uniform(0.40, 0.50))
            ph, amp = g.uniform(0, 6.3), g.uniform(1.0, 3.0)
            cx = x0 + amp * np.sin(v * g.uniform(4, 8) + ph) + (k * cw + cw / 2 - x0) * 0.25 * v ** 2
            r = w0 * np.clip(1 - (v / ln) ** 1.6, 0, 1) + 0.35 * (v < ln)
            dx = np.abs(xx - cx)
            inside = (dx < r + 1) & (xx >= k * cw) & (xx < (k + 1) * cw)
            a = np.clip(r + 0.5 - dx, 0, 1) * inside
            lum = (0.74 + 0.10 * k + 0.12 * g.random()) * (0.62 + 0.38 * np.clip(v / 0.35, 0, 1)) * \
                (0.78 + 0.22 * np.sqrt(np.clip(1 - (dx / np.maximum(r, 0.5)) ** 2, 0, 1)))
            m = a > A
            L[m] = lum[m]
            A = np.maximum(A, a)
    L = np.where(A > 0, L, blur(L, 2) * 1.1)
    return save("santa_strands", np.repeat(np.clip(L, 0, 1)[..., None], 3, -1), alpha=np.clip(A * 1.2, 0, 1))


def tex_pile(k, n=3, N=512):
    """Shell-fur layer k of n (fleece pile): fibre tips as soft dots, fewer and finer toward the outer shell."""
    g = np.random.default_rng(80 + k)
    cnt, rad = int(9000 * (1 - 0.55 * k / n)), 2.6 * (1 - 0.35 * k / n)
    img = np.zeros((N, N), np.float32)
    P = (g.random((cnt, 2)) * N).astype(int)
    img[P[:, 1], P[:, 0]] = 1
    A = np.clip(blur(img, max(1, int(rad))) * rad * rad * 2.2, 0, 1)
    return save(f"santa_pile{k}", np.ones((N, N, 3)) * 0.95, alpha=A)


def tex_eye(N=256):
    """Eyeball, azimuthal around the gaze: uv radius 1 = 1.2 rad from the gaze. Blue-grey iris with radial
    fibres, dark limbal ring, pupil; sclera warming to pink at the corners."""
    yy, xx = (np.mgrid[0:N, 0:N] + 0.5) / N * 2 - 1
    r, a = np.sqrt(xx * xx + yy * yy), np.arctan2(yy, xx)
    fib = fft_noise(N, N, 0.7, 1, 1, 95)
    R = 0.56 / 1.2
    sclera = lerp3((0.78, 0.74, 0.70), (0.70, 0.42, 0.38), np.clip((r - 0.55) / 0.45, 0, 1) ** 2)
    t = np.clip(r / R, 0, 1)
    strand = 0.5 + 0.5 * np.sin(a * 70 + fib * 9)
    iris = lerp3((0.30, 0.38, 0.40), (0.07, 0.16, 0.28), np.clip((t - 0.35) / 0.5, 0, 1))
    iris = iris * (0.75 + 0.35 * strand)[..., None]
    iris = iris * (1 - 0.75 * np.clip((t - 0.82) / 0.18, 0, 1))[..., None]        # limbal ring
    col = np.where((r < R)[..., None], iris, sclera)
    col = np.where((r < 0.36 * R)[..., None], np.array([0.004, 0.004, 0.005]), col)
    return save("santa_eye", col)


def tex_rib(N=256):
    """Glove knit: fine vertical ribs."""
    yy, xx = np.mgrid[0:N, 0:N] / N
    h = 0.5 + 0.5 * np.sin(xx * 2 * math.pi * 24 + fft_noise(N, N, 1.2, 1, 1, 97) * 2)
    return nmap("santa_rib_normal", h * 0.7 + 0.3 * fft_noise(N, N, 0.6, 1, 1, 98), 2.0, 1)


class Field:
    """Trilinear sampler over a sculpt Grid: distance and normalised gradient."""

    def __init__(self, G):
        self.lo, self.h, self.d = G.lo.astype(np.float64), G.h, G.d
        self.n = np.array(G.d.shape)
        self.g = np.stack(np.gradient(G.d, G.h), -1).astype(np.float32)

    def _s(self, A, P):
        f = (P - self.lo) / self.h
        i = np.clip(np.floor(f).astype(np.int64), 0, self.n - 2)
        t = np.clip(f - i, 0, 1)
        out = 0
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    w = (t[:, 0] if dx else 1 - t[:, 0]) * (t[:, 1] if dy else 1 - t[:, 1]) * (t[:, 2] if dz else 1 - t[:, 2])
                    v = A[i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz]
                    out = out + (w[:, None] * v if v.ndim == 2 else w * v)
        return out

    def dist(self, P):
        return self._s(self.d, P)

    def normal(self, P):
        return nrm(self._s(self.g, P))


def surf_samples(V, F, n, g, mask=None):
    """Area-weighted random points on a quad mesh (optionally only where mask(centres) is true): P, N."""
    a, b, c, d = (V[F[:, i]] for i in range(4))
    area = 0.5 * (np.linalg.norm(np.cross(b - a, c - a), axis=1) + np.linalg.norm(np.cross(c - a, d - a), axis=1))
    if mask is not None:
        area = area * mask((a + b + c + d) / 4)
    pick = g.choice(len(F), n, p=area / area.sum())
    u, w = g.random(n)[:, None], g.random(n)[:, None]
    q = F[pick]
    P = (V[q[:, 0]] * (1 - u) + V[q[:, 1]] * u) * (1 - w) + (V[q[:, 3]] * (1 - u) + V[q[:, 2]] * u) * w
    Nv = vnormals(V, F)
    N = nrm((Nv[q[:, 0]] * (1 - u) + Nv[q[:, 1]] * u) * (1 - w) + (Nv[q[:, 3]] * (1 - u) + Nv[q[:, 2]] * u) * w)
    return P, N


def strands(fld, P0, N0, D0, L, g, seg=8, lift=(0.0006, 0.006), width=0.0024, clump=12, gather=0.7,
            wave=(0.003, 1.5), gravity=0.5, hug=0.8, free_below=-0.4):
    """Hair ribbons rooted at P0 (normals N0), combed along D0, each lying at its own height `lift` over the
    field's surface (hug = how strongly it is held there; where the surface turns under, it hangs free).
    Every `clump`-th strand leads a lock: the rest gather to it toward the tip and wave with it.
    Returns world-space (V, F, UV, N) quads, normals taken from the volume so the hair shades softly; inner
    layers use the darker atlas columns (no vertex colours: keeps the file small)."""
    n = len(P0)
    off = g.uniform(*lift, n)
    st = (L / seg)[:, None]
    P = np.zeros((n, seg + 1, 3))
    P[:, 0] = P0 - N0 * 0.0008
    d = nrm(nrm(D0) + N0 * 0.5)
    down = np.array([0, 0, -1.0])
    for i in range(1, seg + 1):
        nn = fld.normal(P[:, i - 1]) if fld else N0
        d = nrm(d + down * gravity * 0.3)
        tang = nrm(d - nn * np.einsum('ij,ij->i', d, nn)[:, None])
        d = nrm(d * (1 - 0.6 * hug) + tang * 0.6 * hug)
        p = P[:, i - 1] + d * st
        if fld:
            dd = fld.dist(p) - off
            nn = fld.normal(p)
            k = np.where(dd < 0, 1.0, np.where(nn[:, 2] < free_below, 0.0, hug))
            p = p - nn * (dd * k)[:, None]
            d = nrm(p - P[:, i - 1])
        P[:, i] = p
    t = np.linspace(0, 1, seg + 1)[None, :, None]
    # locks: nearest guide root, gather toward its path, share its wave
    gi = np.arange(0, n, clump)
    owner = gi[np.argmin(((P0[:, None, :] - P0[None, gi, :]) ** 2).sum(-1), 1)]
    P = P + gather * t ** 0.8 * (P[owner] - P)
    T = np.gradient(P, axis=1)
    side = nrm(np.cross(T, N0[:, None, :]))
    ph, fq, am = g.uniform(0, 6.3, n)[owner], g.uniform(0.6, 1.4, n)[owner] * wave[1], g.uniform(0.5, 1.0, n)[owner] * wave[0]
    w = np.sin(2 * math.pi * fq[:, None] * t[..., 0] + ph[:, None]) * am[:, None] * t[..., 0] ** 0.7
    P = P + side * w[..., None] + side * (g.normal(0, 0.15, n)[:, None] * wave[0] * t[..., 0])[..., None]
    if fld:   # never inside the volume
        flat = P.reshape(-1, 3)
        dd = fld.dist(flat) - 0.0004
        flat = flat - fld.normal(flat) * np.minimum(dd, 0)[:, None]
        P = flat.reshape(P.shape)
    T = nrm(np.gradient(P, axis=1))
    VN = fld.normal(P.reshape(-1, 3)).reshape(P.shape) if fld else np.repeat(N0[:, None], seg + 1, 1)
    VN = nrm(np.where(np.linalg.norm(VN, axis=-1, keepdims=True) > 0.5, VN, N0[:, None]))
    side = nrm(np.cross(T, VN))
    ro = g.uniform(-0.5, 0.5, n)[:, None, None]
    side = nrm(side * np.cos(ro) + VN * np.sin(ro))
    wd = width * g.uniform(0.75, 1.25, n)[:, None] * (1 - 0.6 * t[..., 0] ** 2)
    A = P - side * wd[..., None] / 2
    B = P + side * wd[..., None] / 2
    V = np.stack([A, B], 2).reshape(-1, 3)                       # strand s, point i, edge e -> (s*(seg+1)+i)*2+e
    base = (np.arange(n)[:, None] * (seg + 1) + np.arange(seg)[None, :]) * 2
    F = np.stack([base, base + 1, base + 3, base + 2], -1).reshape(-1, 4)
    depth = (off - lift[0]) / max(lift[1] - lift[0], 1e-9)
    k = np.clip((depth * 4 + g.uniform(-0.6, 0.6, n)).astype(int), 0, 3)
    u = np.stack([k / 4 + 0.006, (k + 1) / 4 - 0.006], 1)
    UV = np.stack([np.broadcast_to(u[:, None, :], (n, seg + 1, 2)), np.broadcast_to(t, (n, seg + 1, 2))], -1).reshape(-1, 2)
    NN = nrm(VN + 0.15 * T * g.uniform(-1, 1, n)[:, None, None]).repeat(2, 1).reshape(-1, 3)
    return V, F, UV, NN


def ribbon_ob(name, R, material, owner):
    """A mesh object straight from strands() arrays (positions relative to owner's pivot), custom normals."""
    V, F, UV, N = R
    pv = np.array(owner.matrix_world.translation)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(V)); me.vertices.foreach_set("co", (V - pv).astype(np.float32).ravel())
    me.loops.add(F.size); me.loops.foreach_set("vertex_index", F.ravel().astype(np.int32))
    me.polygons.add(len(F)); me.polygons.foreach_set("loop_start", np.arange(0, F.size, 4, dtype=np.int32))
    me.update(calc_edges=True)
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", UV[F.ravel()].astype(np.float32).ravel())
    me.polygons.foreach_set("use_smooth", np.ones(len(F), bool))
    me.normals_split_custom_set_from_vertices([tuple(x) for x in N])
    me.materials.append(material)
    return add(name, me, None, owner)


def folds(V, N, a, b, lam, amp, zig=1.8, seed=0):
    """Ring folds round the axis a->b (sleeves, trousers): a crest every `lam` m that zigzags round the limb;
    amp(s) with s = 0..1 along the axis. Valleys sharp, crests round."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    u = unit(b - a)
    e1 = unit(np.cross(u, [0.3, 0.2, 0.9]))
    e2 = np.cross(u, e1)
    q = V - a
    s = q @ u
    ang = np.arctan2(q @ e2, q @ e1)
    ph = math.pi * s / lam * (1 + 0.25 * fbm(np.stack([s * 9, s * 9, s * 9], 1), 1, seed + 1)) + zig * np.sin(2 * ang + seed) \
        + 1.6 * fbm(V * 14, 2, seed)
    depth = 0.55 + 0.45 * np.clip(fbm(V * 9, 2, seed + 2) + 0.4 * np.cos(ang - seed), -1, 1)
    return V + N * (amp(s / np.linalg.norm(b - a)) * depth * (np.abs(np.sin(ph)) - 0.64))[:, None]


def build_santa():
    log("santa")
    RED = (0.30, 0.009, 0.016)
    VEL_A = ph_tex("velour_velvet", "diff", "santa_velvet_albedo", regrade(RED, 0.9))
    VEL_N = ph_tex("velour_velvet", "nor_gl", "santa_velvet_normal", noncolor=True)
    VEL_R = ph_tex("velour_velvet", "rough", "santa_velvet_rough", noncolor=True)
    FLE_A = ph_tex("polar_fleece", "diff", "santa_fleece_albedo", regrade((0.88, 0.91, 0.96), 0.8))
    FLE_N = ph_tex("polar_fleece", "nor_gl", "santa_fleece_normal", noncolor=True)
    LEA_A = ph_tex("fabric_leather_02", "diff", "santa_leather_albedo", regrade((0.009, 0.008, 0.008), 1.5))
    LEA_N = ph_tex("fabric_leather_02", "nor_gl", "santa_leather_normal", noncolor=True)
    LEA_R = ph_tex("fabric_leather_02", "rough", "santa_leather_rough", noncolor=True)
    STR_A, EYE_A, RIB_N = tex_strands(), tex_eye(), tex_rib()
    S = dict(
        velvet=mat("Santa_Velvet", VEL_A, VEL_N, 0.8, rough_tex=VEL_R, sheen=1.0, sheen_tint=(1.0, 0.36, 0.36)),
        fur=mat("Santa_Fur", FLE_A, FLE_N, 1.0, rough=0.95, sheen=0.4),
        hair=mat("Santa_Hair", None, FUR_N, 0.6, rough=0.62, sheen=0.35),
        strands=mat("Santa_HairStrands", STR_A, None, rough=0.5, sheen=0.35, spec=0.5, vcol=False, color=(0.88, 0.92, 1.0)),
        skin=mat("Santa_Skin", None, None, rough=0.5, sheen=0.25, sheen_tint=(1.0, 0.70, 0.60), spec=0.4),
        eye=mat("Santa_Eye", EYE_A, None, rough=0.04, spec=1.0, vcol=False),
        leather=mat("Santa_Leather", LEA_A, LEA_N, 0.8, rough_tex=LEA_R, spec=0.6),
        gold=mat("Santa_Gold", None, None, rough=0.22),
        glove=mat("Santa_Glove", None, RIB_N, 0.5, rough=0.88, sheen=0.35),
    )
    S["gold"].node_tree.nodes["Principled BSDF"].inputs["Metallic"].default_value = 1.0
    nt = S["strands"].node_tree
    tx = next(n for n in nt.nodes if n.type == 'TEX_IMAGE')
    rd = nt.nodes.new("ShaderNodeMath"); rd.operation = 'ROUND'
    nt.links.new(tx.outputs["Alpha"], rd.inputs[0])
    nt.links.new(rd.outputs[0], nt.nodes["Principled BSDF"].inputs["Alpha"])
    S["strands"].use_backface_culling = False

    WHITE, SKIN, ROSY = (1, 1, 1), np.array([0.78, 0.45, 0.34]), np.array([0.80, 0.22, 0.18])
    HAIR, GOLDC, GLOVE = (0.56, 0.59, 0.64), (0.95, 0.68, 0.32), (0.86, 0.85, 0.81)
    g = np.random.default_rng(SEED)
    root = add("Santa", None)
    root.empty_display_size = 0.4
    nodes = {}

    def node(name, pivot, parent):
        ob = add(name, None, Matrix.Translation(Vector(pivot) - (parent.matrix_world.translation if parent else Vector())), parent or root)
        bpy.context.view_layer.update()
        nodes[name] = ob
        return ob

    def piece(name, V, F, m, owner, col, uv=0.25, target=None):
        pv = np.array(owner.matrix_world.translation)
        ob = raw_object(name, V - pv, F, m, owner)
        if target:
            decimate_ob(ob, target)
        ob.data.polygons.foreach_set("use_smooth", [True] * len(ob.data.polygons))
        set_cols(ob, np.tile(np.asarray(col, np.float64), (len(ob.data.vertices), 1)))
        if uv:
            box_uv(ob, uv)
        return ob

    def grid_mesh(G, smooth=3):
        V, F = sdf_mesh(G)
        return taubin(V, F, smooth), F

    parts = {}      # node name -> mesh pieces (joined at the end)
    hair = {}       # node name -> strand ribbons (added after the AO bake)
    flat = Fn(lambda X, Y, Z: -Z, (-1, -1, -1), (1, 1, 1))

    # ---------------- legs (trousers + boots), one node each so they can swing
    for sd, nm in ((-1, "Santa_LegR"), (1, "Santa_LegL")):
        x = 0.118 * sd
        nd = node(nm, (x, 0.0, 0.86), None)
        tr = [(Cone((x, 0.0, 0.90), (x * 1.04, -0.01, 0.34), 0.104, 0.072), 0.0, "union")]
        V, F = sculpt(nm + "_tr", tr, (x - 0.14, -0.15, 0.25), (x + 0.14, 0.15, 0.96), 0.005, 3)
        V = folds(V, vnormals(V, F), (x * 1.04, -0.01, 0.34), (x, 0, 0.90), 0.045,
                  lambda s: 0.009 * np.clip(1 - s / 0.45, 0, 1) ** 1.5 + 0.002, seed=3 + sd)
        a = piece(nm + "_Trousers", V, F, S["velvet"], nd, WHITE, uv=0.22, target=2600)
        bt = [(Cone((x * 1.04, -0.005, 0.40), (x * 1.04, 0.0, 0.10), 0.088, 0.084), 0.0, "union"),
              (Ell((x * 1.04, -0.075, 0.068), (0.082, 0.150, 0.068)), 0.045, "union"),
              (torus((x * 1.04, -0.005, 0.395), (0, 0, 1), 0.090, 0.016), 0.008, "union"),
              (flat, 0.004, "inter")]
        V, F = sculpt(nm + "_bt", bt, (x - 0.13, -0.26, -0.01), (x + 0.13, 0.12, 0.43), 0.004, 3)
        V = folds(V, vnormals(V, F), (x, 0, 0.12), (x, 0, 0.40), 0.03, lambda s: 0.004 * np.clip((s - 0.25) / 0.4, 0, 1), seed=9)
        b = piece(nm + "_Boot", V, F, S["leather"], nd, WHITE, uv=0.18, target=2600)
        parts[nm] = [a, b]

    # ---------------- torso: velvet coat (folds: flutes below the belt, blousing above it), belt, fur trims
    body = node("Santa_Body", (0.0, 0.0, 0.90), None)
    TORSO = [(Ell((0, -0.07, 1.04), (0.33, 0.34, 0.33)), 0.0, "union"),                 # big round belly (pear)
             (Ell((0, 0.0, 1.30), (0.20, 0.18, 0.17)), 0.14, "union"),
             (Cone((-0.12, 0.01, 1.37), (0.12, 0.01, 1.37), 0.075), 0.14, "union"),            # narrow sloped shoulders
             (Cone((0, 0.0, 0.92), (0, 0.01, 0.62), 0.25, 0.29), 0.10, "union"),               # skirt tucks under the belly
             (Cone((0, 0.0, 1.40), (0, -0.01, 1.54), 0.072, 0.064), 0.04, "union"),
             (Fn(lambda X, Y, Z: 0.60 - Z, (-1, -1, -1), (1, 1, 3)), 0.01, "inter")]
    G = Grid((-0.38, -0.41, 0.57), (0.38, 0.34, 1.60), 0.005).apply(TORSO)
    d0 = G.d.copy()
    _, X, Y, Z = G.full()
    V, F = grid_mesh(G)
    Nn = vnormals(V, F)
    ang = np.arctan2(V[:, 1] + 0.01, V[:, 0])
    z = V[:, 2]
    skirt = np.clip((0.93 - z) / 0.22, 0, 1)
    blouse = np.exp(-np.clip(z - 0.99, 0, None) / 0.07) * (z > 0.99)
    belly = np.exp(-((z - 1.12) / 0.12) ** 2) * (V[:, 1] < -0.1)
    disp = 0.018 * skirt * (np.abs(np.sin(8 * ang + 1.6 * fbm(V * 9, 2, 81))) - 0.64)                # flutes
    disp += 0.010 * blouse * (np.abs(np.sin(11 * ang + 1.4 * fbm(V * 12, 2, 82))) - 0.64)               # blousing
    disp += 0.004 * blouse * (np.abs(np.sin(math.pi * (z - 0.99) / 0.03 + 2 * fbm(V * 14, 2, 83))) - 0.64)
    tens = np.abs(np.sin(math.pi * ((V[:, 2] - 0.97) * 0.6 - np.abs(V[:, 0]) * 1.0) / 0.05 + fbm(V * 10, 2, 84)))
    disp += 0.004 * belly * (tens - 0.64)                                                              # strain at the buttons
    V = taubin(V + Nn * disp[:, None], F, 1, 0.3, -0.31)
    coat = piece("Santa_Coat", V, F, S["velvet"], body, WHITE, uv=0.22, target=12000)
    G.d = np.maximum(d0 - 0.013, np.abs(Z - 0.97) - 0.033)
    V, F = grid_mesh(G, 2)
    belt = piece("Santa_Belt", V, F, S["leather"], body, WHITE, uv=0.18, target=1600)
    ys = np.linspace(-0.5, 0, 500)
    yf = ys[np.argmax(field_at(TORSO, np.stack([np.zeros(500), ys, np.full(500, 0.97)], 1)) < 0)]
    bc = (0, yf - 0.019, 0.97)
    bk = [(RBox(bc, (0.056, 0.008, 0.044), 0.006), 0.0, "union"), (RBox(bc, (0.034, 0.03, 0.023), 0.004), 0.003, "sub"),
          (Cone((bc[0] - 0.03, bc[1] - 0.006, bc[2]), (bc[0] + 0.012, bc[1] - 0.006, bc[2]), 0.004), 0.0, "union")]
    V, F = sculpt("buckle", bk, np.array(bc) - 0.08, np.array(bc) + 0.08, 0.0015, 1)
    buckle = piece("Santa_Buckle", V, F, S["gold"], body, GOLDC, uv=0, target=800)
    belt_band = np.abs(Z - 0.97) - 0.040
    trims = [np.maximum.reduce([d0 - 0.026, np.abs(X) - 0.052, Y + 0.06, Z - 1.43, -belt_band]),   # placket
             np.maximum(d0 - 0.028, Z - 0.685),                                                    # hem
             np.maximum.reduce([d0 - 0.03, np.abs(Z - 1.46) - 0.034, np.sqrt(X * X + Y * Y) - 0.15])]  # collar
    G.d = np.minimum.reduce(trims)
    V, F = grid_mesh(G, 2)
    V = fluff(V, F, 0.006, 55, 31)
    trim = piece("Santa_CoatFur", V, F, S["fur"], body, WHITE, uv=0.12, target=3500)
    parts["Santa_Body"] = [coat, belt, buckle, trim]
    del G, d0, X, Y, Z

    # ---------------- arms: velvet sleeves (ring folds bunching at the elbow and the cuff), fur cuffs, gloves
    def hand(W, d, palm_n):
        d = unit(d)
        n = unit(np.asarray(palm_n) - d * (np.asarray(palm_n) @ d))
        s = unit(np.array([0, -1.0, 0]) - d * (-d[1]) - n * (-n[1]))   # thumb side = forward
        rot = np.stack([s, d, n], 1)
        Pc = W + d * 0.072
        return [(Cone(W - d * 0.012, W + d * 0.03, 0.054, 0.048), 0.0, "union"),                  # cartoon mitten
                (Ell(Pc + d * 0.018 + n * 0.006, (0.050, 0.072, 0.036), rot), 0.03, "union"),
                (Cone(Pc + s * 0.030 + n * 0.010 - d * 0.018, Pc + s * 0.060 + n * 0.022 + d * 0.028, 0.020, 0.017), 0.018, "union"),
                (Cone(Pc + d * 0.03 + s * 0.026 + n * 0.03, Pc + d * 0.075 + s * 0.026 + n * 0.03, 0.002), 0.003, "sub")]
    for sd, nm in ((-1, "R"), (1, "L")):
        Sh = np.array([0.215 * sd, 0.0, 1.31]); E = np.array([0.345 * sd, -0.05, 1.09]); Wr = np.array([0.34 * sd, -0.15, 0.89])
        arm = node("Santa_Arm" + nm, Sh, body)
        up = [(Ell(Sh + np.array([-0.02 * sd, 0, 0.02]), (0.085, 0.09, 0.085)), 0.0, "union"), (Cone(Sh, E, 0.085, 0.072), 0.08, "union")]
        V, F = sculpt("arm" + nm, up, np.minimum(Sh, E) - 0.13, np.maximum(Sh, E) + 0.13, 0.004, 3)
        V = taubin(folds(V, vnormals(V, F), Sh, E, 0.038, lambda s: 0.014 * np.clip((s - 0.4) / 0.5, 0, 1) ** 1.2 + 0.003, seed=5 + sd), F, 1, 0.3, -0.31)
        a = piece("Santa_Arm" + nm + "_Sleeve", V, F, S["velvet"], arm, WHITE, uv=0.22, target=3000)
        parts["Santa_Arm" + nm] = [a]
        fa = node("Santa_Forearm" + nm, E, arm)
        d = unit(Wr - E)
        lo, hi = np.minimum(E, Wr) - 0.2, np.maximum(E, Wr) + 0.2
        V, F = sculpt("fore" + nm, [(Cone(E, Wr, 0.078, 0.068), 0.0, "union")], lo, hi, 0.004, 3)
        V = taubin(folds(V, vnormals(V, F), E, Wr, 0.032,
                         lambda s: 0.015 * np.clip(1 - s / 0.45, 0, 1) ** 1.2 + 0.008 * np.clip((s - 0.65) / 0.35, 0, 1) + 0.003,
                         seed=7 + sd), F, 1, 0.3, -0.31)
        a = piece("Santa_Forearm" + nm + "_Sleeve", V, F, S["velvet"], fa, WHITE, uv=0.22, target=2600)
        V, F = sculpt("cuff" + nm, [(torus(Wr - d * 0.004, d, 0.063, 0.028), 0.0, "union")], lo, hi, 0.003, 2)
        V = fluff(V, F, 0.005, 60, 40 + sd)
        b = piece("Santa_Forearm" + nm + "_Cuff", V, F, S["fur"], fa, WHITE, uv=0.12, target=1000)
        V, F = sculpt("glove" + nm, hand(Wr, d, (-sd, 0, 0)), lo, hi, 0.0025, 3)
        c = piece("Santa_Forearm" + nm + "_Glove", V, F, S["glove"], fa, GLOVE, uv=0.05, target=3000)
        parts["Santa_Forearm" + nm] = [a, b, c]

    # ---------------- head: face, eyes, spectacles, beard / moustache / brows / hair volumes + strands, hat
    head = node("Santa_Head", (0.0, -0.015, 1.52), body)
    Hc = (0, -0.025, 1.645)
    RE = 0.0158
    EC = [np.array((x * 0.036, -0.1125, 1.659)) for x in (-1, 1)]

    def lid(c, sx):
        """Eyelids: a shell round the eyeball, open in a smiling almond (upper lid low and heavy, lower lid
        pushed up into a crescent by the cheeks)."""
        c = np.asarray(c, np.float64)

        def f(X, Y, Z):
            qx, qy, qz = X - c[0], Y - c[1], Z - c[2]
            r = np.sqrt(qx * qx + qy * qy + qz * qz) + 1e-9
            a, b, fw = qx * sx / r, qz / r, -qy / r
            up = 0.27 - 1.0 * (a + 0.06) ** 2
            lo = -0.17 + 0.22 * a - 0.8 * a ** 2 + 0.25 * np.clip(a - 0.2, 0, None)
            opening = np.maximum.reduce([b - up, lo - b, -fw]) * RE
            shell = np.abs(r - (RE + 0.0017)) - 0.0013
            return np.maximum(shell, -opening)
        return Fn(f, c - 0.03, c + 0.03)
    FACE = [(Ell(Hc, (0.100, 0.108, 0.122)), 0.0, "union"),
            (Ell((0, -0.06, 1.582), (0.084, 0.076, 0.062)), 0.04, "union")]
    for x in (-1, 1):
        FACE += [(Ell((x * 0.052, -0.106, 1.618), (0.037, 0.032, 0.030)), 0.020, "union"),            # apple cheeks
                 (Ell((x * 0.070, -0.083, 1.640), (0.030, 0.034, 0.034)), 0.020, "union"),            # cheekbones
                 (Ell((x * 0.100, -0.015, 1.635), (0.016, 0.028, 0.038)), 0.010, "union"),            # ears
                 (Ell(EC[(x + 1) // 2], (RE + 0.0009,) * 3), 0.003, "sub"),                            # sockets
                 (Cone((x * 0.024, -0.124, 1.637), (x * 0.052, -0.116, 1.639), 0.0045), 0.005, "union"),  # under-eye bag
                 (Cone((x * 0.058, -0.103, 1.664), (x * 0.071, -0.093, 1.672), 0.0012), 0.003, "sub"),    # crow's feet
                 (Cone((x * 0.058, -0.104, 1.655), (x * 0.072, -0.094, 1.652), 0.0012), 0.003, "sub"),
                 (Ell((x * 0.016, -0.141, 1.619), (0.011, 0.010, 0.009)), 0.006, "union"),             # alae
                 (Ell((x * 0.009, -0.151, 1.6125), (0.0045, 0.005, 0.003)), 0.002, "sub")]             # nostrils
    FACE += [(Cone((-0.050, -0.121, 1.685), (0.050, -0.121, 1.685), 0.012), 0.016, "union"),             # brow ridge
             (Cone((0, -0.127, 1.678), (0, -0.142, 1.637), 0.0095, 0.012), 0.010, "union"),            # nose bridge
             (Ell((0, -0.153, 1.622), (0.027, 0.025, 0.024)), 0.012, "union"),                         # round button nose
             (Ell((0, -0.141, 1.566), (0.019, 0.012, 0.0085)), 0.008, "union"),                        # lower lip
             (Cone((-0.03, -0.112, 1.705), (0.03, -0.112, 1.705), 0.0011), 0.003, "sub")]              # forehead line
    lo, hi = np.array(Hc) - 0.16, np.array(Hc) + 0.16
    GF = Grid(lo, hi, 0.0016).apply(FACE)
    face_fld = Field(GF)
    V, F = grid_mesh(GF, 3)
    del GF
    face = piece("Santa_Face", V, F, S["skin"], head, SKIN, uv=0, target=9000)
    # eyelids: too thin for the face grid, sculpted finely on their own (their backs hide inside the face)
    V, F = sculpt("lids", [(lid(EC[0], -1), 0.0, "union"), (lid(EC[1], 1), 0.0, "union")], (-0.066, -0.146, 1.628), (0.066, -0.09, 1.692), 0.0006, 2)
    lids = piece("Santa_Lids", V, F, S["skin"], head, SKIN, uv=0, target=5000)
    lids_col = SKIN + (ROSY - SKIN) * 0.12
    W = world_verts(face)
    rosy = np.zeros(len(W))
    for c, r in (((0.05, -0.11, 1.62), 0.04), ((-0.05, -0.11, 1.62), 0.04), ((0, -0.153, 1.624), 0.028), ((0, -0.141, 1.566), 0.02)):
        rosy = np.maximum(rosy, np.clip(1 - np.linalg.norm(W - np.array(c), axis=1) / r, 0, 1) ** 1.2)
    set_cols(face, (SKIN + (ROSY - SKIN) * (0.8 * rosy)[:, None]) * (0.93 + 0.1 * fbm(W * 110, 2, 86))[:, None])

    # eyeballs: UV spheres with the pole on the gaze; iris texture mapped azimuthally round it
    eyes = []
    for c in EC:
        gz = unit(np.array([-c[0] * 0.6, -1.0, -0.06]))           # looking at the visitor, a touch down
        e1 = unit(np.cross(gz, [0, 0, 1.0])); e2 = np.cross(e1, gz)
        nu, nv = 32, 20
        th = np.linspace(0, math.pi, nv + 1)[:, None]; phi = np.linspace(0, 2 * math.pi, nu + 1)[None, :]
        dirs = (np.cos(th)[..., None] * gz + np.sin(th)[..., None] * (np.cos(phi)[..., None] * e1 + np.sin(phi)[..., None] * e2)).reshape(-1, 3)
        Vs = c + dirs * RE
        ii, jj = np.meshgrid(np.arange(nv), np.arange(nu), indexing='ij')
        q = (ii * (nu + 1) + jj).ravel()
        Fq = np.stack([q, q + 1, q + nu + 2, q + nu + 1], 1)
        ob = raw_object("Santa_Eye", Vs - np.array(head.matrix_world.translation), Fq, S["eye"], head)
        ob.data.polygons.foreach_set("use_smooth", [True] * len(ob.data.polygons))
        lv = np.empty(len(ob.data.loops), np.int64); ob.data.loops.foreach_get("vertex_index", lv)
        tt = np.repeat(th, nu + 1, 1).ravel()[lv]; pp = np.repeat(phi, nv + 1, 0).ravel()[lv]
        rr = np.clip(tt / 1.2, 0, 1) * 0.5
        ob.data.uv_layers.new(name="UVMap").data.foreach_set("uv", np.stack([0.5 + rr * np.cos(pp), 0.5 + rr * np.sin(pp)], 1).astype(np.float32).ravel())
        set_cols(ob, np.ones((len(Vs), 3)))
        eyes.append(ob)
    eye = join_into(eyes[0], eyes[1:])
    gl = [(torus((x * 0.037, -0.150, 1.651), (0, 1, 0), 0.0225, 0.0017), 0.0, "union") for x in (-1, 1)]
    gl += [(Cone((-0.017, -0.153, 1.651), (0.017, -0.153, 1.651), 0.0015), 0.0, "union")]
    gl += [(Cone((x * 0.059, -0.149, 1.655), (x * 0.103, -0.055, 1.656), 0.0013), 0.0, "union") for x in (-1, 1)]
    V, F = sculpt("specs", gl, (-0.115, -0.165, 1.62), (0.115, -0.04, 1.68), 0.0008, 1)
    specs = piece("Santa_Specs", V, F, S["gold"], head, GOLDC, uv=0, target=1600)

    # beard + head hair: one volume (the strands comb over it); moustache and brows: their own
    BEARD = [(Ell((0, -0.108, 1.49), (0.118, 0.08, 0.13)), 0.0, "union"),                                  # lobed, full
             (Ell((0, -0.140, 1.52), (0.075, 0.05, 0.06)), 0.04, "union"),
             (Ell((0, -0.142, 1.37), (0.055, 0.05, 0.07)), 0.05, "union"),
             (Ell((-0.055, -0.13, 1.43), (0.062, 0.056, 0.08)), 0.04, "union"),
             (Ell((0.058, -0.128, 1.44), (0.06, 0.055, 0.075)), 0.04, "union"),
             (Ell((0, 0.02, 1.62), (0.113, 0.10, 0.09)), 0.04, "union"),
             (Ell((0, 0.045, 1.53), (0.10, 0.07, 0.07)), 0.05, "union")]                                 # back + nape
    for x in (-1, 1):
        BEARD += [(Ell((x * 0.078, -0.09, 1.565), (0.055, 0.06, 0.07)), 0.04, "union"),
                  (Cone((x * 0.099, -0.02, 1.69), (x * 0.108, -0.07, 1.56), 0.024, 0.034), 0.03, "union")]  # sideburns
    BEARD += [(Fn(lambda X, Y, Z: np.where(Y < 0.0, Z - (1.598 + 0.95 * np.maximum(np.abs(X) - 0.05, 0)), Z - 1.705),
                  (-1, -1, -1), (1, 1, 3)), 0.012, "inter"),
              (Ell((0, -0.15, 1.565), (0.021, 0.03, 0.010)), 0.006, "sub")]                               # mouth
    GB = Grid((-0.17, -0.25, 1.24), (0.17, 0.16, 1.74), 0.0025).apply(BEARD)
    beard_fld = Field(GB)
    VB, FB = grid_mesh(GB, 3)
    del GB
    MUST = []
    for x in (-1, 1):
        MUST += chain([((0, -0.158, 1.601), 0.014), ((x * 0.028, -0.162, 1.592), 0.020), ((x * 0.058, -0.152, 1.577), 0.019),
                       ((x * 0.084, -0.132, 1.566), 0.013), ((x * 0.100, -0.112, 1.570), 0.007)], 0.008)
    GM = Grid((-0.12, -0.19, 1.55), (0.12, -0.08, 1.63), 0.0015).apply(MUST)
    must_fld = Field(GM)
    VM, FM = grid_mesh(GM, 3)
    del GM
    BROW = []
    for x in (-1, 1):
        BROW += chain([((x * 0.012, -0.133, 1.684), 0.004), ((x * 0.040, -0.130, 1.691), 0.0055), ((x * 0.066, -0.115, 1.689), 0.004)], 0.003)
    GW = Grid((-0.09, -0.155, 1.665), (0.09, -0.095, 1.712), 0.0012).apply(BROW)
    VW, FW = grid_mesh(GW, 2)
    del GW
    base = []
    for nm_, V, F, tgt in (("Santa_Beard", VB, FB, 4500), ("Santa_Moustache", VM, FM, 2000), ("Santa_Brows", VW, FW, 800)):
        ob = piece(nm_, V, F, S["hair"], head, HAIR, uv=0, target=tgt)
        fb = Bones().chain([((0, -0.1, 1.75), 0.3), ((0, -0.12, 1.25), 0.3)], "hair", up=(0, -1, 0))
        fur_uvs(ob, fb, 0.05, 5)
        base.append(ob)

    tip = np.array([0, -0.15, 1.31])
    mouth = np.array([0, -0.15, 1.565])
    # beard: flows down to the point; sides comb down and in
    P, N = surf_samples(VB, FB, 4400, g, lambda C: ((C[:, 1] < -0.03) & (C[:, 2] < 1.70) & (np.linalg.norm(C - mouth, axis=1) > 0.024)).astype(float)
                        * (1 + 1.5 * np.clip((1.45 - C[:, 2]) / 0.1, 0, 1)))
    D = nrm(nrm(tip - P) * 0.55 + np.array([0, 0, -1.0]) * 0.45)
    L = np.clip(0.05 + (P[:, 2] - 1.30) * 0.25, 0.04, 0.13) * g.uniform(0.75, 1.2, len(P))
    hair.setdefault("Santa_Head", []).append(
        strands(beard_fld, P, N, D, L, g, seg=8, lift=(0.0006, 0.008), width=0.0026, clump=14, gather=0.8, wave=(0.010, 1.4), gravity=0.6))
    # head hair: sides and back, from under the hat down to the collar
    P, N = surf_samples(VB, FB, 1400, g, lambda C: ((C[:, 1] >= -0.03) & (C[:, 2] < 1.70)).astype(float))
    D = nrm(np.array([0, 0, -1.0]) + np.stack([P[:, 0] * 2, (P[:, 1] - 0.0) * 1.5, np.zeros(len(P))], 1))
    hair["Santa_Head"].append(strands(beard_fld, P, N, D, g.uniform(0.04, 0.07, len(P)), g, seg=7, lift=(0.0006, 0.006),
                                      width=0.0026, clump=10, gather=0.6, wave=(0.004, 1.3), gravity=0.7))
    # moustache: out from under the nose, sweeping down to the sides and curling up at the ends
    P, N = surf_samples(VM, FM, 1000, g)
    sx = np.where(P[:, 0] >= 0, 1.0, -1.0)
    D = nrm(np.stack([sx, -0.25 + 0 * sx, -0.35 + 0.5 * np.clip(np.abs(P[:, 0]) - 0.06, 0, None) / 0.03], 1))
    hair["Santa_Head"].append(strands(must_fld, P, N, D, g.uniform(0.025, 0.045, len(P)), g, seg=6, lift=(0.0005, 0.005),
                                      width=0.0022, clump=8, gather=0.6, wave=(0.002, 1.0), gravity=0.25, hug=0.9))
    # brows: bushy, out and up, the outer wisps drooping over the specs
    P, N = surf_samples(VW, FW, 560, g)
    sx = np.where(P[:, 0] >= 0, 1.0, -1.0)
    D = nrm(np.stack([sx, -0.3 + 0 * sx, 0.35 - 0.6 * np.clip(np.abs(P[:, 0]) - 0.04, 0, None) / 0.03], 1))
    hair["Santa_Head"].append(strands(face_fld, P, N, D, g.uniform(0.014, 0.026, len(P)), g, seg=5, lift=(0.002, 0.007),
                                      width=0.0018, clump=6, gather=0.5, wave=(0.0012, 0.8), gravity=0.4, hug=0.5))

    # hat: velvet tube flopping to his left, compression folds inside the bend; fleece brim, pompom
    U = unit((0, math.sin(math.radians(14)), math.cos(math.radians(14))))
    Bc = np.array((0, -0.004, 1.716))
    path = np.array([tuple(v) for v in bezier([tuple(Bc + U * 0.01), tuple(Bc + U * 0.15), (0.02, 0.10, 1.93), (0.12, 0.16, 1.89), (0.165, 0.17, 1.78)], 24)])
    rs = [0.106 * (1 - i / 24) ** 0.9 + 0.015 for i in range(25)]
    HAT = [(Cone(path[i], path[i + 1], rs[i], rs[i + 1]), 0.02, "union") for i in range(24)]
    HAT.append((Fn(lambda X, Y, Z: -((X - Bc[0]) * U[0] + (Y - Bc[1]) * U[1] + (Z - Bc[2]) * U[2]), (-1, -1, 0), (1, 1, 3)), 0.01, "inter"))
    V, F = sculpt("hat", HAT, (-0.16, -0.15, 1.66), (0.24, 0.24, 2.0), 0.003, 3)
    Nn = vnormals(V, F)
    dd = ((V[:, None, :] - path[None, ::2, :]) ** 2).sum(-1)
    s = np.argmin(dd, 1) * 2 / 24.0
    bend = np.exp(-((s - 0.55) / 0.2) ** 2)
    ph = math.pi * s * 0.55 / 0.028 + 1.8 * np.sin(np.arctan2(V[:, 0] - 0.05, V[:, 1] - 0.1) * 2) + 1.2 * fbm(V * 20, 2, 85)
    V = V + Nn * (0.007 * bend * (np.abs(np.sin(ph)) - 0.64) + 0.004 * fbm(V * 30, 2, 87))[:, None]
    V = taubin(V, F, 1, 0.3, -0.31)
    hat = piece("Santa_Hat", V, F, S["velvet"], head, WHITE, uv=0.22, target=5000)
    br = [(torus(Bc, U, 0.112, 0.034), 0.0, "union")]
    V, F = sculpt("brim", br, (-0.2, -0.17, 1.62), (0.26, 0.26, 1.98), 0.003, 3)
    V = fluff(V, F, 0.007, 45, 61)
    brim = piece("Santa_HatFur", V, F, S["fur"], head, WHITE, uv=0.12, target=2800)
    pc = path[-1] + np.array([0.004, 0.004, -0.03])
    V, F = sculpt("pompom", [(Ell(pc, (0.052, 0.052, 0.050)), 0.0, "union")], pc - 0.08, pc + 0.08, 0.0025, 2)
    V = fluff(V, F, 0.006, 50, 62)
    pom = piece("Santa_Pompom", V, F, S["fur"], head, WHITE, uv=0.12, target=900)
    set_cols(lids, np.tile(lids_col, (len(lids.data.vertices), 1)))
    parts["Santa_Head"] = [face, lids, eye, specs, *base, hat, brim, pom]

    log("santa AO")
    allp = [o for v in parts.values() for o in v if o is not eye]
    bake_ao(allp, dist=0.08, rays=18, strength=0.8)

    log("santa shell fur")
    PILE = [mat(f"Santa_FurPile{k}", tex_pile(k), None, rough=0.95, sheen=0.4) for k in range(3)]
    for m in PILE:
        nt = m.node_tree
        tx = next(n for n in nt.nodes if n.type == 'TEX_IMAGE')
        rd = nt.nodes.new("ShaderNodeMath"); rd.operation = 'ROUND'
        nt.links.new(tx.outputs["Alpha"], rd.inputs[0])
        nt.links.new(rd.outputs[0], nt.nodes["Principled BSDF"].inputs["Alpha"])
    for nm, obs in parts.items():
        for ob in [o for o in obs if o.data.materials[0] == S["fur"]]:
            Nw = world_normals(ob)
            for k, m in enumerate(PILE):
                me = ob.data.copy()
                co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", co)
                me.vertices.foreach_set("co", (co.reshape(-1, 3) + Nw * 0.0017 * (k + 1)).ravel())
                me.materials[0] = m
                ca = me.color_attributes["Col"]
                c = np.empty(len(ca.data) * 4, np.float32); ca.data.foreach_get("color", c)
                c = c.reshape(-1, 4); c[:, :3] = np.clip(c[:, :3] * (1.08 + 0.06 * k), 0, 1)
                ca.data.foreach_set("color", c.ravel())
                obs.append(add(ob.name + f"_Pile{k}", me, ob.matrix_basis.copy(), ob.parent))

    log("santa hair strands")
    for nm, Rs in hair.items():   # own objects (no vertex colours), children of the node
        for i, R in enumerate(Rs):
            ribbon_ob(f"{nm}_Strands{i}", R, S["strands"], nodes[nm])
    for nm, obs in parts.items():
        tgt = obs[0]
        join_into(tgt, obs[1:])
        tgt.name = nm + "_Mesh"
    nodes["Santa_Head"].scale = (1.13, 1.13, 1.13)   # cartoon proportions: a bigger, friendlier head
    root["anim"] = ("knock: ArmR forward/up + ForearmR taps; wave: ArmR out/up, ForearmR sways; "
                    "head: nod X / tilt Z; walk: legs swing X; fade: material opacity")
    return root


# =========================================================================== SLEIGH SILHOUETTE (finale sky)
# blender -b --factory-startup -P tree/build_props.py -- --only sleigh  ->  site/public/textures/sleigh_sheet.png
# Santa's sleigh and nine reindeer (four pairs + the lead) in a flying gallop, sculpted as SDFs and rendered side-on
# as flat black silhouettes: 8 frames of the gallop stacked top to bottom (1024x256 each, alpha = coverage).
def build_sleigh_sheet(frames=8):
    log("sleigh silhouette")
    blk = bpy.data.materials.new("Silhouette")
    col = bpy.data.collections.new("Sleigh"); scene.collection.children.link(col)

    def ob_from(name, prims, lo, hi, h=0.014):
        G = Grid(lo, hi, h).apply(prims)
        V, F = sdf_mesh(G)
        V = taubin(V, F, 2)
        me = bpy.data.meshes.new(name)
        me.from_pydata([tuple(v) for v in V], [], [tuple(int(i) for i in f) for f in F])
        me.materials.append(blk)
        o = bpy.data.objects.new(name, me); col.objects.link(o)
        return o

    def deer(x0, z0, y0, ph, lead=False):
        c = np.array([x0, y0, z0])
        P = lambda q: c + np.array(q, np.float64)
        pr = [(Ell(P((0, 0, 1.0)), (0.52, 0.2, 0.24), np.array(Matrix.Rotation(0.08, 3, 'Y'))), 0.0, "union"),
              (Ell(P((-0.36, 0, 1.03)), (0.25, 0.19, 0.29)), 0.12, "union"),
              (Ell(P((0.36, 0, 1.06)), (0.24, 0.19, 0.25)), 0.12, "union"),
              (Cone(P((-0.42, 0, 1.12)), P((-0.70, 0, 1.46)), 0.14, 0.085), 0.08, "union"),
              (Ell(P((-0.81, 0, 1.53)), (0.15, 0.085, 0.095), np.array(Matrix.Rotation(-0.35, 3, 'Y'))), 0.05, "union"),
              (Ell(P((-0.96, 0, 1.47)), (0.085, 0.06, 0.065)), 0.04, "union"),
              (Ell(P((0.6, 0, 1.18)), (0.07, 0.05, 0.045), np.array(Matrix.Rotation(-0.6, 3, 'Y'))), 0.03, "union")]
        for sy in (-1, 1):
            pr.append((Cone(P((-0.74, 0.05 * sy, 1.6)), P((-0.64, 0.12 * sy, 1.67)), 0.032, 0.01), 0.02, "union"))
            beam = [P(q) for q in ((-0.77, 0.04 * sy, 1.61), (-0.74, 0.10 * sy, 1.82), (-0.6, 0.15 * sy, 1.98), (-0.44, 0.13 * sy, 2.06))]
            for i in range(3):
                pr.append((Cone(beam[i], beam[i + 1], 0.024 - i * 0.004, 0.02 - i * 0.004), 0.01, "union"))
            for a, tip in ((0, (-0.9, 0.06, 1.76)), (1, (-0.82, 0.12, 1.98)), (2, (-0.66, 0.14, 2.16)), (2, (-0.5, 0.15, 2.2))):
                b = (beam[a] + beam[a + 1]) / 2
                pr.append((Cone(b, P((tip[0], tip[1] * sy, tip[2])), 0.014, 0.006), 0.008, "union"))
        # legs: flying gallop. fore legs fold under the chest, hind legs stretch back; phase ph per deer
        for sy, off in ((-1, 0.0), (1, 0.35)):
            f = ph + off
            for hip, L1, L2, base, amp, knee in (((-0.36, 0.1, 0.92), 0.4, 0.38, 0.75, 0.45, -1.5), ((0.38, 0.1, 0.95), 0.42, 0.42, -0.55, 0.4, 0.9)):
                a1 = base + amp * math.sin(f)
                a2 = a1 + knee * (0.55 + 0.45 * math.sin(f + 1.2))
                h0 = P((hip[0], hip[1] * sy, hip[2]))
                k = h0 + np.array([-math.sin(a1) * L1, 0, -math.cos(a1) * L1])
                e = k + np.array([-math.sin(a2) * L2, 0, -math.cos(a2) * L2])
                pr += [(Cone(h0, k, 0.07, 0.04), 0.05, "union"), (Cone(k, e, 0.035, 0.022), 0.02, "union"),
                       (Ell(e, (0.035, 0.03, 0.03)), 0.015, "union")]
        return ob_from("Deer", pr, c + np.array([-1.3, -0.5, -0.1]), c + np.array([1.2, 0.5, 2.4]))

    def profile(pts, half):
        """A closed 2D outline in XZ (corners rounded by Chaikin), extruded +-half in Y."""
        P = np.array(pts, np.float64)
        for _ in range(4):
            Q = np.roll(P, -1, 0)
            P = np.stack([0.75 * P + 0.25 * Q, 0.25 * P + 0.75 * Q], 1).reshape(-1, 2)
        A, E = P, np.roll(P, -1, 0) - P

        def f(X, Y, Z):
            x, z = X[:, :1, :, None], Z[:, :1, :, None]
            wx, wz = x - A[:, 0], z - A[:, 1]
            t = np.clip((wx * E[:, 0] + wz * E[:, 1]) / (E ** 2).sum(1), 0, 1)
            d = np.sqrt(((wx - E[:, 0] * t) ** 2 + (wz - E[:, 1] * t) ** 2).min(-1))
            c1, c2 = z >= A[:, 1], z < A[:, 1] + E[:, 1]
            c3 = E[:, 0] * wz > E[:, 1] * wx
            inside = (((c1 & c2 & c3) | (~c1 & ~c2 & ~c3)).sum(-1) % 2) == 1
            return np.maximum(np.where(inside, -d, d), np.abs(Y) - half)
        return Fn(f, (P[:, 0].min() - 0.05, -half - 0.05, P[:, 1].min() - 0.05), (P[:, 0].max() + 0.05, half + 0.05, P[:, 1].max() + 0.05))

    def sleigh_static():
        """Sleigh (swooping body, scroll curls, runners), seated Santa (rein hand forward, beard, hat streaming
        back) and an open sack of presents. Faces -X (the team pulls to the left)."""
        pr = []
        for sy in (-0.34, 0.34):
            path = [Vector(v) for v in bezier([(2.2, sy, 0.1), (1.0, sy, 0.0), (-0.3, sy, 0.0), (-0.75, sy, 0.25), (-0.55, sy, 0.65), (-0.33, sy, 0.47)], 34)]
            pr += [(Cone(np.array(path[i]), np.array(path[i + 1]), 0.026), 0.0, "union") for i in range(34)]
            for x in (0.1, 0.95, 1.8):
                pr.append((Cone((x, sy, 0.03), (x + 0.05, sy, 0.42), 0.024), 0.01, "union"))
        body = [(0.05, 0.40), (-0.10, 0.55), (-0.22, 0.78), (-0.32, 0.99), (-0.12, 0.99), (0.10, 0.86), (0.45, 0.81),
                (0.85, 0.89), (1.10, 1.08), (1.20, 1.32), (1.32, 1.24), (1.42, 1.02), (1.70, 0.99), (1.92, 1.18),
                (2.02, 1.38), (2.08, 1.10), (2.00, 0.62), (1.86, 0.40)]
        pr += [(profile(body, 0.40), 0.0, "union"),
               (torus((-0.36, 0, 1.06), (0, 1, 0), 0.085, 0.034), 0.02, "union"),                      # scroll curls
               (torus((2.05, 0, 1.43), (0, 1, 0), 0.075, 0.036), 0.02, "union")]
        S = []   # Santa, sitting back against the seat
        S += [(Ell((1.04, 0, 0.98), (0.26, 0.25, 0.20)), 0.0, "union"),                                  # seat
              (Ell((0.82, 0, 1.12), (0.30, 0.27, 0.28)), 0.08, "union"),                                 # round belly
              (Ell((0.97, 0, 1.40), (0.20, 0.22, 0.21)), 0.10, "union"),                                 # chest
              (Cone((1.0, 0, 1.0), (0.60, 0, 1.03), 0.13, 0.115), 0.06, "union"),                        # thighs -> knees
              (Cone((0.60, 0, 1.0), (0.52, 0, 0.74), 0.09, 0.08), 0.03, "union"),
              (Ell((0.89, 0, 1.71), (0.115, 0.11, 0.125)), 0.05, "union"),                               # head
              (Ell((0.772, 0, 1.705), (0.036, 0.03, 0.03)), 0.015, "union")]                             # nose
        S += chain([((0.85, 0, 1.66), 0.10), ((0.75, 0, 1.55), 0.085), ((0.67, 0, 1.45), 0.055), ((0.61, 0, 1.37), 0.02)], 0.03)  # beard
        S += [(Ell((0.725, 0, 1.51), (0.05, 0.08, 0.045)), 0.03, "union"), (Ell((0.665, 0, 1.43), (0.035, 0.06, 0.035)), 0.025, "union"),
              (Ell((0.79, 0, 1.655), (0.05, 0.10, 0.03)), 0.02, "union")]                                # moustache
        hp = np.array([tuple(v) for v in bezier([(0.90, 0, 1.83), (0.97, 0, 2.06), (1.12, 0, 2.06), (1.13, 0, 1.80)], 12)])
        hr = [0.118 * (1 - i / 12) ** 0.85 + 0.025 for i in range(13)]
        S += [(Cone(hp[i], hp[i + 1], hr[i], hr[i + 1]), 0.02, "union") for i in range(12)]           # hat, streaming back
        S += [(Cone((0.775, 0, 1.79), (1.01, 0, 1.83), 0.05), 0.02, "union"),                           # fur brim
              (Ell(hp[-1] + np.array([0.0, 0, -0.035]), (0.058, 0.058, 0.058)), 0.01, "union")]        # pompom
        Sh, E2, H2 = np.array((0.92, 0, 1.47)), np.array((0.80, 0, 1.24)), np.array((0.52, 0, 1.31))     # reins arm
        S += [(Cone(Sh, E2, 0.08, 0.07), 0.04, "union"), (Cone(E2, H2, 0.07, 0.058), 0.03, "union"),
              (Cone(H2 + np.array([0.035, 0, 0]), H2 + np.array([0.005, 0, 0]), 0.066), 0.01, "union"),   # cuff
              (Ell(H2 + np.array([-0.04, 0, 0.0]), (0.06, 0.045, 0.05)), 0.02, "union")]                 # mitten
        # the sack, open, presents poking out; a candy cane hooked on the rim
        dx = 0.08
        S += [(Ell((1.60 + dx, 0, 1.30), (0.30, 0.32, 0.36)), 0.0, "union"),
              (Ell((1.47 + dx, 0, 1.53), (0.14, 0.2, 0.14)), 0.08, "union"), (Ell((1.74 + dx, 0, 1.52), (0.14, 0.2, 0.15)), 0.08, "union"),
              (RBox((1.52 + dx, 0, 1.74), (0.085, 0.08, 0.075), 0.012, np.array(Matrix.Rotation(0.3, 3, 'Y'))), 0.03, "union"),
              (RBox((1.77 + dx, 0, 1.70), (0.06, 0.07, 0.10), 0.01, np.array(Matrix.Rotation(-0.35, 3, 'Y'))), 0.03, "union"),
              (torus((1.50 + dx, 0, 1.85), (1, 0, 0.3), 0.03, 0.011), 0.0, "union"), (torus((1.55 + dx, 0, 1.85), (1, 0, -0.3), 0.03, 0.011), 0.0, "union"),
              (Cone((1.65 + dx, 0, 1.62), (1.65 + dx, 0, 1.98), 0.018), 0.01, "union")]
        cane = [np.array(v) + np.array((dx, 0, 0)) for v in bezier([(1.65, 0, 1.98), (1.65, 0, 2.07), (1.73, 0, 2.07), (1.73, 0, 2.00)], 6)]
        S += [(Cone(cane[i], cane[i + 1], 0.018), 0.0, "union") for i in range(6)]
        return ob_from("Sleigh", pr + S, (-0.9, -0.6, -0.1), (2.3, 0.6, 2.2), 0.012)

    def wave_arm(ph):
        """Santa's far arm, raised and waving (swings with the gallop frame)."""
        S0 = np.array((1.03, 0, 1.55))
        E = S0 + 0.29 * unit((0.80, 0, 0.62))      # up and back, clear of the hat
        w = 0.16 + 0.26 * math.sin(ph)
        d = np.array((math.sin(w), 0, math.cos(w)))
        H = E + 0.23 * d
        side = np.array((-d[2], 0, d[0]))       # forward of the hand (toward -x when upright)
        pr = [(Ell(S0, (0.09, 0.09, 0.09)), 0.0, "union"), (Cone(S0, E, 0.078, 0.068), 0.04, "union"),
              (Cone(E, H, 0.066, 0.056), 0.03, "union"), (Cone(H - d * 0.02, H + d * 0.012, 0.066), 0.01, "union"),
              (Ell(H + d * 0.07, (0.048, 0.045, 0.07), np.array(Matrix.Rotation(-w, 3, 'Y'))), 0.02, "union"),
              (Cone(H + d * 0.05 - side * 0.035, H + d * 0.085 - side * 0.07, 0.02, 0.016), 0.012, "union")]   # thumb
        return ob_from("WaveArm", pr, (0.8, -0.3, 1.3), (1.7, 0.3, 2.4), 0.010)

    sl = sleigh_static()
    ranks = [(-1.55 - 1.72 * r, 0.14 * r) for r in range(4)]
    cam_d = bpy.data.cameras.new("Cam"); cam_d.type = 'ORTHO'
    cam = bpy.data.objects.new("Cam", cam_d); col.objects.link(cam); scene.camera = cam
    cam.rotation_euler = (math.pi / 2, 0, 0)
    scene.render.engine = 'BLENDER_WORKBENCH'
    sh = scene.display.shading
    sh.light = 'FLAT'; sh.color_type = 'SINGLE'; sh.single_color = (0, 0, 0)
    scene.render.film_transparent = True
    scene.view_settings.view_transform = 'Standard'
    scene.render.resolution_x, scene.render.resolution_y = 1024, 256
    scene.render.image_settings.file_format = 'PNG'; scene.render.image_settings.color_mode = 'RGBA'
    sheet = np.zeros((256 * frames, 1024, 4), np.float32)
    nose = None
    for fi in range(frames):
        ph = 2 * math.pi * fi / frames
        objs = []
        for r, (x, z) in enumerate(ranks):
            for sy, dx in ((-0.45, 0.0), (0.45, 0.16)):
                objs.append(deer(x + dx, z, sy, ph + r * 0.9 + (0.5 if sy > 0 else 0)))
        lx, lz = -1.55 - 1.72 * 4, 0.14 * 4
        objs.append(deer(lx, lz, 0.0, ph + 3.9))
        # traces: sleigh front -> each rank -> the lead, at chest height
        pts = [(-0.35, 0, 0.75)] + [(x - 0.35, 0, z + 1.0) for x, z in ranks] + [(lx - 0.35, 0, lz + 1.05)]
        tr = [(Cone(pts[i], (pts[i + 1][0] + 0.6, 0, pts[i + 1][2] + 0.02), 0.018), 0.0, "union") for i in range(len(pts) - 1)]
        tr.append((Cone((0.55, -0.2, 1.33), (ranks[0][0] - 0.75, 0, ranks[0][1] + 1.48), 0.012), 0.0, "union"))   # reins
        objs.append(wave_arm(ph))
        objs.append(ob_from("Traces", tr, (lx - 1, -0.3, -0.2), (0.7, 0.3, 2.2), 0.012))
        if fi == 0:
            lo = np.min([np.array(o.bound_box).min(0) for o in objs + [sl]], 0)
            hi = np.max([np.array(o.bound_box).max(0) for o in objs + [sl]], 0)
            cx, cz = (lo[0] + hi[0]) / 2, (lo[2] + hi[2]) / 2
            cam_d.ortho_scale = max(hi[0] - lo[0], (hi[2] - lo[2]) * 4) * 1.03
            cam.location = (cx, -20, cz)
            s_ = cam_d.ortho_scale
            nx, nz = lx - 1.04, lz + 1.47   # the lead's nose tip
            nose = (0.5 + (nx - cx) / s_, 0.5 - (nz - cz) / (s_ / 4))
        out = os.path.join(TEX, f"sleigh_{fi}.png")
        scene.render.filepath = out
        bpy.ops.render.render(write_still=True)
        img = bpy.data.images.load(out)
        px = np.array(img.pixels[:], np.float32).reshape(256, 1024, 4)[::-1]
        sheet[fi * 256:(fi + 1) * 256] = px
        bpy.data.images.remove(img)
        for o in objs:
            bpy.data.objects.remove(o)
        log(f"  frame {fi}")
    rgba = np.zeros_like(sheet); rgba[..., 3] = np.clip(sheet[..., 3], 0, 1)
    dst = os.path.join(ROOT, "site", "public", "textures"); os.makedirs(dst, exist_ok=True)
    im = bpy.data.images.new("SleighSheet", 1024, 256 * frames, alpha=True)
    im.pixels.foreach_set(rgba[::-1].ravel())
    im.filepath_raw = os.path.join(dst, "sleigh_sheet.png"); im.file_format = 'PNG'
    im.save()
    log("sleigh sheet done; nose uv", nose)


# =========================================================================== main
STATS = {}
if ONLY in ("all", "chair"):
    chair, chair_wood, chair_pillow = build_chair()
    cush = bpy.data.objects["Chair_Cushion"]
    blanket = drape_blanket(chair, [chair_wood, cush, chair_pillow])
    log("chair AO")
    parts = [o for o in COL.all_objects if o.type == 'MESH' and o.parent == chair]
    bake_ao(parts, dist=0.10, rays=24, strength=0.8)
if ONLY in ("all", "dog"):
    build_dog()  # noqa: F821  (defined above)
if ONLY == "santa":
    build_santa()
if ONLY == "sleigh":
    build_sleigh_sheet()
    sys.exit(0)

tris = {}
for ob in COL.all_objects:
    if ob.type == 'MESH':
        tris[ob.name] = sum(len(p.vertices) - 2 for p in ob.data.polygons)
log("tris", sum(tris.values()), tris)

bpy.context.preferences.filepaths.save_version = 0
blend = os.path.join(ROOT, "dist", "ikons_santa.blend" if ONLY == "santa" else "ikons_props.blend")
bpy.ops.wm.save_as_mainfile(filepath=blend, compress=True)
if not NOEXPORT:
    log("export")
    bpy.ops.object.select_all(action='DESELECT')
    for ob in COL.all_objects:
        ob.select_set(True)
    glb = os.path.join(OUT, "santa.glb" if ONLY == "santa" else "props.glb")
    bpy.ops.export_scene.gltf(filepath=glb, export_format='GLB', use_selection=True, export_yup=True,
                              export_apply=True, export_vertex_color='ACTIVE', export_extras=True,
                              export_image_format='WEBP', export_image_quality=82, export_cameras=False,
                              export_lights=False, export_meshopt_compression_enable=ONLY == "santa")
    log("glb", os.path.getsize(glb) / 1e6, "MB")
bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(filepath=blend, compress=True)
log("PROPS DONE tris=", sum(tris.values()))
