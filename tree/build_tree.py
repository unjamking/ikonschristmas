"""IKONS Christmas 2026 — procedural Christmas tree build.

Run:  blender -b --factory-startup -P tree/build_tree.py
Out:  dist/ikons_christmas_tree.blend   (master, editable, render rigs + cameras)
      dist/ikons_christmas_tree.glb     (web asset, EXT_mesh_gpu_instancing)
      dist/ikons_wish_ornaments.glb     (wish ornament library: 18 shape x material variants)
      dist/ikons_tree_ornament_positions.json
      dist/build_stats.json

Units: metres. Blender is Z-up; the glTF/JSON outputs are Y-up (x, z, -y).
Everything is seeded: same SEED -> identical tree.
"""
import bpy, bmesh, math, random, json, os, time
import numpy as np
from mathutils import Vector, Matrix, Quaternion, kdtree, noise

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# IKONS_BARE=1: website build. No curated baubles (every ornament is a visitor's wish), writes
# only the web files into site/public/models.
BARE = os.environ.get("IKONS_BARE") == "1"
OUT = os.path.join(ROOT, "site", "public", "models") if BARE else os.path.join(ROOT, "dist")
TEX = os.path.join(ROOT, "dist", "textures")  # source PNGs; the GLBs embed WebP copies
os.makedirs(TEX, exist_ok=True)

SEED = 2026
H = 2.55          # leader tip (m)
Z0 = 0.36         # lowest whorl
R_BASE = 0.94     # foliage radius at lowest whorl
TRUNK_R = 0.058
R0 = 0.035        # reference ornament radius; ornament meshes are modelled at this size

rng = random.Random(SEED)
UP = Vector((0, 0, 1))
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def lerp(a, b, t):
    return a + (b - a) * t


def env_r(z):
    """Silhouette: foliage radius at height z."""
    t = min(max((z - Z0) / (H - Z0), 0.0), 1.0)
    return R_BASE * (1 - t) ** 0.9


def trunk_r(z):
    return 0.007 + (TRUNK_R - 0.007) * max(0.0, 1 - z / H) ** 1.15 + 0.03 * math.exp(-max(z, 0) / 0.06)


# --------------------------------------------------------------------------- scene
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.unit_settings.system = 'METRIC'


def new_coll(name, parent=None):
    c = bpy.data.collections.new(name)
    (parent or scene.collection).children.link(c)
    return c


C_TREE = new_coll("IKONS_Tree")
C_STUDIO = new_coll("Rig_Studio")
C_CINE = new_coll("Rig_Cinematic")
C_CAMS = new_coll("Cameras")


def add_obj(name, data, coll, parent=None, matrix=None):
    ob = bpy.data.objects.new(name, data)
    coll.objects.link(ob)
    if parent:
        ob.parent = parent
    if matrix is not None:
        ob.matrix_basis = matrix
    return ob


TREE = add_obj("IKONS_ChristmasTree", None, C_TREE)
TREE["ikons_asset"] = "christmas_tree_2026"
TREE["ornament_slots"] = "ikons_tree_ornament_positions.json"


def make_mesh(name, verts, faces, face_uvs=None, colors=None, smooth=True, recalc=False):
    """verts: list of xyz; faces: index tuples; face_uvs: per-face list of uv per corner;
    colors: per-vertex linear RGB(A)."""
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], [tuple(f) for f in faces])
    if face_uvs is not None:
        uvl = me.uv_layers.new(name="UVMap")
        flat = [c for fu in face_uvs for uv in fu for c in uv]
        uvl.data.foreach_set("uv", flat)
    if colors is not None:
        ca = me.color_attributes.new("Col", 'FLOAT_COLOR', 'POINT')
        arr = np.ones((len(colors), 4), np.float32)
        arr[:, :3] = np.asarray([tuple(c)[:3] for c in colors], np.float32)
        ca.data.foreach_set("color", arr.ravel())
    me.polygons.foreach_set("use_smooth", [smooth] * len(me.polygons))
    if recalc:
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(me)
        bm.free()
    me.validate()
    me.update()
    return me


# --------------------------------------------------------------------------- materials
def principled(name, **kw):
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    for k, v in kw.items():
        bsdf.inputs[k].default_value = v
    return m, nt, bsdf


def tex_node(nt, img, noncolor=False):
    n = nt.nodes.new("ShaderNodeTexImage")
    n.image = img
    if noncolor:
        img.colorspace_settings.name = 'Non-Color'
    return n


def mat_vcol(name, rough, **kw):
    m, nt, bsdf = principled(name, Roughness=rough, **kw)
    vc = nt.nodes.new("ShaderNodeVertexColor")
    vc.layer_name = "Col"
    nt.links.new(vc.outputs["Color"], bsdf.inputs["Base Color"])
    return m


def save_png(name, arr, noncolor=False):
    """arr: HxWx3 float in display (sRGB) space for colour, raw for data."""
    h, w, _ = arr.shape
    img = bpy.data.images.new(name, w, h, alpha=False)
    px = np.ones((h, w, 4), np.float32)
    px[:, :, :3] = np.clip(arr, 0, 1)
    img.pixels.foreach_set(px.ravel())
    img.filepath_raw = os.path.join(TEX, name + ".png")
    img.file_format = 'PNG'
    img.save()
    if noncolor:
        img.colorspace_settings.name = 'Non-Color'
    return img


def fft_noise(n, beta, sx, sy, seed):
    """Tileable fractal noise, anisotropic (sx, sy frequency weights)."""
    g = np.random.default_rng(seed)
    F = np.fft.fft2(g.standard_normal((n, n)))
    fx = np.fft.fftfreq(n)[None, :] * sx
    fy = np.fft.fftfreq(n)[:, None] * sy
    k = np.sqrt(fx ** 2 + fy ** 2)
    k[0, 0] = 1
    out = np.real(np.fft.ifft2(F / k ** beta))
    out -= out.min()
    return out / out.max()


def make_bark_textures(n=512):
    # v (rows) runs along the branch; ridges are long in v, narrow in u.
    ridges = fft_noise(n, 1.3, 1.0, 6.0, SEED)
    fine = fft_noise(n, 0.9, 1.0, 1.0, SEED + 1)
    cracks = np.clip((ridges - 0.42) * 5.0, 0, 1)
    hgt = 0.75 * cracks + 0.25 * fine
    lin_dark = np.array([0.018, 0.012, 0.008])
    lin_lite = np.array([0.105, 0.075, 0.052])
    lin = lin_dark + (lin_lite - lin_dark) * hgt[..., None] ** 1.2
    lin *= (0.85 + 0.3 * fine)[..., None]
    srgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(lin, 1 / 2.4) - 0.055)
    alb = save_png("bark_albedo", srgb)
    gy, gx = np.gradient(hgt)  # wraps fine enough; edges blended by tileable source
    s = 6.0
    nx, ny = -gx * s, gy * s
    nz = np.ones_like(nx)
    ln = np.sqrt(nx ** 2 + ny ** 2 + nz ** 2)
    nrm = np.stack([nx / ln, ny / ln, nz / ln], -1) * 0.5 + 0.5
    nmap = save_png("bark_normal", nrm, noncolor=True)
    return alb, nmap


log("textures")
BARK_ALB, BARK_NRM = make_bark_textures()


def mat_bark():
    m, nt, bsdf = principled("Bark", Roughness=0.88)
    a = tex_node(nt, BARK_ALB)
    nimg = tex_node(nt, BARK_NRM, noncolor=True)
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nm.inputs["Strength"].default_value = 1.0
    nt.links.new(a.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(nimg.outputs["Color"], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    return m


M = {}
M["bark"] = mat_bark()
M["needles"] = mat_vcol("Needles", 0.52, **{"Specular IOR Level": 0.45, "Subsurface Weight": 0.0})
M["needles"].use_backface_culling = False
M["gold"] = principled("Gold_Polished", **{"Base Color": (0.93, 0.66, 0.30, 1), "Metallic": 1.0, "Roughness": 0.13})[0]
M["champagne"] = principled("Champagne_Satin", **{"Base Color": (0.86, 0.72, 0.52, 1), "Metallic": 1.0, "Roughness": 0.26})[0]
M["red"] = principled("RedGlass_Lacquer", **{"Base Color": (0.30, 0.008, 0.014, 1), "Metallic": 0.75, "Roughness": 0.16,
                                            "Coat Weight": 1.0, "Coat Roughness": 0.03})[0]
M["red_satin"] = principled("Red_Satin", **{"Base Color": (0.22, 0.006, 0.012, 1), "Metallic": 0.0, "Roughness": 0.38,
                                           "Coat Weight": 0.6, "Coat Roughness": 0.12})[0]
M["green"] = principled("Green_Lacquer", **{"Base Color": (0.010, 0.050, 0.026, 1), "Metallic": 0.55, "Roughness": 0.28,
                                           "Coat Weight": 1.0, "Coat Roughness": 0.05})[0]
M["cap"] = principled("Cap_BrushedGold", **{"Base Color": (0.80, 0.62, 0.36, 1), "Metallic": 1.0, "Roughness": 0.32})[0]
M["wish"] = principled("Wish_Pearl", **{"Base Color": (0.80, 0.78, 0.74, 1), "Metallic": 0.15, "Roughness": 0.22,
                                       "Coat Weight": 1.0, "Coat Roughness": 0.04})[0]
M["bulb_warm"] = principled("Bulb_WarmWhite", **{"Base Color": (1, 0.85, 0.6, 1), "Roughness": 0.3,
                                                "Emission Color": (1.0, 0.70, 0.40, 1), "Emission Strength": 55.0})[0]
M["bulb_gold"] = principled("Bulb_Gold", **{"Base Color": (1, 0.7, 0.35, 1), "Roughness": 0.3,
                                           "Emission Color": (1.0, 0.50, 0.16, 1), "Emission Strength": 46.0})[0]
M["wire"] = principled("Wire_DarkGreen", **{"Base Color": (0.008, 0.02, 0.01, 1), "Roughness": 0.45})[0]
M["velvet"] = principled("Velvet_Burgundy", **{"Base Color": (0.05, 0.002, 0.005, 1), "Roughness": 0.58,
                                              "Specular IOR Level": 0.3,
                                              "Sheen Weight": 0.15, "Sheen Roughness": 0.35,
                                              "Sheen Tint": (0.45, 0.08, 0.1, 1)})[0]
for k in ("bulb_warm", "bulb_gold"):
    M[k].use_backface_culling = False


def with_mat(me, mat):
    me.materials.append(mat)
    return me


# --------------------------------------------------------------------------- geometry helpers
def frames(points):
    n = len(points)
    T = [(points[min(i + 1, n - 1)] - points[max(i - 1, 0)]).normalized() for i in range(n)]
    ref = UP if abs(T[0].z) < 0.9 else Vector((1, 0, 0))
    N = (ref - T[0] * ref.dot(T[0])).normalized()
    out = []
    for i in range(n):
        N = (N - T[i] * N.dot(T[i])).normalized()
        out.append((T[i], N, T[i].cross(N)))
    return out


def tube(points, radii, sides, v_scale=4.0, base=0, out=None, rfunc=None):
    """Closed-ring tube with shared seam vertices (smooth normals) and per-corner UVs."""
    verts, faces, fuv = out if out else ([], [], [])
    start = len(verts)
    L = 0.0
    vs = []
    for i, (T, N, B) in enumerate(frames(points)):
        if i:
            L += (points[i] - points[i - 1]).length
        vs.append(L * v_scale)
        for k in range(sides):
            a = 2 * math.pi * k / sides
            r = radii[i] * (rfunc(points[i], a) if rfunc else 1.0)
            verts.append(points[i] + (N * math.cos(a) + B * math.sin(a)) * r)
    for i in range(len(points) - 1):
        for k in range(sides):
            k2 = (k + 1) % sides
            a, b = start + i * sides + k, start + i * sides + k2
            c, d = b + sides, a + sides
            faces.append((a, b, c, d))
            u0, u1 = k / sides, (k + 1) / sides
            fuv.append(((u0, vs[i]), (u1, vs[i]), (u1, vs[i + 1]), (u0, vs[i + 1])))
    return verts, faces, fuv


def lathe(profile, seg):
    """profile: [(r, z)] top->bottom around Z. r==0 makes a pole."""
    verts, faces, rings = [], [], []
    for r, z in profile:
        if r < 1e-7:
            rings.append([len(verts)])
            verts.append((0, 0, z))
        else:
            rings.append(list(range(len(verts), len(verts) + seg)))
            verts += [(r * math.cos(2 * math.pi * k / seg), r * math.sin(2 * math.pi * k / seg), z) for k in range(seg)]
    for A, B in zip(rings, rings[1:]):
        for k in range(seg):
            k2 = (k + 1) % seg
            if len(A) == 1:
                faces.append((A[0], B[k], B[k2]))
            elif len(B) == 1:
                faces.append((A[k], B[0], A[k2]))
            else:
                faces.append((A[k], B[k], B[k2], A[k2]))
    return verts, faces


class Poly:
    """Polyline with arc-length sampling."""

    def __init__(self, pts):
        self.p = pts
        self.c = [0.0]
        for a, b in zip(pts, pts[1:]):
            self.c.append(self.c[-1] + (b - a).length)
        self.L = self.c[-1]

    def at(self, s):
        d = min(max(s, 0.0), 1.0) * self.L
        for i in range(1, len(self.c)):
            if self.c[i] >= d or i == len(self.c) - 1:
                seg = max(self.c[i] - self.c[i - 1], 1e-9)
                t = min(max((d - self.c[i - 1]) / seg, 0), 1)
                a, b = self.p[i - 1], self.p[i]
                return a.lerp(b, t), (b - a).normalized()


# --------------------------------------------------------------------------- skeleton
log("skeleton")
primaries = []


def make_primary(zb, az, scale):
    t = (zb - Z0) / (H - Z0)
    elev = math.radians(lerp(8, 46, t ** 1.25) + rng.uniform(-7, 7))
    droop = lerp(0.30, 0.05, t) * rng.uniform(0.7, 1.3)
    upturn = lerp(0.15, 0.03, t)
    drift = rng.uniform(-0.2, 0.2)
    f = rng.uniform(0.86, 1.05) * scale
    L = env_r(zb) * f
    for _ in range(5):
        tip_h = L * (math.sin(elev) - droop + upturn)
        tip_rad = L * math.cos(elev) * 0.97 + trunk_r(zb)
        L *= (env_r(zb + tip_h) * f) / max(tip_rad, 1e-3)
    L = max(L, 0.07)
    nseg = max(5, int(L / 0.05))
    ph = rng.random() * 10
    pts = []
    for i in range(nseg + 1):
        s = i / nseg
        rad = trunk_r(zb) * 0.5 + L * s * math.cos(elev) * (1 - 0.03 * s)
        h = L * (s * math.sin(elev) - droop * s * s + upturn * s ** 3) + 0.02 * L * noise.noise(Vector((s * 3, ph, 0)))
        a = az + drift * s * s + 0.05 * noise.noise(Vector((ph, s * 4, 1)))
        pts.append(Vector((rad * math.cos(a), rad * math.sin(a), zb + h)))
    rb = 0.005 + 0.018 * min(1.0, L / 0.85)
    radii = [rb * (1 - i / nseg) ** 0.85 + 0.0016 for i in range(nseg + 1)]
    primaries.append(dict(poly=Poly(pts), radii=radii, L=L, z=zb, t=t))


z = Z0
whorls = []
while z < H - 0.16:
    whorls.append(z)
    t = (z - Z0) / (H - Z0)
    z += lerp(0.20, 0.105, t) * rng.uniform(0.85, 1.15)
for i, zw in enumerate(whorls):
    t = (zw - Z0) / (H - Z0)
    n = max(3, round(lerp(7, 4, t)) + rng.choice((-1, 0, 0, 1)))
    a0 = rng.random() * 2 * math.pi
    wf = rng.uniform(0.94, 1.04)
    for k in range(n):
        make_primary(zw, a0 + 2 * math.pi * (k + rng.uniform(-0.22, 0.22)) / n, wf)
    if i + 1 < len(whorls):  # inter-whorl branches fill the gaps between layers
        for _ in range(rng.randint(3, 5)):
            make_primary(lerp(zw, whorls[i + 1], rng.uniform(0.3, 0.75)), rng.random() * 2 * math.pi,
                         rng.uniform(0.55, 0.8))
log(f"  {len(whorls)} whorls, {len(primaries)} primaries")

twigs = []  # foliage-bearing polylines: dict(poly, tube(bool), radius)


def grow(origin, d, length, parent_dir, droop, nseg=4):
    pts = [origin.copy()]
    p, dd = origin.copy(), d.normalized()
    for i in range(nseg):
        s = (i + 1) / nseg
        dd = (dd.lerp(parent_dir, 0.12) - UP * droop * s).normalized()
        p = p + dd * (length / nseg)
        pts.append(p.copy())
    return Poly(pts)


for pr in primaries:
    poly, L = pr["poly"], pr["L"]
    s = rng.uniform(0.10, 0.16)
    side = rng.choice((-1, 1))
    while s < 0.94:
        p, d = poly.at(s)
        sv = d.cross(UP)
        sv = sv.normalized() if sv.length > 1e-4 else Vector((1, 0, 0))
        a2 = math.radians(rng.uniform(38, 64))
        d2 = d * math.cos(a2) + sv * side * math.sin(a2) + UP * rng.uniform(-0.18, 0.32)
        l2 = min(0.34, max(0.05, L * 0.40 * (1 - s) ** 0.75)) * rng.uniform(0.8, 1.15)
        sec = grow(p, d2, l2, d, rng.uniform(0.0, 0.22))
        twigs.append(dict(poly=sec, tube=l2 > 0.09, r=0.0032 * min(1, l2 / 0.25) + 0.0012))
        if l2 > 0.10:  # tertiary twigs
            s3 = 0.22
            side3 = rng.choice((-1, 1))
            while s3 < 0.8:
                p3, d3 = sec.at(s3)
                sv3 = d3.cross(UP)
                sv3 = sv3.normalized() if sv3.length > 1e-4 else sv
                dd3 = d3 * 0.62 + sv3 * side3 * 0.78 + UP * rng.uniform(-0.1, 0.3)
                twigs.append(dict(poly=grow(p3, dd3, l2 * 0.38 * (1 - s3) + 0.03, d3, 0.1, 3), tube=False, r=0))
                s3 += 0.042 / l2 * rng.uniform(0.85, 1.2)
                side3 = -side3
        if rng.random() < 0.5:  # upright shoot gives the spray vertical volume
            d4 = d * 0.55 + UP * 0.8 + sv * rng.uniform(-0.3, 0.3)
            twigs.append(dict(poly=grow(p, d4, l2 * 0.5, d, 0.05, 3), tube=False, r=0))
        s += (0.032 * rng.uniform(0.85, 1.2)) / L
        side = -side
    # primary tip carries foliage too
    tip_pts = [poly.at(lerp(0.5, 1.0, i / 6))[0] for i in range(7)]
    twigs.append(dict(poly=Poly(tip_pts), tube=False, r=0))
log(f"  {len(twigs)} twigs")

# --------------------------------------------------------------------------- trunk + branches meshes
log("trunk + branches")


def bark_noise(p, a):
    return 1 + 0.07 * noise.noise(Vector((math.cos(a) * 2.5, math.sin(a) * 2.5, p.z * 0.6))) \
             + 0.03 * noise.noise(Vector((math.cos(a) * 9, math.sin(a) * 9, p.z * 3)))


tz = [lerp(-0.04, H, (i / 60) ** 1.0) for i in range(61)]
tv, tf, tuv = tube([Vector((0, 0, zz)) for zz in tz], [trunk_r(zz) for zz in tz], 14, v_scale=2.0, rfunc=bark_noise)
trunk_me = with_mat(make_mesh("Trunk", tv, tf, tuv), M["bark"])
add_obj("Trunk", trunk_me, C_TREE, TREE)

bv, bf, buv = [], [], []
for pr in primaries:
    tube(pr["poly"].p, pr["radii"], 6, v_scale=6.0, out=(bv, bf, buv))
for tw in twigs:
    if tw["tube"]:
        pts = tw["poly"].p
        tube(pts, [tw["r"] * (1 - 0.7 * i / (len(pts) - 1)) for i in range(len(pts))], 3, v_scale=10.0, out=(bv, bf, buv))
br_me = with_mat(make_mesh("Branches", bv, bf, buv), M["bark"])
add_obj("Branches", br_me, C_TREE, TREE)

# --------------------------------------------------------------------------- sprig variants
log("sprigs")
TONES = {"inner": Vector((0.011, 0.030, 0.017)), "mid": Vector((0.019, 0.054, 0.029)),
         "outer": Vector((0.027, 0.074, 0.036))}
NEW_GROWTH = Vector((0.05, 0.11, 0.042))
STEM = Vector((0.035, 0.026, 0.014))
SHAPES = [dict(n=78, Ls=0.115, seed=11), dict(n=66, Ls=0.100, seed=23), dict(n=88, Ls=0.130, seed=37)]
SPRIG = {}      # (shape, tone) -> mesh
SPRIG_PTS = {}  # shape -> Nx3 local needle tip/mid samples (for collision)
GOLDEN = 2.399963


def build_sprig(shape, tone):
    sh = SHAPES[shape]
    r = random.Random(sh["seed"])
    tc = TONES[tone]
    verts, faces, cols, samples = [], [], [], []
    # stem: thin triangular prism
    for i, x in enumerate((0.0, sh["Ls"])):
        rr = 0.0016 if i == 0 else 0.0007
        for k in range(3):
            a = 2 * math.pi * k / 3
            verts.append(Vector((x, rr * math.cos(a), rr * math.sin(a))))
            cols.append(STEM)
    for k in range(3):
        k2 = (k + 1) % 3
        faces.append((k, k2, 3 + k2, 3 + k))
    for i in range(sh["n"]):
        u = 0.03 + 0.97 * (i + r.random() * 0.6) / sh["n"]
        x = u * sh["Ls"]
        phi = ((i * GOLDEN + r.uniform(-0.3, 0.3)) % (2 * math.pi) - math.pi) * 0.74
        rad = Vector((0, math.sin(phi), math.cos(phi)))
        d = (Vector((r.uniform(0.3, 0.7), 0, 0)) + rad).normalized()
        nl = r.uniform(0.023, 0.032) * (1 - 0.35 * u ** 3)
        base = Vector((x, 0, 0)) + rad * 0.0011
        fn = rad * 0.4 + UP * 0.6
        fn = (fn - d * fn.dot(d)).normalized()
        w = d.cross(fn).normalized()
        bend = fn * nl * 0.10
        tip = base + d * nl + bend
        mid = base + d * nl * 0.4 + bend * 0.25
        hw = 0.00110
        k = len(verts)
        verts += [base, mid + w * hw + fn * hw * 0.6, tip, mid - w * hw + fn * hw * 0.6]
        faces += [(k, k + 1, k + 2), (k, k + 2, k + 3)]
        j = r.uniform(0.82, 1.18)
        ctip = NEW_GROWTH if (tone == "outer" and u > 0.6 and r.random() < 0.5) else tc * 1.18
        cols += [tc * 0.5 * j, tc * j, ctip * j, tc * j]
        samples += [tuple(tip), tuple(base + d * nl * 0.5)]
    SPRIG_PTS[shape] = np.asarray(samples, np.float32)
    return with_mat(make_mesh(f"Sprig_{shape}_{tone}", verts, faces, colors=cols), M["needles"])


for s_i in range(len(SHAPES)):
    for tone in TONES:
        SPRIG[(s_i, tone)] = build_sprig(s_i, tone)

FOLIAGE = add_obj("Foliage", None, C_TREE, TREE)
sprig_inst = []  # (shape, tone, Matrix)


def place_sprig(p, d, scale, roll_amt=0.55):
    d = (d + Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1))) * 0.18).normalized()
    zax = UP - d * UP.dot(d)
    zax = zax.normalized() if zax.length > 1e-3 else Vector((1, 0, 0))
    zax = Quaternion(d, rng.uniform(-roll_amt, roll_amt)) @ zax
    yax = zax.cross(d)
    m = Matrix((d, yax, zax)).transposed().to_4x4() @ Matrix.Scale(scale, 4)
    m.translation = p
    sprig_inst.append((rng.randrange(len(SHAPES)), None, m))  # tone assigned once the canopy exists


for tw in twigs:
    poly = tw["poly"]
    if poly.L < 1e-3:
        continue
    zt = (poly.p[0].z - Z0) / (H - Z0)
    sc_base = lerp(1.0, 0.72, min(max(zt, 0), 1))
    d_ = 0.02
    while d_ < poly.L - 0.02:
        p, d = poly.at(d_ / poly.L)
        place_sprig(p, d, sc_base * rng.uniform(0.85, 1.12))
        d_ += 0.042 * rng.uniform(0.85, 1.15)
    p, d = poly.at(1.0)
    place_sprig(p - d * 0.03, d, sc_base * rng.uniform(0.9, 1.1))  # soft tip past the twig end

# leader: bottle-brush of sprigs pointing out/up
for i in range(26):
    zz = lerp(H - 0.30, H - 0.02, i / 25)
    a = i * GOLDEN
    d = Vector((math.cos(a), math.sin(a), lerp(0.9, 3.0, i / 25))).normalized()
    place_sprig(Vector((0, 0, zz)), d, lerp(0.9, 0.6, i / 25), 0.3)

# tone by depth below the *measured* canopy surface (max radius per height x azimuth bin)
_P = np.asarray([tuple(m.translation) for _, _, m in sprig_inst])
_r = np.hypot(_P[:, 0], _P[:, 1])
_zb = np.floor(_P[:, 2] / 0.06).astype(int)
_ab = (np.floor((np.arctan2(_P[:, 1], _P[:, 0]) + math.pi) / (2 * math.pi) * 36).astype(int)) % 36
_surf = {}
for zb_, ab_, r_ in zip(_zb, _ab, _r):
    _surf[(zb_, ab_)] = max(_surf.get((zb_, ab_), 0.0), r_)
for i, (sh, _, m) in enumerate(sprig_inst):
    srf = max(_surf.get((_zb[i] + dz, (_ab[i] + da) % 36), 0.0) for dz in (-1, 0, 1) for da in (-1, 0, 1))
    q = _r[i] / max(srf, 0.05)
    tone = "inner" if q < 0.6 + rng.uniform(-0.07, 0.07) else ("mid" if q < 0.84 + rng.uniform(-0.05, 0.05) else "outer")
    sprig_inst[i] = (sh, tone, m)
# --------------------------------------------------------------------------- bow mesh
log("bow")


def ribbon(cl, wdirs, width, th, notch=False, bulge=0.0):
    """Ribbon strip with thickness; 6 verts per section (L, M, R top / R, M, L bottom)."""
    verts, faces = [], []
    fr = frames(cl)
    n = len(cl)
    for i, p in enumerate(cl):
        T = fr[i][0]
        W = (wdirs[i] - T * wdirs[i].dot(T)).normalized()
        Nn = T.cross(W).normalized()
        back = T * (-0.012 if (notch and i == n - 1) else 0)
        for (sx, sm) in ((-1, 0), (0, 1), (1, 0)):
            verts.append(p + W * sx * width / 2 + Nn * (th / 2 + bulge * sm) + back * sm)
        for (sx, sm) in ((1, 0), (0, 1), (-1, 0)):
            verts.append(p + W * sx * width / 2 - Nn * (th / 2 - bulge * sm) + back * sm)
    for i in range(n - 1):
        for k in range(6):
            k2 = (k + 1) % 6
            faces.append((i * 6 + k, i * 6 + k2, (i + 1) * 6 + k2, (i + 1) * 6 + k))
    faces.append(tuple(range(5, -1, -1)))
    faces.append(tuple((n - 1) * 6 + k for k in range(6)))
    return verts, faces


def build_bow():
    """Velvet bow: two outer + two inner loops (squashed, tilted toward the viewer), knot, twisted tails.
    Local frame: front faces -Y, up +Z, origin at the knot."""
    V, F = [], []

    def add(vf):
        off = len(V)
        V.extend(vf[0])
        F.extend(tuple(i + off for i in f) for f in vf[1])

    W = 0.030
    for s, Lw, Hl, tilt, w in ((-1, 0.062, 0.019, 16, W), (1, 0.062, 0.019, 16, W),
                               (-1, 0.040, 0.013, -14, W * 0.85), (1, 0.040, 0.013, -14, W * 0.85)):
        cl, wd = [], []
        for th in np.linspace(0.12, 2 * math.pi - 0.12, 34):
            pinch = (1 - math.cos(th)) / 2
            x = s * Lw * pinch
            zz = Hl * math.sin(th) * (0.35 + 0.65 * math.sqrt(pinch))
            rot = math.radians(tilt) * s
            x, zz = x * math.cos(rot) - zz * math.sin(rot), x * math.sin(rot) + zz * math.cos(rot)
            y = -0.011 * math.sin(th) * pinch - 0.008 * pinch - (0.006 if tilt < 0 else 0)
            cl.append(Vector((x, y, zz)))
            wd.append(Vector((0.12 * s * math.sin(th), 1, 0)))
        add(ribbon(cl, wd, w, 0.0012))
        if tilt > 0:  # one tail per side
            tl, twd = [], []
            for i in range(14):
                t = i / 13
                tl.append(Vector((s * (0.004 + 0.042 * t), -0.006 + 0.007 * math.sin(t * 4.0), -0.006 - 0.074 * t)))
                twd.append(Vector((1, 0.45 * s * math.sin(t * 3.0), 0)))
            add(ribbon(tl, twd, W * 0.78, 0.0012, notch=True))
    knot = [Vector((0, -0.011 * math.cos(a) - 0.006, 0.012 * math.sin(a))) for a in np.linspace(0, 2 * math.pi, 25)]
    add(ribbon(knot, [Vector((1, 0, 0))] * len(knot), 0.021, 0.0014, bulge=-0.0035))
    return with_mat(make_mesh("Bow", V, F, recalc=True), M["velvet"])


BOW_ME = build_bow()

# --------------------------------------------------------------------------- bows placement
log("bows")
BOW_SCALE = 1.5
DECOR = add_obj("Decorations", None, C_TREE, TREE)
outer = [m.translation.copy() for sh, tone, m in sprig_inst if tone == "outer"]
rng.shuffle(outer)
bow_pos = []
for p in outer:
    if len(bow_pos) >= 12:
        break
    if not (Z0 + 0.15 < p.z < H - 0.45):
        continue
    q = Vector((p.x, p.y)).length / env_r(p.z)
    if q < 0.92 or any((p - b).length < 0.42 for b in bow_pos):
        continue
    bow_pos.append(p)
bow_mats = []
for i, p in enumerate(bow_pos):
    outdir = Vector((p.x, p.y, 0)).normalized()
    yax = -outdir  # bow front (-Y local) faces out
    xax = UP.cross(yax).normalized()
    m = Matrix((xax, yax, UP)).transposed().to_4x4()
    m.translation = p - outdir * 0.012
    m = m @ Matrix.Scale(BOW_SCALE, 4)
    add_obj(f"Bow.{i:02d}", BOW_ME, C_TREE, DECOR, m)
    bow_mats.append(m)

# the bow presses the needles under it aside: drop sprigs reaching into the bow's front volume
keep = []
inv = [np.asarray(m.inverted(), np.float32) for m in bow_mats]
for inst in sprig_inst:
    A = np.asarray(inst[2], np.float32)
    P = SPRIG_PTS[inst[0]] @ A[:3, :3].T + A[:3, 3]
    hit = False
    for I in inv:
        L = P @ I[:3, :3].T + I[:3, 3]
        if np.any((np.abs(L[:, 0]) < 0.075) & (L[:, 2] > -0.10) & (L[:, 2] < 0.035) & (L[:, 1] < 0.008)):
            hit = True
            break
    if not hit:
        keep.append(inst)
log(f"  bows: {len(bow_pos)}, carved {len(sprig_inst) - len(keep)} sprigs")
sprig_inst[:] = keep

log(f"  {len(sprig_inst)} sprig instances", {t: sum(1 for x in sprig_inst if x[1] == t) for t in TONES})
for i, (sh, tone, m) in enumerate(sprig_inst):
    add_obj(f"Sprig.{i:05d}", SPRIG[(sh, tone)], C_TREE, FOLIAGE, m)

# collision KD of needle samples
log("needle kd")
all_pts = []
for sh, tone, m in sprig_inst:
    A = np.asarray(m, np.float32)
    all_pts.append(SPRIG_PTS[sh] @ A[:3, :3].T + A[:3, 3])
all_pts = np.concatenate(all_pts)
KD_NEEDLE = kdtree.KDTree(len(all_pts))
for i, p in enumerate(all_pts):
    KD_NEEDLE.insert(p, i)
KD_NEEDLE.balance()

# branch centreline samples (with radius) for clearance
branch_samples = []
for pr in primaries:
    for i, p in enumerate(pr["poly"].p):
        branch_samples.append((p, pr["radii"][i]))
KD_BRANCH = kdtree.KDTree(len(branch_samples))
for i, (p, r) in enumerate(branch_samples):
    KD_BRANCH.insert(p, i)
KD_BRANCH.balance()
log(f"  {len(all_pts)} needle samples")

# --------------------------------------------------------------------------- fairy lights
log("fairy lights")
LIGHTS = add_obj("FairyLights", None, C_TREE, TREE)
helix = []
TURNS = 10.5
ph0 = rng.random() * 6.28
N_H = 4000
for i in range(N_H):
    u = i / (N_H - 1)
    zz = lerp(Z0 + 0.04, H - 0.24, u)
    depth = 0.86 + 0.06 * math.sin(u * 71) + 0.08 * noise.noise(Vector((u * 31, 3, 3)))
    a = ph0 + u * TURNS * 2 * math.pi + 0.25 * noise.noise(Vector((u * 9, 7, 1)))
    zz += 0.05 * noise.noise(Vector((u * 40, 1, 9)))
    rr = env_r(zz) * depth
    helix.append(Vector((rr * math.cos(a), rr * math.sin(a), zz)))
bulbs = []
acc = 0.0
for a_, b_ in zip(helix, helix[1:]):
    acc += (b_ - a_).length
    if acc >= 0.068:
        acc = 0.0
        p = b_.copy()
        co, idx, dist = KD_NEEDLE.find(p)
        if dist > 0.03:  # bulb floating in a gap -> tuck it into the nearest foliage
            p = p + (Vector(co) - p).normalized() * (dist - 0.02)
        if all((p - b).length > 0.11 for b in bow_pos):
            bulbs.append(p)
log(f"  {len(bulbs)} bulbs")

# wire through bulbs with gentle sag between them
wire_pts = []
for a_, b_ in zip(bulbs, bulbs[1:]):
    for k in range(3):
        t = k / 3
        wire_pts.append(a_.lerp(b_, t) - UP * 0.010 * math.sin(math.pi * t))
wire_pts.append(bulbs[-1])
wv, wf, wuv = tube(wire_pts, [0.0011] * len(wire_pts), 4, v_scale=1.0)
add_obj("Wire", with_mat(make_mesh("FairyWire", wv, wf, wuv), M["wire"]), C_TREE, LIGHTS)

bv_, bf_ = lathe([(0, 0.013), (0.0022, 0.0122), (0.0034, 0.0105), (0.0038, 0.0085), (0.0036, 0.0065), (0.0030, 0.0055)], 8)
sv_, sf_ = lathe([(0.0031, 0.0057), (0.0034, 0.0045), (0.0034, 0.0), (0, 0.0)], 6)
bulb_me = {k: with_mat(make_mesh(f"Bulb_{k}", bv_, bf_), M[f"bulb_{k}"]) for k in ("warm", "gold")}
sock_me = with_mat(make_mesh("BulbSocket", sv_, sf_), M["wire"])
bulb_info = []
for i, p in enumerate(bulbs):
    out = Vector((p.x, p.y, 0)).normalized() + UP * rng.uniform(0.2, 1.0) + Vector(
        (rng.uniform(-.4, .4), rng.uniform(-.4, .4), 0))
    q = UP.rotation_difference(out.normalized())
    m = Matrix.Translation(p) @ q.to_matrix().to_4x4()
    kind = "gold" if rng.random() < 0.3 else "warm"
    add_obj(f"Bulb.{i:04d}", bulb_me[kind], C_TREE, LIGHTS, m)
    add_obj(f"Socket.{i:04d}", sock_me, C_TREE, LIGHTS, m)
    bulb_info.append((p, kind))
KD_BULB = kdtree.KDTree(len(bulbs) + len(wire_pts))
for i, p in enumerate(bulbs + wire_pts):
    KD_BULB.insert(p, i)
KD_BULB.balance()

# --------------------------------------------------------------------------- star topper
# Heirloom topper: a hammered-gold bezel frame around a faceted amber-glass star that is lit from
# inside (emissive map: hot centre, light running out along each point), champagne rays between the
# arms, a crystal centre stone in a gold bezel, bead finials, a collar tube and a spiral clip on the
# leader. The Star node keeps its old transform; every part is a child of it (it turns to face the room).
log("star")
SRNG = np.random.default_rng(SEED + 4242)  # own stream: the shared rng (and so every wish slot) is untouched
STAR_R, STAR_RI = 0.175, 0.074
STAR_Z = H + 0.072 + 0.02
STAR_UV = 0.19      # amber core: planar front projection, half-size (m)
HAMMER_UV = 0.11    # gold parts: one hammered tile per 11 cm


def _srgb(lin):
    lin = np.clip(lin, 0, None)
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(lin, 1 / 2.4) - 0.055)


def make_star_textures(n=512):
    g = (np.arange(n) + 0.5) / n
    X, Y = np.meshgrid(g, g)
    d = np.full((n, n), 9.0)
    for px, py in SRNG.random((80, 2)):  # hammer blows: tileable cells, a shallow cup inside each
        dx = np.abs(X - px)
        dy = np.abs(Y - py)
        dx, dy = np.minimum(dx, 1 - dx), np.minimum(dy, 1 - dy)
        d = np.minimum(d, dx * dx + dy * dy)
    cup = d / d.max()
    fine = fft_noise(n, 1.2, 1.0, 1.0, SEED + 77)
    hgt = cup + 0.05 * fine
    gx = (np.roll(hgt, -1, 1) - np.roll(hgt, 1, 1)) * 0.5
    gy = (np.roll(hgt, -1, 0) - np.roll(hgt, 1, 0)) * 0.5
    s = 26.0
    nx, ny, nz = -gx * s, -gy * s, np.ones_like(gx)
    ln = np.sqrt(nx ** 2 + ny ** 2 + nz ** 2)
    nrm = save_png("star_hammered_normal", np.stack([nx / ln, ny / ln, nz / ln], -1) * 0.5 + 0.5, noncolor=True)
    # gold: brighter on the struck ridges, a touch deeper and warmer in the cups, faint tarnish
    lo, hi = np.array([0.66, 0.30, 0.055]), np.array([0.98, 0.57, 0.16])
    k = np.clip(cup * 1.6, 0, 1)[..., None] ** 0.8
    lin = lo + (hi - lo) * k
    lin *= (0.9 + 0.12 * fine)[..., None]
    alb = save_png("star_gold_albedo", _srgb(lin))
    # amber core emission, in the core's planar UV (u = x, v = z): hot centre, light running out
    # along each point, cooler toward the tips
    gu = (np.arange(n) + 0.5) / n * 2 - 1
    U, V = np.meshgrid(gu * STAR_UV, gu * STAR_UV)
    r = np.sqrt(U ** 2 + V ** 2)
    th = np.arctan2(V, U) - math.pi / 2
    arms = np.cos(th * 5) * 0.5 + 0.5
    sec = np.mod(th + math.pi / 5, 2 * math.pi / 5) - math.pi / 5   # angle from the nearest tip's ridge
    facet = np.where(sec > 0, 1.0, 0.58)                             # the two facets of an arm differ
    ridge = 0.35 * np.exp(-(sec / 0.06) ** 2) * np.clip(1 - r / 0.16, 0, 1)
    e = 0.9 * np.exp(-(r / 0.05) ** 2) + (0.5 * np.exp(-(r / 0.12) ** 2) * (0.55 + 0.45 * arms ** 3) + 0.10) * facet + ridge
    e *= 0.92 + 0.08 * fft_noise(n, 1.4, 1.0, 1.0, SEED + 78)
    e = np.clip(e / 1.3, 0, 1)
    warm = np.array([1.0, 0.22, 0.02])
    hot = np.array([1.0, 0.56, 0.16])
    t = np.clip(e * 1.3 - 0.2, 0, 1)[..., None]
    col = (warm + (hot - warm) * t) * e[..., None]
    emi = save_png("star_amber_emission", _srgb(col))
    return alb, nrm, emi


STAR_ALB, STAR_NRM, STAR_EMI = make_star_textures()


def mat_star(name, base=None, img=None, emi_img=None, nstr=0.0, emission=(1, 0.6, 0.25), strength=0.0, **kw):
    m, nt, bsdf = principled(name, **kw)
    if base is not None:
        bsdf.inputs["Base Color"].default_value = (*base, 1)
    if img is not None:
        nt.links.new(tex_node(nt, img).outputs["Color"], bsdf.inputs["Base Color"])
    if nstr:
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = nstr
        nt.links.new(tex_node(nt, STAR_NRM, noncolor=True).outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Emission Color"].default_value = (*emission, 1)
    if emi_img is not None:
        nt.links.new(tex_node(nt, emi_img).outputs["Color"], bsdf.inputs["Emission Color"])
    bsdf.inputs["Emission Strength"].default_value = strength
    return m


M["star"] = mat_star("Star_Gold", img=STAR_ALB, nstr=0.5, strength=0.03, Metallic=1.0, Roughness=0.19)
M["star_rays"] = mat_star("Star_Champagne", base=(0.93, 0.70, 0.40), nstr=0.4, strength=0.03, Metallic=1.0,
                          Roughness=0.3)
M["star_amber"] = mat_star("Star_AmberGlass", base=(0.32, 0.11, 0.025), emi_img=STAR_EMI, strength=2.5,
                           Metallic=0.0, Roughness=0.05, **{"Coat Weight": 0.0})
M["star_gem"] = mat_star("Star_Crystal", base=(0.95, 0.9, 0.8), emi_img=STAR_EMI, strength=4.0,
                         Metallic=0.0, Roughness=0.02)


def star_outline(ro, ri, y=0.0, n=5):
    return [Vector(((ro if k % 2 == 0 else ri) * math.cos(math.pi / 2 + k * math.pi / n), y,
                    (ro if k % 2 == 0 else ri) * math.sin(math.pi / 2 + k * math.pi / n))) for k in range(2 * n)]


def inset(poly, w, y):
    """Miter offset of a CCW (x, z) polygon toward its centre by a constant width w."""
    out = []
    m = len(poly)
    for i in range(m):
        a, b, c = poly[i - 1], poly[(i)], poly[(i + 1) % m]
        e1, e2 = (b - a).normalized(), (c - b).normalized()
        n1, n2 = Vector((-e1.z, 0, e1.x)), Vector((-e2.z, 0, e2.x))
        mi = (n1 + n2).normalized()
        p = b + mi * (w / max(n1.dot(mi), 0.2))
        out.append(Vector((p.x, y, p.z)))
    return out


def ring_faces(A, B, faces):
    n = len(A)
    for k in range(n):
        k2 = (k + 1) % n
        faces.append((A[k], A[k2], B[k2], B[k]))


def pmesh(name, verts, faces, uv_scale, smooth=False, recalc=True, mat=None):
    """Mesh with a planar front (x, z) UV projection."""
    fuv = [[(verts[i][0] / (2 * uv_scale) + 0.5, verts[i][2] / (2 * uv_scale) + 0.5) for i in f] for f in faces]
    return with_mat(make_mesh(name, verts, faces, fuv, smooth=smooth, recalc=recalc), mat)


def build_star_frame(w=0.021):
    """Bezel frame (front ridge, inner lip), closed by a hidden floor and a faceted gold back."""
    P = star_outline(STAR_R, STAR_RI)
    rings = [
        [Vector((p.x, 0.009, p.z)) for p in P],      # back outer edge
        [Vector((p.x, -0.006, p.z)) for p in P],     # front outer edge
        inset(P, w * 0.42, -0.0185),                 # ridge
        inset(P, w, -0.012),                         # inner lip
        inset(P, w, -0.003),                         # step down into the cavity (the amber sits here)
    ]
    verts, faces, idx = [], [], []
    for R in rings:
        idx.append(list(range(len(verts), len(verts) + len(R))))
        verts += R
    for A, B in zip(idx, idx[1:]):
        ring_faces(B, A, faces)
    c = len(verts)
    verts.append(Vector((0, -0.003, 0)))
    for k in range(10):
        faces.append((idx[-1][k], idx[-1][(k + 1) % 10], c)[::-1])
    # back: a low faceted pyramid, the classic star back
    a = len(verts)
    verts.append(Vector((0, 0.034, 0)))
    for k in range(10):
        faces.append((idx[0][k], a, idx[0][(k + 1) % 10]))
    return verts, faces


def build_star_core(w=0.021, apex=-0.062, cut=0.74):
    """Faceted amber star in the frame: two planar facets per arm, truncated under the centre stone."""
    P = star_outline(STAR_R, STAR_RI)
    C0 = inset(P, w * 0.8, -0.004)
    top = Vector((0, apex, 0))
    C1 = [p.lerp(top, cut) for p in C0]
    verts = C0 + C1
    faces = []
    ring_faces(list(range(10)), list(range(10, 20)), faces)
    c = len(verts)
    verts.append(Vector((0, C1[0].y, 0)))
    for k in range(10):
        faces.append((10 + k, 10 + (k + 1) % 10, c))
    b = len(verts)  # hidden flat back closes the solid
    verts.append(Vector((0, -0.002, 0)))
    for k in range(10):
        faces.append(((k + 1) % 10, k, b))
    return verts, faces


def build_star_rays(r0=0.035, r1=0.142, rw=0.068, hw=0.0155, dz=0.011):
    """Five champagne diamonds between the arms (a second, smaller star behind the first)."""
    verts, faces = [], []
    for k in range(5):
        a = math.pi / 2 + math.pi / 5 + k * 2 * math.pi / 5
        d, s = Vector((math.cos(a), 0, math.sin(a))), Vector((-math.sin(a), 0, math.cos(a)))
        o = len(verts)
        verts += [d * r0 + Vector((0, 0.002, 0)), d * rw + s * hw, d * r1 + Vector((0, 0.002, 0)), d * rw - s * hw,
                  d * rw + Vector((0, -dz, 0)), d * rw + Vector((0, dz + 0.004, 0))]
        for i in range(4):
            j = (i + 1) % 4
            faces.append((o + i, o + j, o + 4))
            faces.append((o + j, o + i, o + 5))
    return verts, faces


def build_gem(y0=-0.0455):
    """Small round brilliant, table toward the viewer (-Y)."""
    prof = [(0, 0.0205), (0.0105, 0.0205), (0.0172, 0.0150), (0.0192, 0.0105), (0.0192, 0.0090), (0, 0.0)]
    gv, gf = lathe(prof, 16)
    for i in range(len(gv)):  # crown facets: twist alternate rings half a step
        x, y, z = gv[i]
        if abs(z - 0.0150) < 1e-6:
            a = math.pi / 16
            x, y = x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a)
        gv[i] = (x, y0 - z + 0.009, y)
    return gv, gf


def ball(c, r, seg=8, rings=5):
    prof = [(r * math.sin(math.pi * i / rings), r * math.cos(math.pi * i / rings)) for i in range(rings + 1)]
    v, f = lathe(prof, seg)
    return [(x + c.x, y + c.y, z + c.z) for x, y, z in v], f


def merge(*parts):
    V, F = [], []
    for v, f in parts:
        o = len(V)
        V += [tuple(p) for p in v]
        F += [tuple(i + o for i in ff) for ff in f]
    return V, F


fv_, ff_ = build_star_frame()
star_me = pmesh("Star", fv_, ff_, HAMMER_UV, mat=M["star"])
star = add_obj("Star", star_me, C_TREE, TREE, Matrix.Translation((0, 0, STAR_Z)))
bev = star.modifiers.new("Bevel", 'BEVEL')
bev.width = 0.0016
bev.segments = 2
bev.limit_method = 'ANGLE'
bev.angle_limit = math.radians(25)
bev.harden_normals = False

cv_, cf_ = build_star_core()
add_obj("StarCore", pmesh("StarCore", cv_, cf_, STAR_UV, mat=M["star_amber"]), C_TREE, star)
rv_, rf_ = build_star_rays()
rays = add_obj("StarRays", pmesh("StarRays", rv_, rf_, HAMMER_UV, mat=M["star_rays"]), C_TREE, star)
gv_, gf_ = build_gem()
# each facet samples its own spot of the amber glow map: a scintillating citrine, hot table, darker flanks
gem_uv = []
for f in gf_:
    rr = 0.0 if min(gv_[i][1] for i in f) < -0.0565 else SRNG.uniform(0.01, 0.075)
    aa = SRNG.uniform(0, 2 * math.pi)
    gem_uv.append([(0.5 + rr * math.cos(aa) / (2 * STAR_UV), 0.5 + rr * math.sin(aa) / (2 * STAR_UV))] * len(f))
add_obj("StarGem", with_mat(make_mesh("StarGem", gv_, gf_, gem_uv, smooth=False, recalc=True), M["star_gem"]),
        C_TREE, star)
# gold trim: bezel ring round the stone, bead finials on the tips and in the valleys
bez = [Vector((0.0208 * math.cos(a), -0.0472, 0.0208 * math.sin(a))) for a in np.linspace(0, 2 * math.pi, 25)]
bzv, bzf, _ = tube(bez, [0.0032] * len(bez), 6)
beads = [ball(p * 1.03, 0.0052) for p in star_outline(STAR_R, STAR_RI)[0::2]]
beads += [ball(p + Vector((0, -0.0185, 0)), 0.0034) for p in inset(star_outline(STAR_R, STAR_RI), 0.021 * 0.42, 0)[1::2]]
tv_, tf_ = merge((bzv, bzf), *beads)
add_obj("StarTrim", pmesh("StarTrim", tv_, tf_, HAMMER_UV, smooth=True, mat=M["star"]), C_TREE, star)
# collar tube under the bottom valley: slides over the leader tip
zt, zb = -0.060, H - 0.055 - STAR_Z
col_prof = [(0, zt), (0.0074, zt), (0.0074, -0.080), (0.0102, -0.083), (0.0102, -0.089), (0.0074, -0.092),
            (0.0074, zb + 0.008), (0.0096, zb + 0.005), (0.0096, zb), (0, zb)]
clv, clf = lathe(col_prof, 12)
add_obj("StarCollar", with_mat(make_mesh("StarCollar", clv, clf, [[(0.5, 0.5)] * len(f) for f in clf], recalc=True),
                               M["star"]), C_TREE, star)
# spiral clip: a gold wire coiled round the leader below the collar
hp = []
for i in range(57):
    s_ = i / 56
    z = H - 0.052 - 0.10 * s_
    a = 2 * math.pi * 3.5 * s_
    rr = trunk_r(z) + 0.0021
    hp.append(Vector((rr * math.cos(a), rr * math.sin(a), z)))
mv, mf, muv = tube(hp, [0.0015] * len(hp), 5, v_scale=1)
add_obj("StarMount", with_mat(make_mesh("StarMount", mv, mf, muv), M["star"]), C_TREE, TREE)

# --------------------------------------------------------------------------- tree skirt
log("skirt")


def build_skirt(r_in=0.07, r_out=0.78, nr=26, na=144):
    """Draped velvet skirt: mound over the stand, radial folds growing toward a wavy hem."""
    verts, faces, ring = [], [], []
    ph = [rng.uniform(0, 6.28) for _ in range(3)]
    for i in range(nr + 1):
        t = i / nr
        r = lerp(r_in, r_out, t)
        base = 0.15 * (1 - min(t / 0.5, 1)) ** 1.5 + 0.004
        for k in range(na):
            a = 2 * math.pi * k / na
            fold = (0.55 * math.sin(9 * a + ph[0]) + 0.3 * math.sin(14 * a + ph[1]) + 0.15 * math.sin(23 * a + ph[2]))
            amp = 0.034 * t ** 1.1
            hem = 1 + 0.05 * fold * t ** 2
            verts.append((r * hem * math.cos(a), r * hem * math.sin(a), base + amp * max(fold, -0.2) + amp * 0.2))
    for i in range(nr):
        for k in range(na):
            k2 = (k + 1) % na
            faces.append((i * na + k, i * na + k2, (i + 1) * na + k2, (i + 1) * na + k))
    me = make_mesh("TreeSkirt", verts, faces, recalc=True)
    hem = [Vector(verts[nr * na + k]) for k in range(na)] + [Vector(verts[nr * na])]
    return me, hem


skirt_me, hem = build_skirt()
sk = add_obj("TreeSkirt", with_mat(skirt_me, M["velvet"]), C_TREE, TREE)
sol = sk.modifiers.new("Thickness", 'SOLIDIFY')
sol.thickness = 0.006
sol.offset = 1
tv_, tf_, tuv_ = tube([p + UP * 0.004 for p in hem], [0.0065] * len(hem), 8, v_scale=4)
add_obj("SkirtTrim", with_mat(make_mesh("SkirtTrim", tv_, tf_, tuv_), M["champagne"]), C_TREE, TREE)

# --------------------------------------------------------------------------- ornament meshes (origin = top of wire loop)
log("ornament meshes")
LOOP = 0.009                              # wire loop height above the cap; origin = loop top
CAP_H = 0.22 * R0
BODY_TOP = -(LOOP + CAP_H)                # z where the body meets the cap
BALL_C = BODY_TOP - R0 * 0.95             # ball centre (local), at R0


def sphere_profile(R, cz, n=16, flute=0):
    return [(R * math.sin(math.pi * i / n), cz + R * math.cos(math.pi * i / n)) for i in range(n + 1)]


def body_ball(name, mat, seg=28, flutes=0, rings=18):
    prof = sphere_profile(R0, BALL_C, rings)
    v, f = lathe(prof, seg)
    if flutes:
        v = [(x * (1 + 0.035 * math.cos(flutes * math.atan2(y, x))),
              y * (1 + 0.035 * math.cos(flutes * math.atan2(y, x))), z) for x, y, z in v]
    return with_mat(make_mesh(name, v, f), M[mat])


def body_drop(name, mat, seg=24):
    """Teardrop finial: narrow neck, full shoulder, long concave tail."""
    pts = []
    for i in range(41):
        t = i / 40
        if t < 0.35:
            r = 0.27 * R0 + (0.88 - 0.27) * R0 * math.sin(math.pi / 2 * t / 0.35)
        else:
            r = 0.88 * R0 * ((1 - t) / 0.65) ** 1.6
        pts.append((r, BODY_TOP - t * 0.10))
    pts[-1] = (0.0, pts[-1][1])
    v, f = lathe(pts, seg)
    return with_mat(make_mesh(name, v, f), M[mat])


def cap_mesh():
    prof = [(0, BODY_TOP + CAP_H)]
    for i in range(7):
        prof.append((0.27 * R0 + (0.0012 if i % 2 else 0.0), BODY_TOP + CAP_H * (1 - i / 6)))
    prof.append((0.24 * R0, BODY_TOP - 0.002))
    v, f = lathe(prof, 16)
    out = (list(map(Vector, v)), [tuple(x) for x in f], [((0, 0),) * len(x) for x in f])
    # wire loop on top of cap
    loop = [Vector((0.0045 * math.cos(a), 0, BODY_TOP + CAP_H + 0.0045 + 0.0045 * math.sin(a)))
            for a in np.linspace(-math.pi / 2, 1.5 * math.pi, 13)]
    tube(loop, [0.0007] * len(loop), 4, out=out)
    return with_mat(make_mesh("OrnamentCap", out[0], out[1], out[2]), M["cap"])


ORN_CAP = cap_mesh()
_tv, _tf, _tuv = tube([Vector((0, 0, 0)), Vector((0, 0, -1))], [0.00045, 0.00045], 4, v_scale=1)
THREAD = with_mat(make_mesh("Thread", _tv, _tf, _tuv), M["cap"])  # unit length, scaled in Z per ornament
ORN = {
    "gold": body_ball("Orn_Gold", "gold"),
    "red": body_ball("Orn_RedGlass", "red"),
    "red_satin": body_ball("Orn_RedSatin", "red_satin"),
    "green": body_ball("Orn_Green", "green"),
    "champagne": body_ball("Orn_Champagne", "champagne"),
    "gold_fluted": body_ball("Orn_GoldFluted", "gold", 48, flutes=12),
    "drop_gold": body_drop("Orn_DropGold", "gold"),
    "drop_red": body_drop("Orn_DropRed", "red"),
}
DROP_EXTRA = 0.10 - R0 * 1.9  # how much further a drop reaches below a ball of the same scale


def twist(v, n, amp, turns, z0, length):
    """Radial ribs, rotating with depth: n ribs, amp relative, `turns` radians over `length`."""
    out = []
    for x, y, z in v:
        k = 1 + amp * math.cos(n * (math.atan2(y, x) + turns * (z0 - z) / length))
        out.append((x * k, y * k, z))
    return out


def body_onion(name, mat, seg=32):
    """Onion-dome finial: squat bulb, beaded spire."""
    L, pts = 2.55 * R0, []
    for i in range(61):
        t = i / 60
        if t < 0.6:
            r = R0 * (0.27 + 0.69 * math.sin(math.pi * t / 0.6) ** 0.75) if t > 0 else 0.27 * R0
        else:
            r = 0.27 * R0 * ((1 - t) / 0.4) ** 1.5 + 0.11 * R0 * math.exp(-((t - 0.8) / 0.035) ** 2)
        pts.append((r, BODY_TOP - t * L))
    pts[-1] = (0.0, pts[-1][1])
    v, f = lathe(pts, seg)
    return with_mat(make_mesh(name, v, f), M[mat])


def body_twist(name, mat, seg=48):
    """Olive-shaped bauble with eight spiralling ribs."""
    a, b, cz, pts = 0.84 * R0, 1.0 * R0, BODY_TOP - 0.95 * R0, []
    for i in range(25):
        th = math.pi * i / 24
        pts.append((a * math.sin(th), cz + b * math.cos(th)))
    v, f = lathe(pts, seg)
    return with_mat(make_mesh(name, twist(v, 8, 0.07, 2.4, cz + b, 2 * b), f), M[mat])


def body_icicle(name, mat, seg=36):
    """Long twisted six-rib spire."""
    L, pts = 3.6 * R0, []
    for i in range(49):
        t = i / 48
        r = R0 * (0.30 + 0.28 * math.sin(math.pi / 2 * min(t / 0.1, 1))) * (1 - t) ** 0.85 / (1 - min(t, 0.1)) ** 0.85
        pts.append((r, BODY_TOP - t * L))
    pts[-1] = (0.0, pts[-1][1])
    v, f = lathe(pts, seg)
    return with_mat(make_mesh(name, twist(v, 6, 0.22, 5.0, BODY_TOP, L), f), M[mat])


# --------------------------------------------------------------------------- wish ornament library
# Every wish becomes one of these. All are modelled like the template ball: origin = top of the cap's wire
# loop, sized to the ball of radius R0 at BALL_C, so the slot scale r / R0 applies unchanged.
#   tail  how far (in units of r) the piece reaches below that ball; a slot takes it only if slot.t >= tail
#   face  flat piece: turn its front (-Y in Blender, +Z in glTF) away from the trunk
#   clip  clip-on piece (bird): sits at the ball centre, no cap or thread
M["cone"] = principled("PineCone_Natural", **{"Base Color": (0.15, 0.075, 0.032, 1), "Roughness": 0.72})[0]
M["frost"] = principled("Frost_Glass", **{"Base Color": (0.55, 0.68, 0.80, 1), "Roughness": 0.3,
                                        "Coat Weight": 1.0, "Coat Roughness": 0.05})[0]
wT = lambda x, y, z: Matrix.Translation((x, y, z))
wRot = lambda deg, ax: Matrix.Rotation(math.radians(deg), 4, ax)


def chaikin(pts, n=3):
    """Corner-cutting smoothing of a profile; keeps both end points (poles)."""
    for _ in range(n):
        new = [pts[0]]
        for a, b in zip(pts, pts[1:]):
            new += [(0.75 * a[0] + 0.25 * b[0], 0.75 * a[1] + 0.25 * b[1]),
                    (0.25 * a[0] + 0.75 * b[0], 0.25 * a[1] + 0.75 * b[1])]
        pts = new + [pts[-1]]
    return pts


def wbox(x0, x1, y0, y1, z0, z1):
    return ([(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)],
            [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5), (3, 0, 4, 7)])


def ellip(a, b, c, seg=12, rings=8):
    v, f = lathe(sphere_profile(1.0, 0.0, rings), seg)
    return [(x * a, y * b, z * c) for x, y, z in v], f


class Part:
    """One ornament mesh assembled from pieces, one material slot per distinct material."""

    def __init__(self):
        self.v, self.f, self.mi, self.sm, self.mats = [], [], [], [], []

    def add(self, v, f, mat, smooth=True, xf=None):
        if mat not in self.mats:
            self.mats.append(mat)
        o = len(self.v)
        self.v += [tuple(xf @ Vector(p)) if xf else tuple(p) for p in v]
        self.f += [tuple(i + o for i in fc) for fc in f]
        self.mi += [self.mats.index(mat)] * len(f)
        self.sm += [smooth] * len(f)
        return self

    def hook(self, z_from):  # short gold wire from the piece up into the cap
        v, f, _ = tube([Vector((0, 0, z_from - 0.02 * R0)), Vector((0, 0, BODY_TOP + 0.002))], [0.032 * R0] * 2, 6)
        return self.add(v, f, "cap")

    def mesh(self, name):
        me = make_mesh(name, self.v, self.f, recalc=True)
        me.polygons.foreach_set("use_smooth", self.sm)
        me.polygons.foreach_set("material_index", self.mi)
        for m in self.mats:
            me.materials.append(M[m])
        me.update()
        return me


def w_lathe(fn):
    return lambda n, m: fn(n, m)


def w_gem(n, m):  # cut-gem ball: few facets, flat shaded
    v, f = lathe(sphere_profile(0.97 * R0, BALL_C, 6), 10)
    return Part().add(v, f, m, smooth=False).mesh(n)


def w_star(n, m):  # faceted 5-point star, top point under the cap
    cz, d = BALL_C, 0.30 * R0
    ring = [((0.95 if k % 2 == 0 else 0.42) * R0 * math.cos(math.pi / 2 + k * math.pi / 5), 0,
             cz + (0.95 if k % 2 == 0 else 0.42) * R0 * math.sin(math.pi / 2 + k * math.pi / 5)) for k in range(10)]
    f = [(10, k, (k + 1) % 10) for k in range(10)] + [(11, (k + 1) % 10, k) for k in range(10)]
    return Part().add(ring + [(0, -d, cz), (0, d, cz)], f, m, smooth=False).mesh(n)


def w_snowflake(n, m):  # six arms with side branches and tip beads
    P, cz, t = Part(), BALL_C, 0.07 * R0
    hv, hf = lathe([(0, t / 2), (0.2 * R0, t / 2), (0.2 * R0, -t / 2), (0, -t / 2)], 6)
    P.add(hv, hf, m, False, wT(0, 0, cz) @ wRot(90, 'X'))
    bv, bf = ellip(0.075 * R0, t * 0.7, 0.075 * R0, 8, 5)
    for k in range(6):
        rot = wT(0, 0, cz) @ Matrix.Rotation(-(math.pi / 2 + k * math.pi / 3), 4, 'Y')
        P.add(*wbox(0, 0.9 * R0, -t / 2, t / 2, -0.045 * R0, 0.045 * R0), m, False, rot)
        for s, L in ((0.40, 0.32), (0.66, 0.22)):
            for sg in (-1, 1):
                P.add(*wbox(0, L * R0, -t / 2, t / 2, -0.035 * R0, 0.035 * R0), m, False,
                      rot @ wT(s * R0, 0, 0) @ wRot(sg * 50, 'Y'))
        P.add(bv, bf, m, True, rot @ wT(0.9 * R0, 0, 0))
    return P.mesh(n)


def w_bell(n, m):  # flared bell with a gold clapper peeking out
    H = 1.62 * R0
    cp = [(0, 0), (0.26, 0.0), (0.44, 0.07), (0.5, 0.2), (0.46, 0.4), (0.47, 0.58), (0.56, 0.78), (0.70, 0.93),
          (0.74, 0.99), (0.68, 1.0), (0.5, 0.97), (0, 0.9)]
    v, f = lathe([(r * R0, BODY_TOP - t * H) for r, t in chaikin(cp)], 32)
    P = Part().add(v, f, m)
    cv, cf = ellip(0.15 * R0, 0.15 * R0, 0.15 * R0, 12, 8)
    return P.add(cv, cf, "cap", True, wT(0, 0, BODY_TOP - H - 0.05 * R0)).mesh(n)


def w_heart(n, m):  # puffed heart hanging from its cleft
    N, J, d = 64, 6, 0.36 * R0
    o = [(16 * math.sin(t) ** 3, 13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t))
         for t in (2 * math.pi * i / N for i in range(N))]
    cz0 = -2.5
    sc = 0.92 * R0 / max(math.hypot(x, z - cz0) for x, z in o)
    v, f = [(0, -d, BALL_C), (0, d, BALL_C)], []
    rings = []
    for j in range(1, 2 * J):
        ph = math.pi / 2 - math.pi / 2 * j / J
        k = math.cos(ph) ** 0.6
        rings.append(list(range(len(v), len(v) + N)))
        v += [(x * sc * k, -d * math.sin(ph), BALL_C + (z - cz0) * sc * k) for x, z in o]
    for i in range(N):
        i2 = (i + 1) % N
        f.append((0, rings[0][i2], rings[0][i]))
        f.append((1, rings[-1][i], rings[-1][i2]))
        for A, B in zip(rings, rings[1:]):
            f.append((A[i], A[i2], B[i2], B[i]))
    return Part().add(v, f, m).hook(BALL_C + (5 - cz0) * sc).mesh(n)


def w_moon(n, m):  # 3D crescent
    Ra = 0.6 * R0
    cz = BODY_TOP - Ra - 0.19 * R0
    A = np.radians(np.linspace(35, 325, 48))
    pts = [Vector((Ra * math.cos(a), 0, cz + Ra * math.sin(a))) for a in A]
    rad = [0.012 * R0 + 0.30 * R0 * math.sin(math.pi * (a - A[0]) / (A[-1] - A[0])) ** 0.85 for a in A]
    v, f, _ = tube(pts, rad, 14)
    return Part().add(v, f, m).mesh(n)


def w_pinecone(n, m_scale):  # spiral of scales round a dark core
    P, cz, hh = Part(), BALL_C, 0.88 * R0
    cv, cf = ellip(0.42 * R0, 0.42 * R0, hh, 12, 10)
    P.add(cv, cf, "cone", True, wT(0, 0, cz))
    sv, sf = ellip(0.17 * R0, 0.13 * R0, 0.04 * R0, 8, 4)
    N = 84
    for i in range(N):
        u = (i + 0.5) / N
        phi = i * 2.39996  # golden angle
        z = cz + hh * (1 - 2 * u) * 0.92
        rc = 0.42 * R0 * math.sqrt(max(0.0, 1 - ((z - cz) / hh) ** 2))
        size = 0.55 + 0.6 * math.sin(math.pi * min(1.0, u * 1.15)) ** 0.7
        tau = math.radians(25 + 20 * u)
        dd = Vector((math.cos(phi) * math.cos(tau), math.sin(phi) * math.cos(tau), -math.sin(tau)))
        side = Vector((-math.sin(phi), math.cos(phi), 0))
        R3 = Matrix((dd, side, dd.cross(side))).transposed().to_4x4()
        c = Vector((math.cos(phi) * rc, math.sin(phi) * rc, z)) + dd * 0.15 * R0 * size
        P.add(sv, sf, m_scale, True, Matrix.Translation(c) @ R3 @ Matrix.Diagonal((size, size, 1, 1)))
    return P.hook(cz + hh).mesh(n)


def w_house(n, m_wall):  # little log cabin: snowy roof, lit windows, chimney
    P, c = Part(), BALL_C
    zb, zt = c - 0.72 * R0, c - 0.02 * R0
    P.add(*wbox(-0.5 * R0, 0.5 * R0, -0.4 * R0, 0.4 * R0, zb, zt), m_wall, False)
    zr, ze, ox, hd = c + 0.62 * R0, zt - 0.06 * R0, 0.6 * R0, 0.48 * R0
    gv = [(-0.5 * R0, -0.4 * R0, zt), (0.5 * R0, -0.4 * R0, zt), (0, -0.4 * R0, zr - 0.05 * R0),
          (-0.5 * R0, 0.4 * R0, zt), (0.5 * R0, 0.4 * R0, zt), (0, 0.4 * R0, zr - 0.05 * R0)]
    P.add(gv, [(0, 1, 2), (5, 4, 3), (0, 3, 4, 1), (1, 4, 5, 2), (2, 5, 3, 0)], m_wall, False)  # gable walls
    L = math.hypot(ox, zr - ze)
    pitch = math.degrees(math.atan2(zr - ze, ox))
    for sx in (-1, 1):  # snowy roof slabs, ridge front-to-back so the gable faces the viewer
        P.add(*wbox(-0.05 * R0, L, -hd, hd, 0, 0.08 * R0), "wish", False,
              wT(0, 0, zr - 0.04 * R0) @ Matrix.Diagonal((sx, 1, 1, 1)) @ wRot(pitch, 'Y'))
    P.add(*wbox(0.2 * R0, 0.33 * R0, 0.05 * R0, 0.18 * R0, zt + 0.25 * R0, zr + 0.05 * R0), m_wall, False)
    P.add(*wbox(0.08 * R0, 0.28 * R0, -0.43 * R0, -0.39 * R0, zb, zb + 0.42 * R0), "cone", False)  # door
    for x0, y0, y1, x1 in ((-0.36, -0.43, -0.39, -0.14), (-0.1, 0.39, 0.43, 0.12)):  # front + back window
        P.add(*wbox(x0 * R0, x1 * R0, y0 * R0, y1 * R0, c - 0.45 * R0, c - 0.22 * R0), "bulb_warm", False)
    for sx in (-1, 1):  # side windows
        P.add(*wbox(sx * 0.5 * R0 - 0.02 * R0, sx * 0.5 * R0 + 0.02 * R0, -0.1 * R0, 0.1 * R0, c - 0.45 * R0,
                    c - 0.22 * R0), "bulb_warm", False)
    return P.hook(zr).mesh(n)


def w_gift(n, m_box, m_rib):  # wrapped box, ribbon cross, two-loop bow
    P, c, s, e, w = Part(), BALL_C - 0.06 * R0, 0.5 * R0, 0.012 * R0, 0.09 * R0
    P.add(*wbox(-s, s, -s, s, c - s, c + s), m_box, False)
    P.add(*wbox(-w, w, -s - e, s + e, c - s - e, c + s + e), m_rib, False)
    P.add(*wbox(-s - e, s + e, -w, w, c - s - e, c + s + e), m_rib, False)
    lv, lf = ellip(0.2 * R0, 0.07 * R0, 0.11 * R0, 10, 6)
    for sg in (-1, 1):
        P.add(lv, lf, m_rib, True, wT(sg * 0.15 * R0, 0, c + s + 0.07 * R0) @ wRot(-sg * 30, 'Y'))
    kv, kf = ellip(0.07 * R0, 0.07 * R0, 0.06 * R0, 8, 5)
    return P.add(kv, kf, m_rib, True, wT(0, 0, c + s + 0.04 * R0)).hook(c + s + 0.1 * R0).mesh(n)


def w_lantern(n, m_frame):  # open cage, domed roof, glowing candle
    P, c, a = Part(), BALL_C, 0.38 * R0
    zb, zt = c - 0.72 * R0, c + 0.32 * R0
    P.add(*wbox(-a - 0.04 * R0, a + 0.04 * R0, -a - 0.04 * R0, a + 0.04 * R0, zb, zb + 0.08 * R0), m_frame, False)
    P.add(*wbox(-a - 0.02 * R0, a + 0.02 * R0, -a - 0.02 * R0, a + 0.02 * R0, zt - 0.05 * R0, zt), m_frame, False)
    for sx in (-1, 1):
        for sy in (-1, 1):
            P.add(*wbox(sx * a - 0.035 * R0, sx * a + 0.035 * R0, sy * a - 0.035 * R0, sy * a + 0.035 * R0, zb, zt),
                  m_frame, False)
    rp = [(0.0, zt + 0.42 * R0), (0.08 * R0, zt + 0.40 * R0), (0.2 * R0, zt + 0.25 * R0), (0.5 * R0, zt + 0.06 * R0),
          (0.6 * R0, zt), (0.0, zt)]
    rv, rf = lathe(rp, 4)
    P.add(rv, rf, m_frame, False, wRot(45, 'Z'))
    cv, cf = lathe([(0, zb + 0.45 * R0), (0.11 * R0, zb + 0.45 * R0), (0.11 * R0, zb + 0.08 * R0), (0, zb + 0.08 * R0)], 12)
    P.add(cv, cf, "wish", True)
    fv, ff = ellip(0.07 * R0, 0.07 * R0, 0.13 * R0, 10, 6)
    P.add(fv, ff, "bulb_warm", True, wT(0, 0, zb + 0.6 * R0))
    return P.hook(zt + 0.42 * R0).mesh(n)


def w_bird(n, m):  # clip-on glass bird: head +X, side faces the viewer, spun-glass tail
    cp = [(0, 0.9), (0.13, 0.86), (0.26, 0.76), (0.29, 0.62), (0.25, 0.48), (0.40, 0.28), (0.44, 0.02), (0.38, -0.28),
          (0.22, -0.52), (0.08, -0.66), (0, -0.7)]
    v, f = lathe([(r * R0, s * R0) for r, s in chaikin(cp)], 20)
    P = Part().add(v, f, m, True, wRot(90, 'Y') @ wRot(-8, 'Y'))
    bv, bf = ellip(0.09 * R0, 0.035 * R0, 0.03 * R0, 8, 5)
    P.add(bv, bf, "cap", True, wT(0.88 * R0, 0, 0.13 * R0))
    wv, wf = ellip(0.36 * R0, 0.06 * R0, 0.17 * R0, 12, 6)
    for sy in (-1, 1):
        P.add(wv, wf, m, True, wT(-0.12 * R0, sy * 0.38 * R0, 0.1 * R0) @ wRot(14, 'Y'))
    tail = [(-0.55, 0.06), (-0.9, 0.38), (-0.96, 0.2), (-0.9, 0.0)]
    tv = [(x * R0, y, z * R0) for x, z in tail for y in (-0.015 * R0, 0.015 * R0)]
    tf = [(0, 2, 4, 6), (7, 5, 3, 1)] + [(2 * i, 2 * i + 1, 2 * j + 1, 2 * j) for i, j in ((0, 1), (1, 2), (2, 3), (3, 0))]
    return P.add(tv, tf, "wish", False).mesh(n)


def w_ikons(n):  # brand medallion: lacquered disc, gold rim, raised > chevron on both faces
    P, c, Rm, h = Part(), BALL_C, 0.8 * R0, 0.07 * R0
    dv, df = lathe([(0, h), (Rm, h), (Rm, -h), (0, -h)], 40)
    P.add(dv, df, "green", False, wT(0, 0, c) @ wRot(90, 'X'))
    ring = [Vector((Rm * math.cos(a), 0, c + Rm * math.sin(a))) for a in np.linspace(0, 2 * math.pi, 49)]
    rv, rf, _ = tube(ring, [0.065 * R0] * 49, 10)
    P.add(rv, rf, "gold")
    tip = Vector((0.2 * R0, 0, c))
    for sy in (-1, 1):
        for ang in (145, 215):
            P.add(*wbox(-0.06 * R0, 0.5 * R0, -0.035 * R0, 0.035 * R0, -0.065 * R0, 0.065 * R0), "gold", False,
                  wT(tip.x, sy * (h + 0.02 * R0), tip.z) @ wRot(-ang, 'Y'))
    return P.hook(c + Rm + 0.06 * R0).mesh(n)


# (family, family weight, tail, face, clip, [(variant name, builder)])
NICE = {"wish": "pearl", "red_satin": "satin"}
WISH_FAMILIES = [
    ("ball", 3.0, 0.0, False, False, [(NICE.get(m, m), lambda n, m=m: body_ball(n, m, 28, rings=16))
                                      for m in ("gold", "red", "green", "champagne", "red_satin", "wish")]),
    ("fluted", 1, 0.0, False, False, [(m, lambda n, m=m: body_ball(n, m, 48, flutes=12, rings=16)) for m in ("gold", "champagne")]),
    ("gem", 1, 0.0, False, False, [(m, lambda n, m=m: w_gem(n, m)) for m in ("red", "green", "champagne")]),
    ("twist", 1, 0.0, False, False, [(m, lambda n, m=m: body_twist(n, m)) for m in ("red", "green", "champagne")]),
    ("star", 1, 0.0, True, False, [(m, lambda n, m=m: w_star(n, m)) for m in ("gold", "red", "champagne")]),
    ("snowflake", 1, 0.0, True, False, [(NICE.get(m, m), lambda n, m=m: w_snowflake(n, m)) for m in ("wish", "frost")]),
    ("bell", 1, 0.0, False, False, [(m, lambda n, m=m: w_bell(n, m)) for m in ("gold", "red")]),
    ("heart", 1, 0.0, True, False, [(NICE.get(m, m), lambda n, m=m: w_heart(n, m)) for m in ("red", "gold")]),
    ("moon", 0.8, 0.0, True, False, [(m, lambda n, m=m: w_moon(n, m)) for m in ("gold", "champagne")]),
    ("pinecone", 1, 0.0, False, False, [("natural", lambda n: w_pinecone(n, "cone")), ("gold", lambda n: w_pinecone(n, "gold"))]),
    ("house", 0.6, 0.0, True, False, [(NICE.get(m, m), lambda n, m=m: w_house(n, m)) for m in ("red_satin", "green")]),
    ("gift", 1, 0.0, False, False, [("red", lambda n: w_gift(n, "red_satin", "gold")), ("green", lambda n: w_gift(n, "green", "gold")),
                                    ("pearl", lambda n: w_gift(n, "wish", "red"))]),
    ("lantern", 0.6, 0.0, False, False, [(m, lambda n, m=m: w_lantern(n, m)) for m in ("gold", "green")]),
    ("bird", 0.6, 0.0, True, True, [(m, lambda n, m=m: w_bird(n, m)) for m in ("red", "gold")]),
    ("ikons", 0.25, 0.0, True, False, [("medallion", w_ikons)]),
    ("onion", 1, 0.75, False, False, [(m, lambda n, m=m: body_onion(n, m)) for m in ("gold", "red", "green")]),
    ("drop", 1, 1.0, False, False, [(m, lambda n, m=m: body_drop(n, m, 20)) for m in ("gold", "red")]),
    ("icicle", 1, 1.75, False, False, [(m, lambda n, m=m: body_icicle(n, m)) for m in ("champagne", "gold")]),
]
WISH_VARIANTS = [dict(name=f"{fam}_{vn}", family=fam, w=w, tail=tail, face=face, clip=clip, build=b)
                 for fam, w, tail, face, clip, vs in WISH_FAMILIES for vn, b in vs]


def fit_error(me, tail, clip):
    """How far (in R0) a variant pokes outside the space its slot guarantees; ~0 is a pass."""
    worst = 0.0
    for vt in me.vertices:
        p = vt.co
        if clip:
            e = p.length / R0 - 1.0
        elif p.z >= BALL_C - R0:
            e = (p - Vector((0, 0, BALL_C))).length / R0 - 1.0
        else:
            e = max(p.xy.length / R0 - 0.45, (BALL_C - R0 - tail * R0 - p.z) / R0)
        worst = max(worst, e)
    return worst


# --------------------------------------------------------------------------- ornament slots
center_off = lambda R, d: d - BALL_C * R / R0  # anchor -> ball centre, radius R on a thread of length d


WHY = {}


def clear(c, R):
    def no(k):
        WHY[k] = WHY.get(k, 0) + 1
        return False
    # ornaments nestle into the foliage: needles may press into the hidden back hemisphere,
    # but the core and the visible (outward/side) shell must be clear
    if KD_NEEDLE.find_range(c, R * 0.45):
        return no("needle_core")
    out = Vector((c.x, c.y, 0)).normalized()
    front = sum(1 for co, _, _ in KD_NEEDLE.find_range(c, R * 0.98) if (Vector(co) - c).dot(out) > -0.35 * R)
    if front > 2:
        return no("needle_shell")
    for co, idx, dist in KD_BRANCH.find_range(c, R + 0.03):
        if dist < R + branch_samples[idx][1] + 0.003:
            return no("branch")
    if KD_BULB.find_range(c, R + 0.006):
        return no("bulb")
    if any((c - b).length < R + 0.11 for b in bow_pos):
        return no("bow")
    return True


cands = []
RADII = (0.06, 0.052, 0.046, 0.041, 0.036, 0.031, 0.027, 0.023)
D_THREAD = 0.015
for z in np.arange(Z0 + 0.06, H - 0.36, 0.022):
    er = env_r(z)
    n_az = max(6, int(2 * math.pi * er / 0.024))
    for k in range(n_az):
        th = 2 * math.pi * (k + rng.uniform(-0.3, 0.3)) / n_az
        out = Vector((math.cos(th), math.sin(th), 0))
        best = None
        r = er * 1.12
        while r > er * 0.55:
            c = Vector((out.x * r, out.y * r, z + rng.uniform(-0.006, 0.006)))
            dn = KD_NEEDLE.find(c)[2]
            if dn / 0.45 < RADII[-1]:
                break
            for R in RADII:
                # fits (core clear), touches the foliage (not floating), bigger than what we have
                if R > dn / 0.45 or R < dn * 0.95 or (best and R <= best[1]):
                    continue
                a = c + UP * center_off(R, D_THREAD)
                if KD_NEEDLE.find(a)[2] > 0.02:  # anchor must be hidden in needles
                    continue
                if clear(c, R):
                    best = (a, R, c, D_THREAD)
                    break
            r -= 0.01
        if best:
            cands.append(best)
log(f"  {len(cands)} raw candidates", WHY)

def blue_noise(cands, avoid=()):
    """Greedy selection: no two balls closer than R1+R2+12mm, anchors 3cm apart."""
    out, grid, CELL = [], {}, 0.12

    def ok(a, R, c):
        key = tuple(int(math.floor(v / CELL)) for v in c)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for s_ in grid.get((key[0] + dx, key[1] + dy, key[2] + dz), ()):
                        if (c - s_["c"]).length < R + s_["R"] + 0.012 or (a - s_["a"]).length < 0.03:
                            return False
        return True
    for o in avoid:
        grid.setdefault(tuple(int(math.floor(v / CELL)) for v in o["c"]), []).append(o)
    for a, R, c, d in cands:
        if ok(a, R, c):
            s_ = dict(a=a, R=R, c=c, d=d, yaw=rng.uniform(0, 2 * math.pi))
            out.append(s_)
            grid.setdefault(tuple(int(math.floor(v / CELL)) for v in c), []).append(s_)
    return out


def fps_order(items):
    """Farthest-point order: any prefix of the list is evenly spread over the tree."""
    C = np.asarray([tuple(s["c"]) for s in items])
    order = [int(np.argmin(C[:, 1] + np.abs(C[:, 2] - 1.2)))]  # start front, mid-height
    dmin = np.linalg.norm(C - C[order[0]], axis=1)
    for _ in range(len(items) - 1):
        i = int(np.argmax(dmin))
        order.append(i)
        dmin = np.minimum(dmin, np.linalg.norm(C - C[i], axis=1))
    return [items[i] for i in order]


rng.shuffle(cands)
cands.sort(key=lambda x: -(x[1] + rng.uniform(0, 0.012)))
slots = fps_order(blue_noise(cands))  # big-first pool for the curated decor

# curated decor: three size tiers picked in farthest-point order with tier spacing
TIERS = [] if BARE else [  # (min slot R, ornament R, count, min spacing, type pool)
    (0.06, 0.06, 16, 0.42, ["gold", "red", "gold_fluted", "gold", "red"]),
    (0.046, 0.046, 32, 0.24, ["gold", "red", "green", "red_satin", "gold_fluted", "drop_gold", "drop_red"]),
    (0.036, 0.034, 28, 0.18, ["champagne", "green", "red_satin", "champagne", "drop_gold"]),
]
ORNS = add_obj("Ornaments", None, C_TREE, TREE)
static_info, static, counts = [], [], {}
for minR, oR, n, gap, pool0 in TIERS:
    took = 0
    for s_ in slots:
        if took >= n:
            break
        if s_["R"] < minR or any(s_ is o for o in static):
            continue
        if any((s_["c"] - o["c"]).length < gap for o in static_info):
            continue
        near = [o["type"] for o in static_info if (o["c"] - s_["c"]).length < 0.45]
        pool = pool0[:]
        rng.shuffle(pool)
        pool.sort(key=lambda t: near.count(t) + counts.get(t, 0) * 0.08 + (2 if t.startswith("drop") and sum(
            counts.get(k, 0) for k in ("drop_gold", "drop_red")) >= 8 else 0))
        typ = pool[0]
        R = oR
        c = s_["a"] - UP * center_off(R, s_["d"])
        if typ.startswith("drop"):
            low = c - UP * DROP_EXTRA * R / R0
            if KD_NEEDLE.find_range(low, 0.012 * R / R0 + 0.004) or low.z < 0.08:
                typ = next(t for t in pool if not t.startswith("drop"))
        counts[typ] = counts.get(typ, 0) + 1
        m = Matrix.Translation(s_["a"] - UP * s_["d"]) @ Matrix.Rotation(s_["yaw"], 4, 'Z') @ Matrix.Scale(R / R0, 4)
        i = len(static_info)
        add_obj(f"Orn.{i:03d}.{typ}", ORN[typ], C_TREE, ORNS, m)
        add_obj(f"Orn.{i:03d}.cap", ORN_CAP, C_TREE, ORNS, m)
        add_obj(f"Orn.{i:03d}.thread", THREAD, C_TREE, ORNS,
                Matrix.Translation(s_["a"]) @ Matrix.Diagonal((1, 1, s_["d"], 1)))
        static_info.append(dict(type=typ, c=c, a=s_["a"], R=R, d=s_["d"], yaw=s_["yaw"]))
        static.append(s_)
        took += 1
# wish slots: same pockets, balls capped at WISH_MAX (internally tangent at the top -> stays inside the
# validated larger ball), packed around the curated decor for capacity
WISH_MAX = float(os.environ.get("IKONS_WISH_MAX", 0.034))
WISH_MIN = float(os.environ.get("IKONS_WISH_MIN", 0))  # web build: skip pockets too small to read from the room
wc = []
for a, R, c, d in cands:
    if R < WISH_MIN:
        continue
    R2 = min(R, WISH_MAX)
    c2 = a - UP * center_off(R2, d)
    if R2 == R or clear(c2, R2):
        wc.append((a, R2, c2, d))
rng.shuffle(wc)
wc.sort(key=lambda x: -(x[1] + rng.uniform(0, 0.006)))
wish = fps_order(blue_noise(wc, avoid=[dict(a=o["a"], c=o["c"], R=o["R"] + 0.004) for o in static_info]))
log(f"  static ornaments: {counts}")


def tail_room(s_, others):
    """Free length below the ball, in units of its radius, probed down a thin column (0 .. 2)."""
    R, c = s_["R"], s_["c"]
    w = 0.4 * R
    k = 0.0
    while k < 2.0:
        p = c - UP * (R * (1.25 + k))
        if p.z < 0.08 or KD_NEEDLE.find_range(p, w) or KD_BULB.find_range(p, w + 0.006):
            break
        if any(d < w + branch_samples[i][1] + 0.003 for _, i, d in KD_BRANCH.find_range(p, w + 0.03)):
            break
        dd = np.linalg.norm(others[0] - np.array(p), axis=1) - others[1]
        dd[s_["_i"]] = 9
        if dd.min() < w + 0.004 or any((p - b).length < w + 0.08 for b in bow_pos):
            break
        k += 0.25
    return k


_oth = (np.array([tuple(o["c"]) for o in wish + static_info]), np.array([o["R"] for o in wish + static_info]))
for i, s_ in enumerate(wish):
    s_["_i"] = i
    s_["t"] = tail_room(s_, _oth)
log("  tail room: " + str({f: sum(1 for s_ in wish if s_["t"] >= t) for f, _, t, *_ in WISH_FAMILIES if t}))


# --------------------------------------------------------------------------- JSON (glTF space, Y-up)
def gl(v):
    return [round(v.x, 4), round(v.z, 4), round(-v.y, 4)]


def gl_yaw_q(yaw):
    return [0.0, round(math.sin(yaw / 2), 5), 0.0, round(math.cos(yaw / 2), 5)]


slot_json = dict(
    version=1,
    asset="ikons_christmas_tree.glb",
    units="metres",
    space="glTF / three.js, Y-up, relative to node 'IKONS_ChristmasTree' (origin = trunk base centre)",
    convention=("p = anchor point on the branch. A thread of length 'drop' hangs straight down (-Y) from p; "
                "the ornament origin (top of its wire loop) sits at p - [0, drop, 0]. "
                "Use a Wish_* mesh + WishCap from ikons_wish_ornaments.glb (origin = loop top, at templateRadius), uniform "
                "scale = r / templateRadius. c = resulting ball centre. q = yaw quaternion [x,y,z,w]. "
                "Clearance: the ball of radius r at c is free of branches, other slots, lights and bows. "
                "t = free length below that ball in units of r; a slot takes variant v only if t >= v.tail "
                "(ikons_wish_ornaments.glb holds one node per variant, same origin + templateRadius)."),
    order="Farthest-point order: fill slots in list order and every prefix is evenly spread over the tree.",
    templateRadius=R0,
    treeHeight=round(STAR_Z + 0.175, 3),
    slots=[dict(id=i, p=gl(s_["a"]), drop=round(s_["d"], 4), q=gl_yaw_q(s_["yaw"]), r=round(s_["R"], 4), c=gl(s_["c"]),
                h=round(s_["a"].z / H, 3), t=s_["t"]) for i, s_ in enumerate(wish)],
    variants=[{k: v[k] for k in ("name", "family", "w", "tail", "face", "clip")} for v in WISH_VARIANTS],
    staticOrnaments=[dict(type=o["type"], p=gl(o["a"]), drop=round(o["d"], 4), q=gl_yaw_q(o["yaw"]), r=round(o["R"], 4))
                     for o in static_info],
    bows=[dict(p=gl(m.translation)) for m in bow_mats],
    lights=[dict(p=gl(p), kind=k) for p, k in bulb_info],
)
with open(os.path.join(OUT, "ikons_tree_ornament_positions.json"), "w") as fh:
    json.dump(slot_json, fh, separators=(",", ":"))
log(f"  wish slots: {len(wish)}")

# --------------------------------------------------------------------------- render rigs + cameras
log("rigs")


def area(name, coll, loc, target, power, size, color, size_y=None, spread=180):
    ld = bpy.data.lights.new(name, 'AREA')
    ld.energy = power
    ld.color = color
    ld.shape = 'RECTANGLE'
    ld.size = size
    ld.size_y = size_y or size
    ld.spread = math.radians(spread)
    ob = add_obj(name, ld, coll)
    ob.visible_camera = False
    ob.location = loc
    ob.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    return ob


# seamless studio bowl
bowl_prof = [(0, 0)] + [(r, 0) for r in (2, 4, 6)] + [(6 + 3 * math.sin(a), 3 - 3 * math.cos(a)) for a in np.linspace(0.1, math.pi / 2, 8)] + [(9, 12)]
bv2, bf2 = lathe(list(reversed([(r, z) for r, z in bowl_prof])), 64)
m_cyc = principled("Studio_Cyc", **{"Base Color": (0.11, 0.11, 0.115, 1), "Roughness": 0.9})[0]
add_obj("Studio_Cyc", with_mat(make_mesh("Studio_Cyc", bv2, bf2), m_cyc), C_STUDIO)
area("Studio_Key", C_STUDIO, (-2.6, -3.0, 3.4), (0, 0, 1.4), 650, 2.0, (1.0, 0.88, 0.74))
area("Studio_Fill", C_STUDIO, (3.2, -2.4, 1.6), (0, 0, 1.2), 260, 3.0, (0.92, 0.95, 1.0))
area("Studio_RimL", C_STUDIO, (-2.4, 2.6, 2.6), (0, 0, 1.4), 500, 0.6, (1.0, 0.86, 0.7), 3.0)
area("Studio_RimR", C_STUDIO, (2.6, 2.4, 2.4), (0, 0, 1.4), 380, 0.6, (1.0, 0.9, 0.8), 3.0)

# cinematic: dark plank floor, distant warm wall, fireplace key from the right, moonlit window rim
m_floor = principled("Cine_Floor", **{"Base Color": (0.018, 0.011, 0.007, 1), "Roughness": 0.4})[0]
fv, ff = lathe([(0, 0), (9, 0)], 64)
add_obj("Cine_Floor", with_mat(make_mesh("Cine_Floor", fv, ff), m_floor), C_CINE)
m_wall = principled("Cine_Wall", **{"Base Color": (0.03, 0.019, 0.013, 1), "Roughness": 0.85})[0]
add_obj("Cine_Wall", with_mat(make_mesh("Cine_Wall", [(-14, 4.6, 0), (14, 4.6, 0), (14, 4.6, 10), (-14, 4.6, 10)],
                                        [(0, 1, 2, 3)]), m_wall), C_CINE)
area("Cine_Fireplace", C_CINE, (3.1, 0.4, 0.95), (0, 0, 1.15), 520, 1.2, (1.0, 0.46, 0.16), 0.7, spread=70)
sp = bpy.data.lights.new("Cine_MoonRim", 'SPOT')
sp.energy = 420
sp.color = (0.58, 0.70, 1.0)
sp.spot_size = math.radians(34)
sp.spot_blend = 0.6
sp.shadow_soft_size = 0.35
_rim = add_obj("Cine_MoonRim", sp, C_CINE)
_rim.visible_camera = False
_rim.location = (-2.5, 2.7, 2.4)
_rim.rotation_euler = (Vector((0, 0, 1.7)) - _rim.location).to_track_quat('-Z', 'Y').to_euler()
area("Cine_Fill", C_CINE, (-1.2, -4.2, 1.8), (0, 0, 1.2), 35, 3.0, (1.0, 0.8, 0.62))
pt = bpy.data.lights.new("Cine_StarGlow", 'POINT')
pt.energy = 4
pt.color = (1.0, 0.72, 0.38)
pt.shadow_soft_size = 0.05
add_obj("Cine_StarGlow", pt, C_CINE).location = (0, -0.12, STAR_Z)


def make_world(name, bg, hdri_strength, bg_strength=1.0):
    w = bpy.data.worlds.new(name)
    nt = w.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(os.path.join(bpy.utils.resource_path('LOCAL'),
                                                  "datafiles/studiolights/world/interior.exr"))
    b_env = nt.nodes.new("ShaderNodeBackground")
    b_env.inputs["Strength"].default_value = hdri_strength
    b_col = nt.nodes.new("ShaderNodeBackground")
    b_col.inputs["Color"].default_value = (*bg, 1)
    b_col.inputs["Strength"].default_value = bg_strength
    lp = nt.nodes.new("ShaderNodeLightPath")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(env.outputs["Color"], b_env.inputs["Color"])
    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs["Fac"])
    nt.links.new(b_env.outputs["Background"], mix.inputs[1])
    nt.links.new(b_col.outputs["Background"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    w.use_fake_user = True
    return w


make_world("World_Studio", (0.16, 0.16, 0.165), 0.35)
make_world("World_Cinematic", (0.006, 0.0042, 0.003), 0.04)
scene.world = bpy.data.worlds["World_Studio"]


def camera(name, loc, target, lens, dof_dist=None, fstop=2.8):
    cd = bpy.data.cameras.new(name)
    cd.lens = lens
    cd.sensor_width = 36
    if dof_dist:
        cd.dof.use_dof = True
        cd.dof.focus_distance = dof_dist
        cd.dof.aperture_fstop = fstop
    ob = add_obj(name, cd, C_CAMS)
    ob.location = loc
    ob.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    return ob


TGT = (0, 0, 1.36)
D = 4.6
camera("Cam_Front", (0, -D, 1.42), TGT, 45)
camera("Cam_Side", (D, 0, 1.42), TGT, 45)
camera("Cam_ThreeQuarter", (-D * 0.707, -D * 0.707, 1.6), TGT, 45)
camera("Cam_Hero", (D * 0.45, -D * 0.89, 0.95), (0, 0, 1.45), 42)
# close-ups: pick front-facing items
front = lambda p: -p.y / max(Vector((p.x, p.y)).length, 1e-3)


def seg_dist(p, a, b):
    ab = b - a
    t = min(max((p - a).dot(ab) / ab.length_squared, 0), 1)
    return (p - (a + ab * t)).length


def cu_cam(o):
    c = o["c"]
    od = Vector((c.x, c.y, 0)).normalized()
    return c + od * 0.42 + UP * 0.08 + Vector((-od.y, od.x, 0)) * 0.12


def clear_view(o):  # nothing between the close-up camera and the ornament
    a, b = cu_cam(o), o["c"]
    return all(seg_dist(bp_, a, b) > 0.13 for bp_ in bow_pos) and all(
        seg_dist(x["c"], a, b) > x["R"] + 0.02 for x in static_info if x is not o)


fo = static_info and max((s_ for s_ in static_info if s_["type"] in ("gold", "gold_fluted") and 0.9 < s_["c"].z < 1.7 and clear_view(s_)),
         key=lambda o: front(o["c"]), default=static_info[0])
if fo:
    oc = fo["c"]
    camera("Cam_OrnamentCU", cu_cam(fo), oc, 85, dof_dist=0.45, fstop=2.8)
bp = max(bow_pos, key=front)
bo = Vector((bp.x, bp.y, 0)).normalized()
camera("Cam_BowCU", bp + bo * 0.55 + UP * 0.1, bp, 85, dof_dist=0.56, fstop=3.5)
fp = Vector((0, -env_r(1.3) * 0.95, 1.3))
camera("Cam_FoliageCU", fp + Vector((0.25, -0.55, 0.12)), fp, 70, dof_dist=0.62, fstop=4)
scene.camera = bpy.data.objects["Cam_Front"]

# --------------------------------------------------------------------------- render defaults
scene.render.engine = 'CYCLES'
scene.cycles.device = 'GPU'
scene.cycles.samples = 128
scene.cycles.use_denoising = True
scene.render.resolution_x, scene.render.resolution_y = 1080, 1350
scene.view_settings.view_transform = 'AgX'
try:
    scene.view_settings.look = 'AgX - Medium High Contrast'
except Exception:
    pass
C_CINE.hide_render = True

# --------------------------------------------------------------------------- web LOD: baked sprig cards
log("bake sprig cards")
TILE_W, TILE_H = 512, 256
# rows = shapes; cols = top (512) | side (512) | end-on (256)
ATLAS = np.zeros((TILE_H * len(SHAPES), TILE_W * 2 + TILE_H, 4), np.float32)
ATLAS_N = np.zeros_like(ATLAS)


def bake_tile(me, view, half_w, half_h, centre, mode, res=(TILE_W, TILE_H)):
    """Ortho-render a sprig mesh (top: looking -Z, side: looking +Y) to an RGBA tile."""
    sc2 = bpy.data.scenes.new("CardBake")
    sc2.render.engine = 'CYCLES'
    sc2.cycles.device = 'GPU'
    sc2.cycles.samples = 64
    sc2.cycles.use_denoising = False
    sc2.render.film_transparent = True
    sc2.render.resolution_x, sc2.render.resolution_y = res
    sc2.render.image_settings.file_format = 'PNG'
    sc2.render.image_settings.color_mode = 'RGBA'
    sc2.view_settings.view_transform = 'Standard' if mode == "albedo" else 'Raw'
    m = bpy.data.materials.new("CardBakeMat")
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    if mode == "albedo":
        vc = nt.nodes.new("ShaderNodeVertexColor")
        vc.layer_name = "Col"
        nt.links.new(vc.outputs["Color"], em.inputs["Color"])
    else:  # camera-space normal == tangent-space normal of the card, flipped for back faces
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        vt = nt.nodes.new("ShaderNodeVectorTransform")
        vt.vector_type, vt.convert_from, vt.convert_to = 'NORMAL', 'WORLD', 'CAMERA'
        flip = nt.nodes.new("ShaderNodeMix")
        flip.data_type = 'VECTOR'
        neg = nt.nodes.new("ShaderNodeVectorMath")
        neg.operation = 'SCALE'
        neg.inputs["Scale"].default_value = -1
        enc = nt.nodes.new("ShaderNodeVectorMath")
        enc.operation = 'MULTIPLY_ADD'
        enc.inputs[1].default_value = (0.5, 0.5, 0.5)
        enc.inputs[2].default_value = (0.5, 0.5, 0.5)
        nt.links.new(geo.outputs["Normal"], vt.inputs["Vector"])
        nt.links.new(vt.outputs["Vector"], neg.inputs[0])
        vin = [i for i in flip.inputs if i.type == 'VECTOR' and i.name in ("A", "B")]
        fac = next(i for i in flip.inputs if i.name == "Factor" and i.type == 'VALUE')
        nt.links.new(geo.outputs["Backfacing"], fac)
        nt.links.new(vt.outputs["Vector"], vin[0])
        nt.links.new(neg.outputs["Vector"], vin[1])
        nt.links.new(next(o for o in flip.outputs if o.type == 'VECTOR'), enc.inputs[0])
        nt.links.new(enc.outputs["Vector"], em.inputs["Color"])
    me2 = me.copy()
    me2.materials.clear()
    me2.materials.append(m)
    ob = bpy.data.objects.new("CardBakeObj", me2)
    sc2.collection.objects.link(ob)
    cd = bpy.data.cameras.new("CardCam")
    cd.type = 'ORTHO'
    cd.ortho_scale = 2 * half_w
    cam = bpy.data.objects.new("CardCam", cd)
    sc2.collection.objects.link(cam)
    look = {"top": Vector((0, 0, -1)), "side": Vector((0, 1, 0)), "end": Vector((-1, 0, 0))}[view]
    cam.location = centre - look
    cam.rotation_euler = look.to_track_quat('-Z', 'Z' if view == "top" else 'Y').to_euler()
    if view == "top":
        cam.rotation_euler = (0, 0, 0)
    sc2.camera = cam
    path = os.path.join(bpy.app.tempdir, f"card_{mode}.png")
    sc2.render.filepath = path
    bpy.ops.render.render(write_still=True, scene=sc2.name)
    img = bpy.data.images.load(path)
    px = np.asarray(img.pixels[:], np.float32).reshape(res[1], res[0], 4)  # bottom-up rows
    bpy.data.images.remove(img)
    for d in (ob, cam):
        bpy.data.objects.remove(d)
    bpy.data.meshes.remove(me2)
    bpy.data.materials.remove(m)
    bpy.data.scenes.remove(sc2)
    return px


def dilate(px, n=24):
    """Bleed colour into transparent texels so mip-maps don't pull in black halos."""
    rgb, a = px[..., :3].copy(), px[..., 3]
    known = a > 0.02
    for _ in range(n):
        acc = np.zeros_like(rgb)
        cnt = np.zeros(a.shape, np.float32)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            k = np.roll(known, (dy, dx), (0, 1))
            acc += np.roll(rgb, (dy, dx), (0, 1)) * k[..., None]
            cnt += k
        fill = (~known) & (cnt > 0)
        rgb[fill] = acc[fill] / cnt[fill][:, None]
        known = known | fill
    out = px.copy()
    out[..., :3] = rgb
    return out


CARD_GEOM = {}
for si in range(len(SHAPES)):
    me = SPRIG[(si, "outer")]
    co = np.array([v.co[:] for v in me.vertices])
    lo, hi = co.min(0), co.max(0)
    c = Vector(((lo + hi) / 2).tolist())
    hw = (hi[0] - lo[0]) / 2 * 1.03
    hy = max((hi[1] - lo[1]) / 2 * 1.03, hw / 2)
    hz = max((hi[2] - lo[2]) / 2 * 1.03, hw / 2)
    hw = max(hw, 2 * hy, 2 * hz)
    hy = hz = hw / 2
    rows = slice(si * TILE_H, (si + 1) * TILE_H)
    for view, x0, res, half in (("top", 0, (TILE_W, TILE_H), hw), ("side", TILE_W, (TILE_W, TILE_H), hw),
                                ("end", 2 * TILE_W, (TILE_H, TILE_H), hy)):
        cols = slice(x0, x0 + res[0])
        ATLAS[rows, cols] = dilate(bake_tile(me, view, half, hy, c, "albedo", res))
        ATLAS_N[rows, cols] = dilate(bake_tile(me, view, half, hy, c, "normal", res))
    CARD_GEOM[si] = (c, hw, hy)


def save_rgba(name, px, noncolor=False):
    h, w, _ = px.shape
    img = bpy.data.images.new(name, w, h, alpha=True)
    if noncolor:
        img.colorspace_settings.name = 'Non-Color'
    img.pixels.foreach_set(np.clip(px, 0, 1).ravel())
    img.filepath_raw = os.path.join(TEX, name + ".png")
    img.file_format = 'PNG'
    img.save()
    return img


ATLAS_N[..., 3] = 1.0
CARD_ALB = save_rgba("needle_cards_albedo", ATLAS)
CARD_NRM = save_rgba("needle_cards_normal", ATLAS_N, noncolor=True)

mc, nt, bsdf = principled("NeedleCards", Roughness=0.78, **{"Specular IOR Level": 0.2})
ta = tex_node(nt, CARD_ALB)
tn = tex_node(nt, CARD_NRM, noncolor=True)
nm = nt.nodes.new("ShaderNodeNormalMap")
rnd = nt.nodes.new("ShaderNodeMath")
rnd.operation = 'ROUND'
# tone tint lives in COLOR_0 (exported via export_vertex_color='ACTIVE'); glTF/three multiply it in
nt.links.new(ta.outputs["Color"], bsdf.inputs["Base Color"])
nt.links.new(ta.outputs["Alpha"], rnd.inputs[0])
nt.links.new(rnd.outputs[0], bsdf.inputs["Alpha"])
nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
mc.use_backface_culling = False
M["cards"] = mc

CARD = {}
AW = TILE_W * 2 + TILE_H
WEB_TINT = {"inner": 0.22, "mid": 0.5, "outer": 0.85}  # no real-time AO: depth darkening is baked into the tint
CARD_SCALE = 1.18                                       # cards overlap more than needles do
for (si, tone) in SPRIG:
    c, hw, hh = CARD_GEOM[si]
    hue = Vector([TONES[tone][i] / TONES["outer"][i] for i in range(3)])  # keep each tone's hue shift
    tint = hue / hue[1] * WEB_TINT[tone]
    ut, us, ue = (0.0, TILE_W / AW), (TILE_W / AW, 2 * TILE_W / AW), (2 * TILE_W / AW, 1.0)
    v0, v1 = si / len(SHAPES), (si + 1) / len(SHAPES)  # rows stored bottom-up -> row si maps straight to v
    verts = [(c.x - hw, c.y - hh, c.z), (c.x + hw, c.y - hh, c.z), (c.x + hw, c.y + hh, c.z), (c.x - hw, c.y + hh, c.z),
             (c.x - hw, c.y, c.z - hh), (c.x + hw, c.y, c.z - hh), (c.x + hw, c.y, c.z + hh), (c.x - hw, c.y, c.z + hh),
             (c.x, c.y - hh, c.z - hh), (c.x, c.y + hh, c.z - hh), (c.x, c.y + hh, c.z + hh), (c.x, c.y - hh, c.z + hh)]
    verts = [tuple(v * CARD_SCALE for v in p) for p in verts]
    faces = [(0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11)]
    fuv = [tuple((u, v) for u, v in ((ut[0], v0), (ut[1], v0), (ut[1], v1), (ut[0], v1))),
           tuple((u, v) for u, v in ((us[0], v0), (us[1], v0), (us[1], v1), (us[0], v1))),
           tuple((u, v) for u, v in ((ue[0], v0), (ue[1], v0), (ue[1], v1), (ue[0], v1)))]
    CARD[(si, tone)] = with_mat(make_mesh(f"Card_{si}_{tone}", verts, faces, fuv, colors=[tint] * 12, smooth=False),
                                M["cards"])
    CARD[(si, tone)].use_fake_user = True
ORN_WEB = {k: (body_ball(me.name + "_web", me.materials[0].name and next(n for n, m in M.items() if m == me.materials[0]),
                         seg=24, flutes=12 if "Fluted" in me.name else 0, rings=14)
               if not me.name.startswith("Orn_Drop") else
               body_drop(me.name + "_web", next(n for n, m in M.items() if m == me.materials[0]), seg=16))
           for k, me in ORN.items()}
for me in ORN_WEB.values():
    me.use_fake_user = True


# --------------------------------------------------------------------------- save + export
log("save blend")
bpy.context.preferences.filepaths.save_version = 0  # no .blend1 backups next to deliverables
bpy.ops.file.pack_all()  # self-contained master: bark/card textures + reflection HDRI travel inside
if not BARE:
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "ikons_christmas_tree.blend"), compress=True)


def tris(me):
    return sum(len(p.vertices) - 2 for p in me.polygons)


def export_tree():
    """Web export: swap in card foliage + lighter ornament bodies, export, swap back."""
    swap = {}
    for k, me in SPRIG.items():
        swap[me] = CARD[k]
    for k, me in ORN.items():
        swap[me] = ORN_WEB[k]
    back = []
    for ob in C_TREE.all_objects:
        if ob.type == 'MESH' and ob.data in swap:
            back.append((ob, ob.data))
            ob.data = swap[ob.data]
    # real-time emissive levels (Cycles needs ~50 for small bulbs; three.js + bloom wants single digits)
    em_web = {"bulb_warm": 7.0, "bulb_gold": 6.0, "star": 0.04, "star_rays": 0.04, "star_amber": 0.7, "star_gem": 1.1}
    em_back = {}
    for k, v in em_web.items():
        sock = M[k].node_tree.nodes["Principled BSDF"].inputs["Emission Strength"]
        em_back[k] = sock.default_value
        sock.default_value = v
    # three.js sheen reads far stronger than Cycles' -> plain deep-red satin on the web
    vel = M["velvet"].node_tree.nodes["Principled BSDF"].inputs["Sheen Weight"]
    vel_back, vel.default_value = vel.default_value, 0.0
    bpy.ops.object.select_all(action='DESELECT')
    for ob in C_TREE.all_objects:
        ob.select_set(True)
    bpy.ops.export_scene.gltf(filepath=os.path.join(OUT, "ikons_christmas_tree.glb"), export_format='GLB',
                              use_selection=True, export_gpu_instances=True, export_extras=True,
                              export_yup=True, export_apply=True, export_cameras=False,
                              export_vertex_color='ACTIVE', export_image_format='WEBP', export_image_quality=92)
    for ob, me in back:
        ob.data = me
    for k, v in em_back.items():
        M[k].node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = v
    vel.default_value = vel_back


log("export glb")
export_tree()

# wish ornament template, own file
tmp = new_coll("WishTemplate")
w_root = add_obj("WishOrnaments", None, tmp)
w_root["templateRadius"] = R0
w_root["origin"] = "top of the wire loop; body hangs along -Y"
add_obj("WishCap", ORN_CAP, tmp, w_root)
bad = []
for k, v in enumerate(WISH_VARIANTS):
    me = v["build"]("Wish_" + v["name"])
    err = fit_error(me, v["tail"], v["clip"])
    if err > 0.04:
        bad.append((v["name"], round(err, 3)))
    ob = add_obj("Wish_" + v["name"], me, tmp, w_root, Matrix.Translation((0.12 * (k % 8), 0, -0.15 * (k // 8))))  # swatch sheet
    for key in ("family", "tail", "face", "clip"):
        ob[key] = v[key]
log(f"  wish variants: {len(WISH_VARIANTS)}  fit errors: {bad or 'none'}")
glow = M["bulb_warm"].node_tree.nodes["Principled BSDF"].inputs["Emission Strength"]
glow_back, glow.default_value = glow.default_value, 5.0  # web level (lit cabin windows, lantern flames)
bpy.ops.object.select_all(action='DESELECT')
for ob in tmp.all_objects:
    ob.select_set(True)
bpy.ops.export_scene.gltf(filepath=os.path.join(OUT, "ikons_wish_ornaments.glb"), export_format='GLB',
                          use_selection=True, export_extras=True, export_yup=True, export_apply=True,
                          export_cameras=False)
glow.default_value = glow_back
bpy.data.collections.remove(tmp)

# stats
inst = {}
for ob in C_TREE.all_objects:
    if ob.type == 'MESH':
        inst.setdefault(ob.data.name, [ob.data, 0])[1] += 1
stats = dict(
    meshes={k: dict(tris=tris(me), instances=n, total=tris(me) * n) for k, (me, n) in inst.items()},
    sprigs=len(sprig_inst), primaries=len(primaries), twigs=len(twigs), bulbs=len(bulbs),
    bows=len(bow_pos), static_ornaments=counts, wish_slots=len(wish),
)
stats["total_tris"] = sum(v["total"] for v in stats["meshes"].values())
stats["unique_tris"] = sum(v["tris"] for v in stats["meshes"].values())
with open(os.path.join(ROOT, "dist", "build_stats_web.json" if BARE else "build_stats.json"), "w") as fh:
    json.dump(stats, fh, indent=1)
log(f"done. total tris {stats['total_tris']:,}  unique {stats['unique_tris']:,}")
