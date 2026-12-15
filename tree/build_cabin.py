"""IKONS Christmas 2026 — the cabin around the tree.

Run:  blender -b --factory-startup -P tree/build_cabin.py
      (run tree/render_backdrop.py first when the outdoor scene changes: it renders the landscape layers)
Out:  site/public/models/cabin.glb  (+ dist/ikons_cabin.blend, textures in dist/cabin_textures/)

Blender Z-up, metres. The tree stands at TREE_POS. Named empties (Anchor_*) tell the website where the live
effects and props go. Seeded: same SEED -> same cabin.

Materials carry full PBR sets (albedo, tangent normal, roughness) generated in tree/cabin_textures.py: peeled
logs with knots/checks/draw-knife strokes, trowelled chinking, nailed floor boards, adze-hewn beams, fieldstone
with soot, split firewood with bark + end grain. Per-instance variation comes from UV offsets/flips/atlas rows
and vertex colours (tint, ambient occlusion, soot, charring). Meshes are joined per material on export.
"""
import bpy, bmesh, math, random, os, sys, json
import numpy as np
from mathutils import Vector, Matrix, noise

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cabin_textures as CT  # noqa: E402

ROOT = os.path.dirname(HERE)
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
LOG_R = 0.13          # nominal (window plane / anchors are derived from it)
LR = 0.122            # actual peeled-log radius
LOG_STEP = 0.262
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


def anchor(name, loc, rot_z=0.0):
    return add(name, None, Matrix.Translation(loc) @ Matrix.Rotation(rot_z, 4, 'Z'))


def smoothstep(a, b, x):
    t = min(max((x - a) / (b - a), 0.0), 1.0)
    return t * t * (3 - 2 * t)


# --------------------------------------------------------------------------- textures
def to_srgb(lin):
    lin = np.clip(lin, 0, 1)
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(lin, 1 / 2.4) - 0.055)


def half(a):
    h, w = a.shape[:2]
    return a[:h // 2 * 2, :w // 2 * 2].reshape(h // 2, 2, w // 2, 2, *a.shape[2:]).mean((1, 3))


def save(name, arr, alpha=None, noncolor=False, srgb_in=False, shrink=0):
    """arr: HxWx3, linear unless srgb_in/noncolor. Row 0 = top of the image."""
    for _ in range(shrink):
        arr = half(arr)
        alpha = half(alpha) if alpha is not None else None
    h, w = arr.shape[:2]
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


def texset(prefix, d, shrink_n=0, shrink_r=1, shrink_a=0):
    return dict(albedo=save(prefix + "_albedo", d["albedo"], shrink=shrink_a),
                normal=save(prefix + "_normal", d["normal"], noncolor=True, shrink=shrink_n),
                rough=save(prefix + "_rough", CT.pack_rough(d["rough"]), noncolor=True, shrink=shrink_r))


def load(name, noncolor=False):
    img = bpy.data.images.load(os.path.join(TEX, name))
    if noncolor:
        img.colorspace_settings.name = 'Non-Color'
    return img


print("textures", flush=True)
T_LOG = texset("log", CT.logs(), shrink_n=1)
T_CHINK = texset("chink", CT.chinking())
T_BOARD = texset("boards", CT.boards(), shrink_n=1)
T_HEWN = texset("hewn", CT.hewn(), shrink_n=1)
T_FIRE = texset("firewood", CT.firewood(), shrink_n=1)
T_STONE = texset("stone", CT.stone())
T_GROUT = texset("grout", CT.grout())
T_RUG = texset("rug", CT.nordic_rug(), shrink_n=2, shrink_a=0)
_kr = CT.knit()
_kg = CT.knit(base=(0.02, 0.075, 0.04))
KNIT_R = save("knit_red", _kr["albedo"])
KNIT_G = save("knit_green", _kg["albedo"])
KNIT_N = save("knit_normal", _kr["normal"], noncolor=True)
T_PAPER = texset("gift_paper", CT.wrap_paper())
fr_rgb, fr_a = CT.frost()
FROST = save("frost", fr_rgb, alpha=fr_a)
LAYOUT = json.load(open(os.path.join(TEX, "outdoor_layout.json")))
SKY_IMG = load("outdoor_sky.png")
GROUND_IMG = load("outdoor_ground.png")
CARDS_IMG = load("outdoor_cards.png")


# --------------------------------------------------------------------------- materials
def mat(name, color=(0.5, 0.5, 0.5), rough=0.6, metal=0.0, tex=None, nstr=1.0, emit=None, estr=0.0, alpha=None,
        vcol=False, double=False, spec=0.5):
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    b.inputs["Specular IOR Level"].default_value = spec
    base_sock = None
    if tex and tex.get("albedo"):
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = tex["albedo"]
        base_sock = t.outputs["Color"]
        if alpha == "tex":
            nt.links.new(t.outputs["Alpha"], b.inputs["Alpha"])
    if vcol:
        ca = nt.nodes.new("ShaderNodeVertexColor")
        ca.layer_name = "Col"
        if base_sock is None:
            base_sock = ca.outputs["Color"]
        else:
            mx = nt.nodes.new("ShaderNodeMix")
            mx.data_type = 'RGBA'
            mx.blend_type = 'MULTIPLY'
            mx.inputs[0].default_value = 1.0
            nt.links.new(base_sock, next(s for s in mx.inputs if s.identifier == 'A_Color'))
            nt.links.new(ca.outputs["Color"], next(s for s in mx.inputs if s.identifier == 'B_Color'))
            base_sock = next(s for s in mx.outputs if s.identifier == 'Result_Color')
    if base_sock is not None:
        nt.links.new(base_sock, b.inputs["Base Color"])
    if tex and tex.get("normal"):
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = tex["normal"]
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = nstr
        nt.links.new(t.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], b.inputs["Normal"])
    if tex and tex.get("rough"):
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = tex["rough"]
        sp = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(t.outputs["Color"], sp.inputs[0])
        nt.links.new(sp.outputs["Green"], b.inputs["Roughness"])
        nt.links.new(sp.outputs["Blue"], b.inputs["Metallic"])
    if emit is not None:
        b.inputs["Emission Color"].default_value = (*emit, 1)
        b.inputs["Emission Strength"].default_value = estr
    if isinstance(alpha, float):
        b.inputs["Alpha"].default_value = alpha
    m.use_backface_culling = not double
    return m


def unlit(name, img, clip=False):
    """KHR_materials_unlit (exporter: Mix(Is Camera Ray) -> Emission(colour)), optional alpha clip."""
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    t = nt.nodes.new("ShaderNodeTexImage")
    t.image = img
    t.extension = 'EXTEND'
    em = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(t.outputs["Color"], em.inputs["Color"])
    lp = nt.nodes.new("ShaderNodeLightPath")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mx = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Camera Ray"], mx.inputs[0])
    nt.links.new(tr.outputs[0], mx.inputs[1])
    nt.links.new(em.outputs[0], mx.inputs[2])
    if clip:
        rd = nt.nodes.new("ShaderNodeMath")
        rd.operation = 'ROUND'
        nt.links.new(t.outputs["Alpha"], rd.inputs[0])
        tr2 = nt.nodes.new("ShaderNodeBsdfTransparent")
        mx2 = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(rd.outputs[0], mx2.inputs[0])
        nt.links.new(tr2.outputs[0], mx2.inputs[1])
        nt.links.new(mx.outputs[0], mx2.inputs[2])
        nt.links.new(mx2.outputs[0], out.inputs["Surface"])
    else:
        nt.links.new(mx.outputs[0], out.inputs["Surface"])
    m.use_backface_culling = False
    return m


M = dict(
    log=mat("LogWall", tex=T_LOG, nstr=1.0, vcol=True),
    chink=mat("ChinkMortar", tex=T_CHINK, nstr=1.0),
    floor=mat("FloorBoards", tex=T_BOARD, nstr=0.8, vcol=True),
    ceiling=mat("CeilingBoards", tex=T_BOARD, nstr=0.8, vcol=True),
    hewn=mat("HewnWood", tex=T_HEWN, nstr=1.0),
    stone=mat("Fieldstone", tex=T_STONE, nstr=1.2, vcol=True),
    grout=mat("StoneGrout", tex=T_GROUT, nstr=1.0, vcol=True),
    firewood=mat("Firewood", tex=T_FIRE, nstr=1.0, vcol=True),
    embers=mat("Embers", color=(0.05, 0.02, 0.01), rough=0.9, emit=(1.0, 0.32, 0.06), estr=4.0),
    iron=mat("Iron", color=(0.025, 0.024, 0.023), rough=0.5, metal=0.85),
    glass=mat("WindowGlass", color=(0.6, 0.7, 0.8), rough=0.04, alpha=0.08),
    frost=mat("Frost", tex=dict(albedo=FROST), rough=0.6, alpha="tex", double=True, emit=(0.55, 0.62, 0.75), estr=0.12),
    snow=mat("SillSnow", color=(0.80, 0.84, 0.92), rough=0.65),
    rug=mat("NordicRug", tex=T_RUG, nstr=1.0, double=True),
    paper=mat("GiftPaper", tex=T_PAPER, nstr=0.8),
    ribbon_gold=mat("Ribbon_Gold", color=(0.80, 0.58, 0.26), rough=0.3, metal=0.6, double=True),
    ribbon_red=mat("Ribbon_Red", color=(0.28, 0.01, 0.018), rough=0.35, double=True),
    ribbon_cream=mat("Ribbon_Cream", color=(0.66, 0.60, 0.48), rough=0.35, double=True),
    knit_r=mat("Knit_Red", tex=dict(albedo=KNIT_R, normal=KNIT_N), rough=0.95),
    knit_g=mat("Knit_Green", tex=dict(albedo=KNIT_G, normal=KNIT_N), rough=0.95),
    cuff=mat("Cuff_Wool", color=(0.72, 0.69, 0.62), rough=1.0, tex=dict(normal=KNIT_N), nstr=0.6),
    candle=mat("CandleWax", color=(0.78, 0.70, 0.56), rough=0.45),
    flame=mat("LanternFlame", color=(0.0, 0.0, 0.0), rough=1.0, emit=(1.0, 0.55, 0.18), estr=6.0),
    sky=unlit("Outside_Sky", SKY_IMG),
    ground=unlit("Outside_Ground", GROUND_IMG),
    cards=unlit("Outside_Trees", CARDS_IMG, clip=True),
    glow=mat("Outside_Glow", color=(0, 0, 0), rough=1.0, emit=(1.0, 0.93, 0.80), estr=5.0),
    lampglow=mat("Outside_LampGlow", color=(0, 0, 0), rough=1.0, emit=(1.0, 0.62, 0.30), estr=7.0),
)
T_DWOOD = texset("decor_wood", CT.planed_wood(), shrink_n=0, shrink_r=1)
T_PLAID = texset("plaid", CT.plaid())
T_WICKER = texset("wicker", CT.wicker())
PRINTS = save("prints_albedo", CT.prints()["albedo"])
M.update(
    dwood=mat("Decor_Wood", tex=T_DWOOD, nstr=0.8, vcol=True),
    paint=mat("Decor_Paint", rough=0.62, vcol=True, double=True),
    gloss=mat("Decor_Gloss", rough=0.22, vcol=True),
    plaid=mat("Decor_Plaid", tex=T_PLAID, nstr=1.0, double=True),
    wicker=mat("Decor_Wicker", tex=T_WICKER, nstr=1.0),
    brass=mat("Decor_Brass", color=(0.62, 0.42, 0.17), rough=0.32, metal=1.0),
    dglass=mat("Decor_Glass", color=(0.85, 0.9, 0.88), rough=0.05, alpha=0.2),
    print=mat("Decor_Print", tex=dict(albedo=PRINTS), rough=0.6),
    lamp=mat("Glow_OilLamp", color=(0.0, 0.0, 0.0), rough=1.0, emit=(1.0, 0.62, 0.25), estr=6.0),
)
for k in ("glass", "frost", "dglass"):
    M[k].surface_render_method = 'BLENDED'


def mesh(name, verts, faces, uvs=None, cols=None, smooth=True, material=None, recalc=False):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], [tuple(f) for f in faces])
    if uvs is not None:  # per-vertex uvs
        uvl = me.uv_layers.new(name="UVMap")
        li = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", li)
        uvl.data.foreach_set("uv", np.asarray(uvs, np.float32)[li].ravel())
    if cols is not None:
        ca = me.color_attributes.new("Col", 'BYTE_COLOR', 'POINT')  # exported as normalised uint16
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
    """Accumulates geometry for one merged mesh (per-vertex uv + colour)."""

    def __init__(self):
        self.v, self.f, self.uv, self.c = [], [], [], []

    def quad_strip(self, rows, uvs, cols=None, flip=False):
        """rows: list of lists of points (same length); faces between consecutive rows."""
        o = len(self.v)
        n = len(rows[0])
        for i, row in enumerate(rows):
            for j, p in enumerate(row):
                self.v.append(Vector(p))
                self.uv.append(uvs[i][j])
                self.c.append(cols[i][j] if cols else (1, 1, 1))
        for i in range(len(rows) - 1):
            for j in range(n - 1):
                a = o + i * n + j
                self.f.append((a, a + n, a + n + 1, a + 1) if flip else (a, a + 1, a + n + 1, a + n))

    def box(self, x0, x1, y0, y1, z0, z1, uvscale=1.0, col=None, uvoff=(0, 0), vert=False):
        su, sv = uvscale if isinstance(uvscale, tuple) else (uvscale, uvscale)
        P = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
        F = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5), (3, 0, 4, 7)]
        for f in F:
            pts = [Vector(P[i]) for i in f]
            n = (pts[1] - pts[0]).cross(pts[2] - pts[0])
            ax = max(range(3), key=lambda i: abs(n[i]))
            a, b = [i for i in range(3) if i != ax]
            if ax != 2:  # side faces: u along the longer horizontal axis, v up
                a, b = (0 if ax == 1 else 1), 2
            if vert:  # grain runs up the piece
                a, b = (2, 0 if ax == 1 else 1) if ax != 2 else (1, 0)
            base = len(self.v)
            for p in pts:
                self.v.append(p)
                self.uv.append((p[a] * su + uvoff[0], p[b] * sv + uvoff[1]))
                self.c.append(col or (1, 1, 1))
            self.f.append(tuple(range(base, base + 4)))

    def cyl(self, a, b, r, sides=12, uvlen=1.2, caps=True, rfn=None, col=None, uvrect=None, cap_uv=None, seg_len=0.4):
        a, b = Vector(a), Vector(b)
        d = (b - a)
        L = d.length
        T = d.normalized()
        ref = UP if abs(T.z) < 0.9 else Vector((1, 0, 0))
        N = T.cross(ref).normalized()
        B = T.cross(N)
        segs = max(1, int(L / seg_len))
        o = len(self.v)
        u0, v0, du, dv = uvrect or (0, 0, 1, 1)
        for i in range(segs + 1):
            s = i / segs
            for k in range(sides + 1):
                ang = 2 * math.pi * k / sides
                rr = r * (rfn(s, ang) if rfn else 1)
                self.v.append(a + d * s + (N * math.cos(ang) + B * math.sin(ang)) * rr)
                self.uv.append((u0 + s * L / uvlen, v0 + dv * k / sides))
                self.c.append(col or (1, 1, 1))
        for i in range(segs):
            for k in range(sides):
                p = o + i * (sides + 1) + k
                self.f.append((p, p + 1, p + sides + 2, p + sides + 1))
        if caps:
            for end, s in ((a, 0), (b, 1)):
                c0 = len(self.v)
                cu, cv, cr = cap_uv(s) if cap_uv else (0.5, 0.5, 0.0)
                self.v.append(end)
                self.uv.append((cu, cv))
                self.c.append(col or (1, 1, 1))
                ring = []
                for k in range(sides):
                    ang = 2 * math.pi * k / sides
                    q = self.v[o + (0 if s == 0 else segs) * (sides + 1) + k]
                    self.v.append(q.copy())
                    self.uv.append((cu + math.cos(ang) * cr, cv + math.sin(ang) * cr))
                    self.c.append(col or (1, 1, 1))
                    ring.append(len(self.v) - 1)
                for k in range(sides):
                    f = (c0, ring[(k + 1) % sides], ring[k]) if s == 0 else (c0, ring[k], ring[(k + 1) % sides])
                    self.f.append(f)

    def blob(self, c, size, e=0.25, nu=10, nv=6, col=None, jitter=0.0, uvmode="sphere", uvs=1.0, uvoff=(0, 0),
             back_flat=None, nfreq=12, lon=None):
        """Rounded box / pebble (superellipsoid). uvmode 'planar_xz' / 'planar_yz' for stones."""
        o = len(self.v)
        sx, sy, sz = size
        ph = rng.random() * 9
        sg = lambda x: math.copysign(abs(x) ** e, x)
        for i in range(nv + 1):
            th = -math.pi / 2 + math.pi * i / nv
            for k in range(nu):
                fi = 2 * math.pi * k / nu if lon is None else lon[0] + (lon[1] - lon[0]) * k / (nu - 1)
                ct, st_ = math.cos(th), math.sin(th)
                cf, sf = math.cos(fi), math.sin(fi)
                p = Vector((sg(ct) * sg(cf) * sx / 2, sg(ct) * sg(sf) * sy / 2, sg(st_) * sz / 2))
                if jitter:
                    q = p * nfreq + Vector((ph, ph * 0.7, 0))
                    p *= 1 + jitter * (noise.noise(q) + 0.5 * noise.noise(q * 2.3))
                if back_flat is not None:  # flatten the half hidden in mortar
                    ax, sgn = back_flat
                    if p[ax] * sgn > 0:
                        p[ax] *= 0.35
                w = Vector(c) + p
                self.v.append(w)
                if uvmode == "planar_xz":
                    self.uv.append((w.x * uvs + uvoff[0], w.z * uvs + uvoff[1]))
                elif uvmode == "planar_yz":
                    self.uv.append((w.y * uvs + uvoff[0], w.z * uvs + uvoff[1]))
                elif uvmode == "planar_xy":
                    self.uv.append((w.x * uvs + uvoff[0], w.y * uvs + uvoff[1]))
                else:
                    self.uv.append((k / nu + ph, i / nv))
                self.c.append(col(w) if callable(col) else (col or (1, 1, 1)))
        for i in range(nv):
            for k in range(nu if lon is None else nu - 1):
                k2 = (k + 1) % nu
                a = o + i * nu
                b = o + (i + 1) * nu
                self.f.append((a + k, a + k2, b + k2, b + k))

    def extend(self, other, matrix=None):
        o = len(self.v)
        for p in other.v:
            self.v.append(matrix @ p if matrix else p)
        self.uv += other.uv
        self.c += other.c
        self.f += [tuple(i + o for i in f) for f in other.f]

    def build(self, name, material, smooth=True, cols=False, recalc=False, parent=ROOT_OB):
        me = mesh(name, self.v, self.f, self.uv, self.c if cols else None, smooth, material, recalc)
        return add(name, me, parent=parent)


def bevel_object(ob, offset, segments=1, weld=True, subdiv=0, displace=0.0, dfreq=6.0, angle=0.6):
    """Weld (keeping per-face UVs), bevel the sharp edges, optionally subdivide + displace (hand-made look)."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    if weld:
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    edges = [e for e in bm.edges if e.is_manifold and e.calc_face_angle(0) > angle]
    if offset > 0 and edges:
        bmesh.ops.bevel(bm, geom=edges, offset=offset, segments=segments, profile=0.5, affect='EDGES',
                        clamp_overlap=True)
    if subdiv:
        bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=subdiv, use_grid_fill=True)
    if displace:
        bm.normal_update()
        for v in bm.verts:
            n = noise.noise(v.co * dfreq + Vector((3.1, 1.7, 0.3)))
            n2 = noise.noise(v.co * dfreq * 3.1)
            v.co += v.normal * displace * (n + 0.35 * n2)
    bm.to_mesh(ob.data)
    bm.free()
    for p in ob.data.polygons:
        p.use_smooth = True
    ob.data.update()


# --------------------------------------------------------------------------- log walls
print("walls", flush=True)
ARC = math.radians(108)      # visible arc each side of the inward normal (the rest hides in the chinking)
ARC_N = 12
LOG_U = 2.9                  # metres of log per texture repeat


def wall_spans(lo, hi, holes, zc, pad):
    spans = [(lo, hi)]
    for a0, a1, z0, z1 in holes:
        if z0 - pad < zc < z1 + pad:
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
    return spans


def log_wall(axis, coord, lo, hi, holes, z_off, name, logs_b, chink_b):
    """Peeled logs along `axis` ('x' or 'y') at wall coordinate `coord`; holes = [(a0, a1, z0, z1)]."""
    sign = 1 if coord > 0 else -1
    inward = -sign  # direction (along the wall normal axis) toward the room
    logs = []
    i = 0
    while True:
        zc = LR * 0.92 + i * LOG_STEP + z_off
        if zc - LR > CEIL:
            break
        r = LR * rng.uniform(0.94, 1.07)
        logs.append(dict(zc=zc, r=r, spans=wall_spans(lo, hi, holes, zc, LR * 0.6), ph=rng.random() * 50,
                         row=rng.randrange(4), uoff=rng.random(), flip=rng.random() < 0.5,
                         tint=(rng.uniform(0.84, 1.12), rng.uniform(0.95, 1.04), rng.uniform(0.92, 1.06)),
                         bow=rng.uniform(-0.018, 0.018), taper=rng.uniform(-0.06, 0.06)))
        i += 1
    cpos = coord + sign * LOG_R * 0.5  # log centre plane

    def P(t, w, z):  # t along the wall, w toward the room from the centre plane
        if axis == 'x':
            return Vector((t, cpos + inward * w, z))
        return Vector((cpos + inward * w, t, z))

    span_len = hi - lo
    flip = (axis == 'x' and inward < 0) or (axis == 'y' and inward > 0)
    for L in logs:
        zc, r, ph = L["zc"], L["r"], L["ph"]
        for s0, s1 in L["spans"]:
            n_len = max(2, int((s1 - s0) / 0.2))
            rows, uvs, cols = [], [], []
            for k in range(n_len + 1):
                t = s0 + (s1 - s0) * k / n_len
                tt = (t - lo) / span_len
                rad = r * (1 + L["taper"] * (tt - 0.5) + 0.03 * noise.noise(Vector((t * 1.3, ph, 0.5)))
                           + 0.012 * noise.noise(Vector((t * 6.0, ph, 2.5))))
                sag = L["bow"] * math.sin(math.pi * tt)
                ao_end = 0.72 + 0.28 * smoothstep(0.0, 0.45, min(t - lo, hi - t) - 0.2)
                row, uv, cl = [], [], []
                u = (t / LOG_U + L["uoff"]) * (-1 if L["flip"] else 1)
                for j in range(ARC_N + 1):
                    a = -ARC + 2 * ARC * j / ARC_N
                    w = math.cos(a) * rad
                    z = zc + sag + math.sin(a) * rad * 0.97
                    row.append(P(t, w, z))
                    vv = (L["row"] + 0.02 + 0.96 * j / ARC_N) / 4
                    uv.append((u, 1 - vv))
                    shade = 0.8 + 0.2 * math.cos(a * 0.8)  # a little darker where it turns into the chinking
                    cl.append(tuple(c * ao_end * shade for c in L["tint"]))
                rows.append(row)
                uvs.append(uv)
                cols.append(cl)
            logs_b.quad_strip(rows, uvs, cols, flip=flip)
    # chinking between consecutive logs, a slightly concave trowelled strip
    for A, B in zip(logs[:-1], logs[1:]):
        spans = []
        for a0, a1 in A["spans"]:
            for b0, b1 in B["spans"]:
                s0, s1 = max(a0, b0), min(a1, b1)
                if s1 - s0 > 0.05:
                    spans.append((s0, s1))
        for s0, s1 in spans:
            n_len = max(2, int((s1 - s0) / 0.3))
            rows, uvs = [], []
            ang = math.radians(48)
            for k in range(n_len + 1):
                t = s0 + (s1 - s0) * k / n_len
                p0 = (math.cos(ang) * A["r"] * 0.9, A["zc"] + math.sin(ang) * A["r"] * 0.9)
                p2 = (math.cos(ang) * B["r"] * 0.9, B["zc"] - math.sin(ang) * B["r"] * 0.9)
                p1 = (0.03 + 0.01 * noise.noise(Vector((t * 2, A["ph"], 1))), (p0[1] + p2[1]) / 2)
                row, uv = [], []
                for j in range(5):
                    q = j / 4
                    w = (1 - q) ** 2 * p0[0] + 2 * (1 - q) * q * p1[0] + q * q * p2[0]
                    z = (1 - q) ** 2 * p0[1] + 2 * (1 - q) * q * p1[1] + q * q * p2[1]
                    row.append(P(t, w, z))
                    uv.append((t / 2.0, q))
                rows.append(row)
                uvs.append(uv)
            chink_b.quad_strip(rows, uvs, flip=flip)


LOGS_B, CHINK_B = Builder(), Builder()
log_wall('x', BACK_Y, -ROOM_X - 0.32, ROOM_X + 0.32, [(WIN["x0"], WIN["x1"], WIN["z0"], WIN["z1"]),
                                                     (FIRE["x0"] + 0.05, FIRE["x1"] - 0.05, -1, CEIL + 1)],
         0.0, "Wall_Back", LOGS_B, CHINK_B)
log_wall('y', -ROOM_X, FRONT_Y, BACK_Y + 0.32, [], LOG_STEP / 2, "Wall_Left", LOGS_B, CHINK_B)
log_wall('y', ROOM_X, FRONT_Y, BACK_Y + 0.32, [], LOG_STEP / 2, "Wall_Right", LOGS_B, CHINK_B)
# backing behind the logs (never seen, but keeps light from leaking through any crack)
bk = Builder()
for (bx0, bx1, bz0, bz1) in ((-ROOM_X - 0.4, WIN["x0"] - 0.1, 0, CEIL), (WIN["x1"] + 0.1, ROOM_X + 0.4, 0, CEIL),
                           (WIN["x0"] - 0.1, WIN["x1"] + 0.1, 0, WIN["z0"] - 0.08),
                           (WIN["x0"] - 0.1, WIN["x1"] + 0.1, WIN["z1"] + 0.1, CEIL)):
    bk.box(bx0, bx1, BACK_Y + 0.26, BACK_Y + 0.3, bz0, bz1, 1)
bk.box(-ROOM_X - 0.3, -ROOM_X - 0.26, FRONT_Y, BACK_Y + 0.3, 0, CEIL, 1)
bk.box(ROOM_X + 0.26, ROOM_X + 0.3, FRONT_Y, BACK_Y + 0.3, 0, CEIL, 1)
CHINK_B.extend(bk)
LOGS_B.build("LogWalls", M["log"], cols=True)
CHINK_B.build("Chinking", M["chink"], smooth=True)

# floor + ceiling: subdivided so vertex colour can carry AO against the walls and a worn path
print("floor", flush=True)
fl = Builder()
xs = np.linspace(-ROOM_X - 0.2, ROOM_X + 0.2, 33)
ys = np.linspace(FRONT_Y - 4, BACK_Y + 0.2, 41)
rows, uvs, cols = [], [], []
for y in ys:
    row, uv, cl = [], [], []
    for x in xs:
        d_wall = min(ROOM_X - abs(x), BACK_Y - y)
        ao = 0.62 + 0.38 * smoothstep(0.0, 0.7, d_wall)
        path = math.exp(-((x - 0.6) / 1.1) ** 2) * smoothstep(-3.5, -0.5, y) * (1 - smoothstep(1.0, 1.8, y))
        dust = 0.93 + 0.07 * noise.noise(Vector((x * 0.6, y * 0.6, 4.0)))
        k = ao * dust * (1 + 0.10 * path)
        row.append((x, y, 0.0))
        uv.append((x / 3.0, y / 3.0))
        cl.append((k, k * 0.985, k * 0.97))
    rows.append(row)
    uvs.append(uv)
    cols.append(cl)
fl.quad_strip(rows, uvs, cols)
fl.build("Floor", M["floor"], smooth=False, cols=True)

ce = Builder()
xs = np.linspace(-ROOM_X - 0.2, ROOM_X + 0.2, 17)
ys = np.linspace(FRONT_Y - 4, BACK_Y + 0.2, 21)
rows, uvs, cols = [], [], []
for y in ys[::-1]:
    row, uv, cl = [], [], []
    for x in xs:
        d_wall = min(ROOM_X - abs(x), BACK_Y - y)
        k = 0.55 * (0.7 + 0.3 * smoothstep(0, 0.8, d_wall))
        row.append((x, y, CEIL))
        uv.append((y / 3.0 + 0.37, x / 3.0))  # boards run across the room
        cl.append((k, k, k))
    rows.append(row)
    uvs.append(uv)
    cols.append(cl)
ce.quad_strip(rows, uvs, cols)
ce.build("Ceiling", M["ceiling"], smooth=False, cols=True)

hw = Builder()  # hewn beams + rafters across the ceiling
for i, yb in enumerate((-2.2, -0.2, 1.8)):
    hw.box(-ROOM_X - 0.1, ROOM_X + 0.1, yb - 0.115, yb + 0.115, CEIL - 0.27, CEIL + 0.01, (1 / 2.2, 1 / 1.1),
           uvoff=(rng.random(), rng.random()))
beams = hw.build("Beams", M["hewn"], smooth=True)
bevel_object(beams, 0.018, 2, subdiv=0)

# --------------------------------------------------------------------------- fireplace
print("fireplace", flush=True)
FX0, FX1, FY = FIRE["x0"], FIRE["x1"], FIRE["front"]
OX0, OX1, OZ0, OZ1 = FIRE["ox0"], FIRE["ox1"], FIRE["oz0"], FIRE["oz1"]
HEARTH_Y, HEARTH_Z = 1.42, 0.16
STONE_COLS = [(0.30, 0.285, 0.26), (0.38, 0.35, 0.30), (0.22, 0.22, 0.225), (0.36, 0.29, 0.21), (0.44, 0.42, 0.38),
              (0.27, 0.245, 0.21), (0.25, 0.26, 0.29), (0.42, 0.33, 0.25), (0.17, 0.165, 0.16), (0.33, 0.31, 0.27)]
OPEN_C = Vector(((OX0 + OX1) / 2, FY, (OZ0 + OZ1) / 2))


def soot_at(p):
    """0..1 soot from the firebox mouth (strong just above the opening, rising with the smoke)."""
    if OX0 - 0.04 < p.x < OX1 + 0.04 and p.y > FY + 0.035 and p.z < OZ1 + 0.12:
        return 0.93  # inside the firebox
    dx = max(abs(p.x - OPEN_C.x) - (OX1 - OX0) / 2, 0.0)
    dz_above = p.z - OZ1
    if dz_above > -0.02:
        s = math.exp(-dx / 0.09) * math.exp(-max(dz_above, 0) / 0.28)
    else:
        s = math.exp(-dx / 0.05) * 0.6
    s *= 0.8 + 0.2 * noise.noise(p * 7.0)
    return min(max(s, 0.0), 1.0)


def stone_col_fn(base):
    def f(p):
        s = soot_at(p)
        k = 1 - 0.88 * s
        return (base[0] * k, base[1] * k, base[2] * k)
    return f


def stone_col():
    c = rng.choice(STONE_COLS)
    j = rng.uniform(0.75, 1.2)
    return tuple(min(1, x * j) for x in c)


core = Builder()  # mortar behind the stones, leaving the firebox open
for args in ((FX0 + 0.02, OX0 - 0.03, FY + 0.03, BACK_Y + 0.05, HEARTH_Z, CEIL),
             (OX1 + 0.03, FX1 - 0.02, FY + 0.03, BACK_Y + 0.05, HEARTH_Z, CEIL),
             (OX0 - 0.03, OX1 + 0.03, FY + 0.03, BACK_Y + 0.05, OZ1 + 0.1, CEIL),
             (OX0 - 0.03, OX1 + 0.03, FY + 0.25, BACK_Y + 0.05, HEARTH_Z, OZ1 + 0.1),
             (FX0 - 0.19, FX1 + 0.19, HEARTH_Y + 0.01, FY + 0.1, 0.0, HEARTH_Z - 0.035)):
    core.box(*args, 2.0, uvoff=(rng.random(), rng.random()))
core.c = [stone_col_fn((0.42, 0.40, 0.37))(p) for p in core.v]
# ash bed on the firebox floor
ash = Builder()
ash.blob((OPEN_C.x, FY + 0.12, OZ0 - 0.005), (OX1 - OX0 - 0.04, 0.32, 0.035), e=0.5, nu=16, nv=5, jitter=0.12,
         uvmode="planar_xy", uvs=2.0, col=(0.36, 0.34, 0.32), nfreq=9)
core.extend(ash)
core.build("Chimney_Mortar", M["grout"], smooth=False, cols=True)

stones = Builder()


def clip_poly(poly, a, n, off=0.0):
    """Keep the part of convex polygon `poly` where (p - a) . n >= off (Sutherland-Hodgman)."""
    out = []
    m = len(poly)
    for i in range(m):
        p, q = poly[i], poly[(i + 1) % m]
        dp = (p[0] - a[0]) * n[0] + (p[1] - a[1]) * n[1] - off
        dq = (q[0] - a[0]) * n[0] + (q[1] - a[1]) * n[1] - off
        if dp >= 0:
            out.append(p)
        if (dp >= 0) != (dq >= 0):
            t = dp / (dp - dq)
            out.append((p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t))
    return out


def rubble(rect, spacing, holes=(), seed=0):
    """Random-rubble masonry layout: Voronoi cells of jittered seeds inside rect (u0, u1, w0, w1), cells that touch a
    hole (u0, u1, w0, w1) are cut straight along the hole's nearest side. Returns convex polygons."""
    g = random.Random(seed)
    u0, u1, w0, w1 = rect
    pts = []
    tries = 0
    while tries < 4000:
        tries += 1
        p = (g.uniform(u0 - 0.05, u1 + 0.05), g.uniform(w0 - 0.05, w1 + 0.05))
        if any(h[0] - 0.01 < p[0] < h[1] + 0.01 and h[2] - 0.01 < p[1] < h[3] + 0.01 for h in holes):
            continue
        r = spacing * (0.75 + 0.6 * (noise.noise(Vector((p[0] * 2.3, p[1] * 2.3, seed))) * 0.5 + 0.5))
        if all((p[0] - q[0]) ** 2 + ((p[1] - q[1]) * 1.25) ** 2 > r * r for q in pts):
            pts.append(p)
    cells = []
    for i, p in enumerate(pts):
        poly = [(u0, w0), (u1, w0), (u1, w1), (u0, w1)]
        for j, q in enumerate(pts):
            if i == j or abs(q[0] - p[0]) > spacing * 3 or abs(q[1] - p[1]) > spacing * 3:
                continue
            mid = ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)
            poly = clip_poly(poly, mid, (p[0] - q[0], (p[1] - q[1]) * 1.25 ** 2))
            if len(poly) < 3:
                break
        for h in holes:
            if len(poly) < 3:
                break
            if max(q[0] for q in poly) <= h[0] or min(q[0] for q in poly) >= h[1] or \
                    max(q[1] for q in poly) <= h[2] or min(q[1] for q in poly) >= h[3]:
                continue  # cell does not reach the hole
            sides = [(h[0] - p[0], (h[0], 0), (-1, 0)), (p[0] - h[1], (h[1], 0), (1, 0)),
                     (p[1] - h[3], (0, h[3]), (0, 1)), (h[2] - p[1], (0, h[2]), (0, -1))]
            _, a_, n_ = max(sides, key=lambda t: t[0])
            poly = clip_poly(poly, a_, n_)
        if len(poly) >= 3:
            cells.append(poly)
    return cells


def inset(poly, gap):
    m = len(poly)
    out = poly
    for i in range(m):
        a_, b_ = poly[i], poly[(i + 1) % m]
        ex, ey = b_[0] - a_[0], b_[1] - a_[1]
        L = math.hypot(ex, ey) + 1e-9
        out = clip_poly(out, a_, (-ey / L, ex / L), gap)  # polygons are CCW: inward normal = left of edge
        if len(out) < 3:
            return []
    return out


def ccw(poly):
    area = sum(poly[i][0] * poly[(i + 1) % len(poly)][1] - poly[(i + 1) % len(poly)][0] * poly[i][1] for i in range(len(poly)))
    return poly if area > 0 else poly[::-1]


def lay_stone(b, poly, to3d, outward, depth, col, uvoff, prof=None, nout=12, ph=0.0, rough=1.0):
    """Pillowy fieldstone from a convex 2D outline. to3d(u, w, h) -> Vector; h = protrusion from the mortar."""
    poly = ccw(poly)
    per = [math.hypot(poly[(i + 1) % len(poly)][0] - poly[i][0], poly[(i + 1) % len(poly)][1] - poly[i][1])
           for i in range(len(poly))]
    tot = sum(per)
    outline = []
    for k in range(nout):  # resample the outline evenly, round the corners a touch
        d = tot * k / nout
        i = 0
        while d > per[i]:
            d -= per[i]
            i += 1
        t = d / per[i]
        p, q = poly[i], poly[(i + 1) % len(poly)]
        outline.append((p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t))
    cu = sum(p[0] for p in outline) / nout
    cw = sum(p[1] for p in outline) / nout
    outline = [(cu + (u - cu) * 0.85 + (sum(o[0] for o in outline[max(0, k - 1):k + 2]) / len(outline[max(0, k - 1):k + 2]) - cu) * 0.15,
                cw + (w - cw) * 0.85 + (sum(o[1] for o in outline[max(0, k - 1):k + 2]) / len(outline[max(0, k - 1):k + 2]) - cw) * 0.15)
               for k, (u, w) in enumerate(outline)]
    prof = prof or [(1.0, -0.25), (0.97, 0.5), (0.86, 0.82), (0.5, 0.97)]
    rows = []
    for s_, hh in prof:
        row = []
        for (u, w) in outline:
            uu, ww = cu + (u - cu) * s_, cw + (w - cw) * s_
            n1 = noise.noise(Vector((uu * 9 + ph, ww * 9, ph * 0.3)))
            n2 = noise.noise(Vector((uu * 23, ww * 23 + ph, 1.7)))
            h = depth * (hh + (0.22 * n1 + 0.08 * n2) * rough * (0.3 + 0.7 * min(hh + 0.15, 1)))
            row.append((uu, ww, h))
        rows.append(row)
    o = len(b.v)
    n = nout
    for row in rows:
        for (u, w, h) in row:
            p3 = to3d(u, w, h)
            b.v.append(p3)
            b.uv.append((u * 1.6 + uvoff[0], w * 1.6 + uvoff[1]))
            b.c.append(col(p3))
    ctr = to3d(cu, cw, depth * (1.0 + 0.1 * noise.noise(Vector((cu * 9 + ph, cw * 9, 0.0)))))
    ci = len(b.v)
    b.v.append(ctr)
    b.uv.append((cu * 1.6 + uvoff[0], cw * 1.6 + uvoff[1]))
    b.c.append(col(ctr))
    faces = []
    for r in range(len(rows) - 1):
        for k in range(n):
            a_ = o + r * n + k
            b2 = o + r * n + (k + 1) % n
            faces.append((a_, b2, b2 + n, a_ + n))
    last = o + (len(rows) - 1) * n
    for k in range(n):
        faces.append((last + k, last + (k + 1) % n, ci))
    # orient: the cap must face `outward`
    f0 = faces[-1]
    nrm = (b.v[f0[1]] - b.v[f0[0]]).cross(b.v[f0[2]] - b.v[f0[1]])
    if nrm.dot(outward) < 0:
        faces = [tuple(reversed(f)) for f in faces]
    b.f += faces


def face_stones(rect, spacing, holes, to3d, outward, depth=(0.04, 0.07), gap=(0.006, 0.012), seed=0, cols=None,
                prof=None, rough=1.0):
    for poly in rubble(rect, spacing, holes, seed):
        ip = inset(ccw(poly), rng.uniform(*gap))
        if len(ip) < 3:
            continue
        area = abs(sum(ip[i][0] * ip[(i + 1) % len(ip)][1] - ip[(i + 1) % len(ip)][0] * ip[i][1] for i in range(len(ip)))) / 2
        if area < 0.0025:
            continue
        base = cols() if cols else stone_col()
        lay_stone(stones, ip, to3d, outward, rng.uniform(*depth) * (0.8 + 0.6 * min(area / 0.06, 1)),
                  stone_col_fn(base), (rng.random(), rng.random()), prof=prof, ph=rng.random() * 50, rough=rough)


MORTAR_Y = FY + 0.03
LINTEL = (OX0 - 0.12, OX1 + 0.12, OZ1 + 0.005, OZ1 + 0.175)
OPENING = (OX0 - 0.03, OX1 + 0.03, HEARTH_Z - 0.1, OZ1 + 0.005)
# chimney breast front (u = x, w = z), stones stand proud toward the room (-y)
face_stones((FX0, FX1, HEARTH_Z, CEIL), 0.15, (OPENING, LINTEL), lambda u, w, h: Vector((u, MORTAR_Y - h, w)),
            Vector((0, -1, 0)), seed=11)
lay_stone(stones, [(LINTEL[0], LINTEL[2]), (LINTEL[1], LINTEL[2]), (LINTEL[1] - 0.01, LINTEL[3]), (LINTEL[0] + 0.02, LINTEL[3] - 0.01)],
          lambda u, w, h: Vector((u, MORTAR_Y - h, w)), Vector((0, -1, 0)), 0.085, stone_col_fn((0.40, 0.37, 0.32)),
          (0.3, 0.2), nout=24, ph=3.0, rough=0.6)
# side returns (u = y, w = z)
face_stones((FY + 0.03, BACK_Y, HEARTH_Z, CEIL), 0.13, (), lambda u, w, h: Vector((FX0 + 0.02 - h, u, w)),
            Vector((-1, 0, 0)), seed=12)
face_stones((FY + 0.03, BACK_Y, HEARTH_Z, CEIL), 0.13, (), lambda u, w, h: Vector((FX1 - 0.02 + h, u, w)),
            Vector((1, 0, 0)), seed=13)
# firebox lining: small, soot-black stones
dark = lambda: (0.06, 0.055, 0.05)
face_stones((OX0 - 0.03, OX1 + 0.03, OZ0 - 0.02, OZ1 + 0.1), 0.09, (), lambda u, w, h: Vector((u, FY + 0.25 - h, w)),
            Vector((0, -1, 0)), depth=(0.02, 0.035), gap=(0.008, 0.012), seed=14, cols=dark)
face_stones((FY + 0.03, FY + 0.25, OZ0 - 0.02, OZ1 + 0.1), 0.08, (), lambda u, w, h: Vector((OX0 - 0.03 + h, u, w)),
            Vector((1, 0, 0)), depth=(0.015, 0.03), gap=(0.008, 0.012), seed=15, cols=dark)
face_stones((FY + 0.03, FY + 0.25, OZ0 - 0.02, OZ1 + 0.1), 0.08, (), lambda u, w, h: Vector((OX1 + 0.03 - h, u, w)),
            Vector((-1, 0, 0)), depth=(0.015, 0.03), gap=(0.008, 0.012), seed=16, cols=dark)
# raised hearth: flagstones on top, small stones on the front and ends
HZ = HEARTH_Z - 0.035
FLAG = [(1.0, -0.4), (0.98, 0.6), (0.92, 0.93), (0.5, 1.0)]
face_stones((FX0 - 0.2, FX1 + 0.2, HEARTH_Y, FY + 0.1), 0.24, (), lambda u, w, h: Vector((u, w, HZ + h)),
            Vector((0, 0, 1)), depth=(0.022, 0.03), gap=(0.005, 0.009), seed=17, prof=FLAG, rough=0.25)
face_stones((FX0 - 0.2, FX1 + 0.2, 0.0, HZ), 0.075, (), lambda u, w, h: Vector((u, HEARTH_Y + 0.01 - h, w)),
            Vector((0, -1, 0)), depth=(0.02, 0.035), seed=18)
for xe, sg_ in ((FX0 - 0.2, -1), (FX1 + 0.2, 1)):
    face_stones((HEARTH_Y, FY + 0.1, 0.0, HZ), 0.075, (), lambda u, w, h, xe=xe, sg_=sg_: Vector((xe - sg_ * 0.01 + sg_ * h, u, w)),
                Vector((sg_, 0, 0)), depth=(0.02, 0.035), seed=19 + (sg_ > 0))
stones.build("Chimney_Stones", M["stone"], cols=True)

# grate + andirons
gr = Builder()
for i in range(6):
    xg = OX0 + 0.12 + i * (OX1 - OX0 - 0.24) / 5
    gr.cyl((xg, FY + 0.02, OZ0 + 0.06), (xg, FY + 0.28, OZ0 + 0.06), 0.008, 6, caps=False)
gr.cyl((OX0 + 0.1, FY + 0.06, OZ0 + 0.06), (OX1 - 0.1, FY + 0.06, OZ0 + 0.06), 0.01, 6)
gr.cyl((OX0 + 0.1, FY + 0.25, OZ0 + 0.06), (OX1 - 0.1, FY + 0.25, OZ0 + 0.06), 0.01, 6)
for xa in (OX0 + 0.14, OX1 - 0.14):  # andirons: leg + upright with a ball finial
    gr.cyl((xa, FY + 0.25, OZ0), (xa, FY - 0.06, OZ0 + 0.02), 0.012, 6)
    gr.cyl((xa, FY - 0.06, OZ0), (xa, FY - 0.06, OZ0 + 0.22), 0.014, 8)
    gr.blob((xa, FY - 0.06, OZ0 + 0.245), (0.05, 0.05, 0.05), e=1.0, nu=10, nv=6)
gr.build("Grate", M["iron"])

# --------------------------------------------------------------------------- firewood (fire logs + woodpile)
# atlas rows (v from top): pine bark 0..0.25, birch 0.25..0.5, split face 0.5..0.75, end grain disks 0.75..1
BARK_ROWS = {"pine": (0.75, 0.25), "birch": (0.5, 0.25)}
SPLIT_ROW = (0.25, 0.25)


def end_disk(i):
    return ((i % 8) * 0.125 + 0.0625, 0.125, 0.058)  # centre u, v (from the bottom), radius in u (v radius = 2x)


def split_piece(b, base, axis_len, R, kind, bark, disk, col=(1, 1, 1), rot=0.0):
    """Split firewood lying along +Y from `base`: kind 'round' | 'half' | 'quarter'. Bark on the arc, split faces
    flat, end grain on both ends (mapped into an end-grain disk of the atlas)."""
    a0, a1 = {"round": (0, 2 * math.pi), "half": (0, math.pi), "quarter": (0, math.pi / 2)}[kind]
    a0 += rot
    a1 += rot
    n_arc = {"round": 12, "half": 8, "quarter": 5}[kind]
    prof = []  # (x, z, part) points around the section, starting at the pith
    for k in range(n_arc + 1):
        a = a0 + (a1 - a0) * k / n_arc
        rr = R * (1 + 0.05 * math.sin(a * 5 + R * 40))
        prof.append((math.cos(a) * rr, math.sin(a) * rr))
    closed = kind == "round"
    if closed:
        prof = prof[:-1]
    n_len = 4
    bu, bv = BARK_ROWS[bark]
    ph = rng.random() * 10
    dc_u, dc_v, dr = end_disk(disk)

    def P(s, x, z):
        wob = 1 + 0.04 * noise.noise(Vector((s * 3, ph, x * 5)))
        return Vector((base.x + x * wob, base.y + s * axis_len, base.z + z * wob))

    # bark arc
    vtop = 1.0 if bark == "pine" else 0.75
    rows, uvs, cols = [], [], []
    arc = prof + ([prof[0]] if closed else [])
    for i in range(n_len + 1):
        s = i / n_len
        rows.append([P(s, x, z) for x, z in arc])
        uvs.append([(ph + s * axis_len / 0.9, vtop - 0.25 * (0.02 + 0.96 * j / (len(arc) - 1))) for j in range(len(arc))])
        cols.append([col] * len(arc))
    b.quad_strip(rows, uvs, cols, flip=True)
    if not closed:  # split faces: pith -> first arc point, last arc point -> pith
        for (x0, z0), (x1, z1) in (((0.0, 0.0), prof[0]), (prof[-1], (0.0, 0.0))):
            rows, uvs, cols = [], [], []
            for i in range(n_len + 1):
                s = i / n_len
                rows.append([P(s, x0, z0), P(s, x1, z1)])
                uvs.append([(ph * 0.3 + s * axis_len / 0.9, 0.48), (ph * 0.3 + s * axis_len / 0.9, 0.27)])
                cols.append([col, col])
            b.quad_strip(rows, uvs, cols, flip=True)
    # end caps (fan from the pith)
    ring = prof if closed else [(0.0, 0.0)] + prof
    for s, flip in ((0.0, True), (1.0, False)):
        o = len(b.v)
        cx_, cz_ = (0.0, 0.0)
        b.v.append(P(s, cx_, cz_))
        b.uv.append((dc_u, dc_v))
        b.c.append(col)
        for x, z in ring:
            b.v.append(P(s, x, z))
            b.uv.append((dc_u + x / R * dr, dc_v + z / R * dr * 2))
            b.c.append(col)
        n = len(ring)
        for k in range(n if closed else n - 1):
            f = (o, o + 1 + k, o + 1 + (k + 1) % n)
            b.f.append(f if flip else (f[0], f[2], f[1]))


fw = Builder()
cxm = (OX0 + OX1) / 2
for (a, bpt, r, kind) in (((cxm - 0.30, FY + 0.12, OZ0 + 0.12), (cxm + 0.28, FY + 0.20, OZ0 + 0.13), 0.055, "round"),
                          ((cxm - 0.26, FY + 0.24, OZ0 + 0.13), (cxm + 0.30, FY + 0.16, OZ0 + 0.12), 0.05, "round"),
                          ((cxm - 0.12, FY + 0.10, OZ0 + 0.20), (cxm + 0.10, FY + 0.26, OZ0 + 0.27), 0.045, "half")):
    tmp = Builder()
    L = (Vector(bpt) - Vector(a)).length
    split_piece(tmp, Vector((0, 0, 0)), L, r, kind, "pine", rng.randrange(8), rot=rng.random() * 6)
    d = (Vector(bpt) - Vector(a)).normalized()
    m = Matrix.Translation(a) @ d.to_track_quat('Y', 'Z').to_matrix().to_4x4()
    for i, p in enumerate(tmp.v):  # charring: black underneath, glowing-grey ash on top
        up = p.z / r
        k = 0.10 + 0.22 * max(up, 0)
        tmp.c[i] = (k * 1.05, k, k * 0.95)
    fw.extend(tmp, m)
em = Builder()
em.blob((cxm, FY + 0.18, OZ0 + 0.075), (OX1 - OX0 - 0.2, 0.26, 0.05), e=0.6, nu=16, nv=4, jitter=0.15)
em.build("Embers", M["embers"])
anchor("Anchor_Fire", Vector((cxm, FY + 0.18, OZ0 + 0.1)))

# woodpile on the floor right of the hearth: split pieces stacked with their end grain to the room
WP_X0, WP_X1 = FX1 + 0.27, ROOM_X - 0.3
wy0 = FY - 0.42
zrow = 0.0
for row in range(6):
    x = WP_X0 + (0.03 if row % 2 else 0.0)
    maxh = 0
    while x < WP_X1 - 0.08:
        kind = rng.choice(["quarter", "half", "half", "round", "quarter"])
        R = rng.uniform(0.07, 0.10) if kind != "round" else rng.uniform(0.045, 0.06)
        bark = "birch" if rng.random() < 0.25 else "pine"
        Lw = rng.uniform(0.40, 0.48)
        w_piece = R * (2 if kind != "quarter" else 1.2)
        rot = {"round": 0, "half": rng.choice([0, math.pi]), "quarter": rng.choice([0, 1, 2, 3]) * math.pi / 2}[kind]
        if kind == "half":
            rot = math.pi if rng.random() < 0.6 else 0  # mostly flat side down
        base = Vector((x + w_piece / 2, wy0 + rng.uniform(-0.03, 0.03), zrow + R * (0.55 if kind != "round" else 1.0)))
        if base.z + R > 0.75:
            break
        tone = rng.uniform(0.85, 1.1)
        split_piece(fw, base, Lw, R, kind, bark, rng.randrange(8), col=(tone, tone, tone), rot=rot)
        x += w_piece + rng.uniform(0.0, 0.015)
        maxh = max(maxh, R * (1.1 if kind != "round" else 2.0))
    zrow += maxh * 0.92
fw.build("Firewood", M["firewood"], cols=True)

# mantel beam: hand-hewn, bevelled, slightly irregular
MANTEL_TOP = 1.33
mb = Builder()
mb.box(FX0 - 0.12, FX1 + 0.12, FY - 0.20, FY + 0.02, 1.18, MANTEL_TOP, (1 / 2.2, 1 / 1.1), uvoff=(0.13, 0.4))
mant = mb.build("Mantel", M["hewn"], smooth=True)
bevel_object(mant, 0.02, 2, subdiv=3, displace=0.004, dfreq=5)
anchor("Anchor_Garland_L", Vector((FX0 - 0.10, FY - 0.17, MANTEL_TOP)))
anchor("Anchor_Garland_R", Vector((FX1 + 0.10, FY - 0.17, MANTEL_TOP)))
anchor("Anchor_Wreath", Vector(((FX0 + FX1) / 2, FY - 0.08, 2.05)))
cb = Builder()
for i, dx in enumerate((-0.62, -0.50, 0.55)):
    h = (0.24, 0.16, 0.20)[i]
    cx0 = (FX0 + FX1) / 2 + dx
    ph = rng.random() * 9
    cb.cyl((cx0, FY - 0.10, MANTEL_TOP), (cx0, FY - 0.10, MANTEL_TOP + h), 0.035, 18, uvlen=0.3, seg_len=0.03,
           rfn=lambda s, a, ph=ph: 1 + (0.05 * max(0, math.sin(a * 3 + ph)) * smoothstep(0.55, 1.0, s)))
    anchor(f"Anchor_Candle_{i}", Vector((cx0, FY - 0.10, MANTEL_TOP + h + 0.018)))
cb.build("Candles", M["candle"])

# hearth tool set (iron): stand, poker, shovel, brush
tl = Builder()
TX, TY = FX1 + 0.08, HEARTH_Y + 0.14
tz = HEARTH_Z
tl.blob((TX, TY, tz + 0.012), (0.17, 0.17, 0.024), e=0.4, nu=14, nv=4)
tl.cyl((TX, TY, tz), (TX, TY, tz + 0.72), 0.011, 8, caps=False)
tl.blob((TX, TY, tz + 0.74), (0.05, 0.05, 0.05), e=1.0, nu=10, nv=6)
tl.cyl((TX - 0.07, TY, tz + 0.66), (TX + 0.07, TY, tz + 0.66), 0.006, 6)
for k, (dx_, kind) in enumerate(((-0.06, "poker"), (0.0, "shovel"), (0.06, "brush"))):
    x_ = TX + dx_
    tl.cyl((x_, TY + 0.012, tz + 0.66), (x_ + 0.01, TY + 0.03, tz + 0.06), 0.006, 6)
    tl.blob((x_, TY + 0.01, tz + 0.69), (0.03, 0.012, 0.045), e=0.8, nu=8, nv=4)
    if kind == "poker":
        tl.cyl((x_ + 0.01, TY + 0.03, tz + 0.06), (x_ + 0.03, TY + 0.03, tz + 0.03), 0.006, 6)
    elif kind == "shovel":
        tl.box(x_ - 0.04, x_ + 0.05, TY + 0.025, TY + 0.033, tz + 0.005, tz + 0.1)
    else:
        tl.cyl((x_ + 0.01, TY + 0.03, tz + 0.08), (x_ + 0.01, TY + 0.03, tz + 0.005), 0.025, 10)
tl.build("HearthTools", M["iron"])

# --------------------------------------------------------------------------- window
print("window", flush=True)
X0, X1, Z0, Z1 = WIN["x0"], WIN["x1"], WIN["z0"], WIN["z1"]
WY = BACK_Y + LOG_R  # glass plane in the middle of the log wall
fr = Builder()
cw, dpt = 0.11, 0.36
HU = (1 / 2.2, 1 / 1.1)  # hewn atlas is 2:1
fr.box(X0 - cw, X0, BACK_Y - 0.06, BACK_Y + dpt, Z0 - 0.04, Z1 + cw, HU, uvoff=(0.1, 0.3), vert=True)
fr.box(X1, X1 + cw, BACK_Y - 0.06, BACK_Y + dpt, Z0 - 0.04, Z1 + cw, HU, uvoff=(0.6, 0.1), vert=True)
fr.box(X0 - cw, X1 + cw, BACK_Y - 0.06, BACK_Y + dpt, Z1, Z1 + cw, HU, uvoff=(0.3, 0.7))
fr.box(X0 - cw - 0.05, X1 + cw + 0.05, BACK_Y - 0.16, BACK_Y + dpt, Z0 - 0.07, Z0, HU, uvoff=(0.8, 0.2))
frame_ob = fr.build("WindowFrame", M["hewn"], smooth=True)
bevel_object(frame_ob, 0.012, 2)
sash = Builder()
mw = 0.035
for i in (1, 2):
    xm = X0 + (X1 - X0) * i / 3
    sash.box(xm - mw / 2, xm + mw / 2, WY - 0.03, WY + 0.03, Z0, Z1, HU, uvoff=(0.2 * i, 0.5), vert=True)
zm = Z0 + (Z1 - Z0) * 0.5
sash.box(X0, X1, WY - 0.03, WY + 0.03, zm - mw / 2, zm + mw / 2, HU, uvoff=(0.4, 0.1))
for x_ in (X0, X1):
    sash.box(x_ - 0.03, x_ + 0.03, WY - 0.035, WY + 0.035, Z0, Z1, HU, uvoff=(0.7, 0.3), vert=True)
sash.box(X0, X1, WY - 0.035, WY + 0.035, Z0, Z0 + 0.05, HU, uvoff=(0.5, 0.9))
sash.box(X0, X1, WY - 0.035, WY + 0.035, Z1 - 0.05, Z1, HU, uvoff=(0.1, 0.6))
sash_ob = sash.build("WindowSash", M["hewn"], smooth=True)
bevel_object(sash_ob, 0.005, 1)
gl = mesh("WindowGlass", [(X0, WY, Z0), (X1, WY, Z0), (X1, WY, Z1), (X0, WY, Z1)], [(0, 1, 2, 3)],
          [(0, 0), (1, 0), (1, 1), (0, 1)], smooth=False, material=M["glass"])
add("WindowGlass", gl)
fv, ff, fu = [], [], []
for i in range(3):
    for j in range(2):
        xa, xb = X0 + (X1 - X0) * i / 3 + 0.02, X0 + (X1 - X0) * (i + 1) / 3 - 0.02
        za, zb = Z0 + (Z1 - Z0) * j / 2 + 0.03, Z0 + (Z1 - Z0) * (j + 1) / 2 - 0.02
        o = len(fv)
        fv += [(xa, WY - 0.04, za), (xb, WY - 0.04, za), (xb, WY - 0.04, zb), (xa, WY - 0.04, zb)]
        fu += [(0, 0), (1, 0), (1, 1), (0, 1)] if (i + j) % 2 == 0 else [(1, 0), (0, 0), (0, 1), (1, 1)]
        ff.append((o, o + 1, o + 2, o + 3))
add("WindowFrost", mesh("WindowFrost", fv, ff, fu, smooth=False, material=M["frost"]))
# snow banked on the outside sill
sn = Builder()
for k in range(7):
    xk = X0 + 0.08 + (X1 - X0 - 0.16) * k / 6
    sn.blob((xk + rng.uniform(-0.03, 0.03), WY + 0.13, Z0 + 0.012), (0.34, 0.21, rng.uniform(0.07, 0.11)), e=0.7, nu=12,
            nv=6, jitter=0.08, back_flat=(2, -1))
sn.build("Outside_SillSnow", M["snow"])
# lantern on the inside sill, a candle burning in it
ln = Builder()
LX, LYy, LZ = X0 + 0.17, BACK_Y - 0.045, Z0
s_ = 0.065
for sx_ in (-1, 1):
    for sy_ in (-1, 1):
        ln.cyl((LX + sx_ * s_, LYy + sy_ * s_, LZ + 0.02), (LX + sx_ * s_, LYy + sy_ * s_, LZ + 0.2), 0.006, 6, caps=False)
ln.box(LX - s_ - 0.012, LX + s_ + 0.012, LYy - s_ - 0.012, LYy + s_ + 0.012, LZ, LZ + 0.022)
ln.box(LX - s_ - 0.01, LX + s_ + 0.01, LYy - s_ - 0.01, LYy + s_ + 0.01, LZ + 0.2, LZ + 0.215)
ln.blob((LX, LYy, LZ + 0.245), (0.11, 0.11, 0.07), e=0.9, nu=12, nv=5, back_flat=(2, -1))
ln.cyl((LX, LYy, LZ + 0.27), (LX, LYy, LZ + 0.3), 0.004, 6)
ln.blob((LX, LYy, LZ + 0.315), (0.04, 0.012, 0.035), e=1.0, nu=10, nv=6)
ln.build("Lantern", M["iron"])
lc_ = Builder()
lc_.cyl((LX, LYy, LZ + 0.022), (LX, LYy, LZ + 0.09), 0.022, 14, uvlen=0.3)
lc_.build("LanternCandle", M["candle"])
lf = Builder()
lf.blob((LX, LYy, LZ + 0.112), (0.014, 0.014, 0.04), e=1.0, nu=8, nv=6)
lf.build("LanternFlame", M["flame"])
lgl = Builder()  # panes
for (x0_, x1_, y0_, y1_) in ((LX - s_, LX + s_, LYy - s_, LYy - s_), (LX - s_, LX + s_, LYy + s_, LYy + s_),
                             (LX - s_, LX - s_, LYy - s_, LYy + s_), (LX + s_, LX + s_, LYy - s_, LYy + s_)):
    o = len(lgl.v)
    for (px, py, pz) in ((x0_, y0_, LZ + 0.022), (x1_, y1_, LZ + 0.022), (x1_, y1_, LZ + 0.2), (x0_, y0_, LZ + 0.2)):
        lgl.v.append(Vector((px, py, pz)))
        lgl.uv.append((0, 0))
        lgl.c.append((1, 1, 1))
    lgl.f.append((o, o + 1, o + 2, o + 3))
lgl.build("LanternGlass", M["glass"], smooth=False)

# --------------------------------------------------------------------------- outside: pre-rendered winter night
print("outside", flush=True)
L_ = LAYOUT
Cc = Vector(L_["C"])
R_ = L_["R"]


def az_dir(az, el=0.0):
    a, e = math.radians(az), math.radians(el)
    return Vector((-math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)))


# sky/landscape strip on a cylinder around the window (equirect strip: lon = -az, lat)
NU, NV = 48, 20
sv, su, sf = [], [], []
lon0, lon1 = L_["lon"]
lat0, lat1 = L_["lat"]
for j in range(NV + 1):
    lat = lat0 + (lat1 - lat0) * j / NV
    for i in range(NU + 1):
        lon = lon0 + (lon1 - lon0) * i / NU
        d = az_dir(-lon)
        p = Cc + d * R_
        p.z = Cc.z + R_ * math.tan(math.radians(lat))
        sv.append(p)
        su.append((i / NU, j / NV))
for j in range(NV):
    for i in range(NU):
        a = j * (NU + 1) + i
        sf.append((a, a + NU + 1, a + NU + 2, a + 1))
add("Outside_Sky", mesh("Outside_Sky", sv, sf, su, smooth=False, material=M["sky"]))
# near snowfield (baked)
gz = np.load(os.path.join(TEX, "outdoor_ground.npz"))
NR_, NA_ = 90, 140  # polar grid of the render script; keep every 2nd ring/spoke (the bake carries the detail)
ri = list(range(0, NR_, 2)) + ([NR_ - 1] if (NR_ - 1) % 2 else [])
ai = list(range(0, NA_, 2)) + ([NA_ - 1] if (NA_ - 1) % 2 else [])
idx = np.array([[i * NA_ + k for k in ai] for i in ri])
gvv, guv = gz["v"][idx.ravel()], gz["uv"][idx.ravel()]
na = len(ai)
gff = [(i * na + k, (i + 1) * na + k, (i + 1) * na + k + 1, i * na + k + 1) for i in range(len(ri) - 1) for k in range(na - 1)]
add("Outside_Ground", mesh("Outside_Ground", gvv, gff, guv, material=M["ground"]))
# impostor cards: snowy firs, split-rail fence, lamp post
cv, cu, cf = [], [], []
for cd in L_["cards"]:
    base, right = Vector(cd["base"]), Vector(cd["right"])
    u0, v0, du, dv = cd["rect"]
    o = len(cv)
    for sx_, sz_ in ((-1, 0), (1, 0), (1, 1), (-1, 1)):
        p = base + right * (cd["cx"] + sx_ * cd["w"] / 2)
        p.z = cd["z0"] + sz_ * cd["h"]
        cv.append(p)
        cu.append((u0 + du * (sx_ + 1) / 2, 1 - (v0 + dv) + dv * sz_))
    cf.append((o, o + 1, o + 2, o + 3))
add("Outside_Trees", mesh("Outside_Trees", cv, cf, cu, smooth=False, material=M["cards"]))
# the bright bits that should bloom: moon disc, lamp-post lantern
glow = Builder()
md = az_dir(L_["moon"]["az"], L_["moon"]["el"])
mp = Cc + md * (R_ - 0.6) / max(math.cos(math.radians(L_["moon"]["el"])), 0.2)
mr = (mp - Cc).length * math.tan(math.radians(L_["moon"]["r"])) * 0.98
right = md.cross(UP).normalized()
upv = right.cross(md).normalized()
o = len(glow.v)
glow.v.append(mp)
glow.uv.append((0.5, 0.5))
glow.c.append((1, 1, 1))
for k in range(24):
    a = 2 * math.pi * k / 24
    glow.v.append(mp + (right * math.cos(a) + upv * math.sin(a)) * mr)
    glow.uv.append((0.5, 0.5))
    glow.c.append((1, 1, 1))
for k in range(24):
    glow.f.append((o, o + 1 + k, o + 1 + (k + 1) % 24))
glow.build("Outside_Moon", M["glow"], smooth=False)
lg = Builder()
lp = Vector(L_["lamp"])
lg.blob(lp, (0.15, 0.15, 0.27), e=0.35, nu=10, nv=6)
lg.build("Outside_Lamp", M["lampglow"])
anchor("Anchor_Moon", Vector((-11 + 22 * 0.28, 9.4, -0.5 + 11 * (1 - 0.22))))
anchor("Anchor_Window", Vector(((X0 + X1) / 2, WY, (Z0 + Z1) / 2)))

# --------------------------------------------------------------------------- rug, gifts, stockings
print("decor", flush=True)
rg = Builder()
rcx, rcy, rw, rh = (FX0 + FX1) / 2, HEARTH_Y - 0.85, 2.1, 1.35
NXr, NYr = 40, 26
TH = 0.013
rows, uvs = [], []
for j in range(NYr + 1):
    row, uv = [], []
    for i in range(NXr + 1):
        u, v = i / NXr, j / NYr
        x, y = rcx - rw / 2 + rw * u, rcy - rh / 2 + rh * v
        edge = min(u, 1 - u, v, 1 - v)
        zz = TH * (0.55 + 0.45 * smoothstep(0, 0.012, edge)) + 0.004 * noise.noise(Vector((x * 1.4, y * 1.4, 2.0))) * smoothstep(0, 0.05, edge)
        row.append((x, y, zz))
        uv.append((u, v))
    rows.append(row)
    uvs.append(uv)
rg.quad_strip(rows, uvs)
# side band (thickness) all around
perim = [(i / NXr, 0) for i in range(NXr + 1)] + [(1, j / NYr) for j in range(1, NYr + 1)] + \
        [(1 - i / NXr, 1) for i in range(1, NXr + 1)] + [(0, 1 - j / NYr) for j in range(1, NYr + 1)]
rows = [[(rcx - rw / 2 + rw * u, rcy - rh / 2 + rh * v, 0.0005) for u, v in perim],
        [(rcx - rw / 2 + rw * u, rcy - rh / 2 + rh * v, TH * 0.55) for u, v in perim]]
rg.quad_strip(rows, [[(u, v) for u, v in perim]] * 2)
# fringe tassels on the short ends (cream yarn: sample the rug's cream field)
for side in (-1, 1):
    for k in range(70):
        y = rcy - rh / 2 + rh * (k + 0.5) / 70
        x = rcx + side * rw / 2
        L = rng.uniform(0.05, 0.075)
        ang = rng.uniform(-0.25, 0.25)
        dx, dy = side * math.cos(ang), math.sin(ang)
        o = len(rg.v)
        for s in range(4):
            t = s / 3
            px_, py_ = x + dx * L * t + 0.006 * math.sin(t * 5 + k) * side, y + dy * L * t
            for e_ in (-1, 1):
                rg.v.append(Vector((px_ - dy * 0.0028 * e_, py_ + dx * 0.0028 * e_, 0.003 + 0.004 * (1 - t))))
                rg.uv.append((0.5 + 0.02 * k / 70, 0.5 + 0.06))
                rg.c.append((1, 1, 1))
        for s in range(3):
            a = o + s * 2
            rg.f.append((a, a + 1, a + 3, a + 2))
rg.build("Rug", M["rug"], smooth=True, recalc=False)


def gift(cx, cy, w, d, h, tile, ribbon, rot, k, z=0.0):
    b = Builder()
    b.box(-w / 2, w / 2, -d / 2, d / 2, 0, h, 1)
    for fi in range(6):  # planar map each face into its atlas tile, ~0.5 m per tile
        ids = range(fi * 4, fi * 4 + 4)
        amin = min(b.uv[i][0] for i in ids)
        cmin = min(b.uv[i][1] for i in ids)
        for i in ids:
            a, c = b.uv[i]
            b.uv[i] = ((tile % 2) * 0.5 + (0.04 + (a - amin) / 0.5) * 0.5, (1 - tile // 2) * 0.5 + (0.04 + (c - cmin) / 0.5) * 0.5)
    m = Matrix.Translation((cx, cy, z)) @ Matrix.Rotation(rot, 4, 'Z')
    ob = b.build(f"Gift_{k}", M["paper"], smooth=True)
    bevel_object(ob, 0.007, 2, weld=True)
    # soft paper: tiny dents
    for v in ob.data.vertices:
        v.co += Vector((noise.noise(v.co * 9 + Vector((k, 0, 0))) * 0.002,) * 3)
    ob.matrix_basis = m
    rb = Builder()
    t, e = 0.024, 0.004
    rb.box(-t / 2, t / 2, -d / 2 - e, d / 2 + e, -0.001, h + e)
    rb.box(-w / 2 - e, w / 2 + e, -t / 2, t / 2, -0.001, h + e)
    for s in (-1, 1):  # bow loops: twisted ribbon rings
        rows = []
        for q in range(13):
            a = 2 * math.pi * q / 12
            lx, lz = math.cos(a) * 0.045, math.sin(a) * 0.028 + 0.028
            c_ = Vector((s * (0.045 + lx), 0, h + e + lz * 1.1))
            tw = Vector((0, 1, 0)) * 0.012
            rows.append([c_ - tw, c_ + tw])
        rb.quad_strip(rows, [[(0, 0), (1, 0)]] * 13)
    for s in (-1, 1):  # tails
        rows = []
        for q in range(5):
            tq = q / 4
            c_ = Vector((s * 0.02 + s * 0.05 * tq, -0.02 - 0.07 * tq, h + e + 0.004))
            rows.append([c_ - Vector((0.011, 0, 0)), c_ + Vector((0.011, 0, 0))])
        rb.quad_strip(rows, [[(0, 0), (1, 0)]] * 5)
    rb.blob((0, 0, h + 0.016), (0.03, 0.028, 0.026), e=0.6, nu=10, nv=5)
    ro = rb.build(f"GiftRibbon_{k}", M[ribbon])
    ro.matrix_basis = m


T = TREE_POS
for k, (dx, dy, w, d, h, tile, rib, rot) in enumerate(((0.55, -0.75, 0.34, 0.28, 0.22, 1, "ribbon_gold", 0.3),
                                                      (0.95, -0.35, 0.26, 0.26, 0.26, 0, "ribbon_cream", -0.2),
                                                      (-0.35, -0.85, 0.42, 0.22, 0.15, 2, "ribbon_red", 0.15),
                                                      (-0.85, -0.45, 0.24, 0.24, 0.34, 3, "ribbon_gold", 0.5),
                                                      (0.20, -0.95, 0.22, 0.20, 0.12, 0, "ribbon_gold", -0.4),
                                                      (1.05, -0.80, 0.2, 0.2, 0.18, 3, "ribbon_red", 0.9),
                                                      (-1.10, 0.05, 0.3, 0.3, 0.2, 1, "ribbon_cream", 0.2))):
    gift(T.x + dx, T.y + dy, w, d, h, tile, rib, rot, k)


def puffy(name, outline, thick, material, res=0.012, bulge_pow=0.5):
    """Inflate a 2D outline (x, z in metres, in the XZ plane) into a soft pillow-like solid."""
    pts = np.asarray(outline)
    lo, hi = pts.min(0) - res * 2, pts.max(0) + res * 2
    nx, nz = int((hi[0] - lo[0]) / res) + 1, int((hi[1] - lo[1]) / res) + 1
    X, Z = np.meshgrid(lo[0] + np.arange(nx) * res, lo[1] + np.arange(nz) * res)
    inside = np.zeros_like(X, bool)
    for (x1, z1), (x2, z2) in zip(pts, np.roll(pts, -1, 0)):
        cond = ((z1 > Z) != (z2 > Z)) & (X < (x2 - x1) * (Z - z1) / (z2 - z1 + 1e-12) + x1)
        inside ^= cond
    dist = np.where(inside, 1e9, 0.0)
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
                if dist[max(j - 1, 0):j + 2, max(i - 1, 0):i + 2].max() > 0:
                    idx[side, j, i] = len(V)
                    V.append((X[j, i], sgn * hgt[j, i], Z[j, i]))
                    U.append(((X[j, i] - lo[0]) / 0.25, (Z[j, i] - lo[1]) / 0.25))
        for j in range(nz - 1):
            for i in range(nx - 1):
                q = [idx[side, j, i], idx[side, j, i + 1], idx[side, j + 1, i + 1], idx[side, j + 1, i]]
                if min(q) >= 0 and (dist[j, i] > 0 or dist[j, i + 1] > 0 or dist[j + 1, i] > 0 or dist[j + 1, i + 1] > 0):
                    F.append(tuple(q) if side else tuple(reversed(q)))
    # snap the rim onto the true outline (no stair-steps)
    segs_ = list(zip(pts, np.roll(pts, -1, 0)))
    for vi, (x_, y_, z_) in enumerate(V):
        if abs(y_) < 1e-9:
            best, bp = 1e9, None
            for (ax_, az_), (bx_, bz_) in segs_:
                dx_, dz_ = bx_ - ax_, bz_ - az_
                t_ = max(0.0, min(1.0, ((x_ - ax_) * dx_ + (z_ - az_) * dz_) / (dx_ * dx_ + dz_ * dz_ + 1e-12)))
                qx, qz = ax_ + dx_ * t_, az_ + dz_ * t_
                d_ = (qx - x_) ** 2 + (qz - z_) ** 2
                if d_ < best:
                    best, bp = d_, (qx, qz)
            V[vi] = (bp[0], 0.0, bp[1])
    me = mesh(name, V, F, U, material=material)
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=res * 0.3)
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
    add(f"Stocking_{i}", puffy(f"Stocking_{i}", STOCKING, 0.07, M[m_]), mm)
    add(f"StockingCuff_{i}", puffy(f"StockingCuff_{i}", CUFF, 0.085, M["cuff"], bulge_pow=0.35), mm)

# --------------------------------------------------------------------------- detail pass: a lived-in room
print("decor details", flush=True)
Mt = Matrix.Translation
Rx = lambda a: Matrix.Rotation(a, 4, 'X')
Rz = lambda a: Matrix.Rotation(a, 4, 'Z')
DB = {k: Builder() for k in ("dwood", "paint", "gloss", "plaid", "wicker", "brass", "dglass", "print", "lamp",
                             "firewood", "knit_r", "knit_g", "ribbon_red", "ribbon_cream", "iron")}
WALL_Y = BACK_Y - 0.075  # just in front of the back-wall log crowns (things hang against it)
FACE = Rx(math.pi / 2)   # lathe axis (+Z) -> toward the room (-Y), local +Y -> up


def lathe(prof, sides=16, cols=None, uvs=(1.0, 1.0), rot0=0.0):
    """Surface of revolution around +Z. prof: [(r, z)] ordered so the outside is on the left (bottom -> top)."""
    t = Builder()
    acc = [0.0]
    for i in range(1, len(prof)):
        acc.append(acc[-1] + math.hypot(prof[i][0] - prof[i - 1][0], prof[i][1] - prof[i - 1][1]))
    for i, (r, z) in enumerate(prof):
        r = max(r, 1e-4)
        for k in range(sides + 1):
            a = 2 * math.pi * k / sides + rot0
            t.v.append(Vector((r * math.cos(a), r * math.sin(a), z)))
            t.uv.append((k / sides * uvs[0], acc[i] * uvs[1]))
            t.c.append(cols[i] if cols else (1, 1, 1))
    S = sides + 1
    for i in range(len(prof) - 1):
        for k in range(sides):
            p = i * S + k
            t.f.append((p, p + 1, p + S + 1, p + S))
    return t


def tube(pts, r, sides=6, col=None, caps=False):
    """Swept circle along a polyline (parallel-transport frames). r: float or fn(s)."""
    t = Builder()
    pts = [Vector(p) for p in pts]
    n = len(pts)
    T0 = (pts[1] - pts[0]).normalized()
    N = T0.cross(UP if abs(T0.z) < 0.9 else Vector((1, 0, 0))).normalized()
    for i, p in enumerate(pts):
        T = (pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)]).normalized()
        N = (N - T * N.dot(T)).normalized()
        B = T.cross(N)
        rr = r(i / (n - 1)) if callable(r) else r
        for k in range(sides + 1):
            a = 2 * math.pi * k / sides
            t.v.append(p + (N * math.cos(a) + B * math.sin(a)) * rr)
            t.uv.append((i / (n - 1), k / sides))
            t.c.append(col or (1, 1, 1))
    S = sides + 1
    for i in range(n - 1):
        for k in range(sides):
            q = i * S + k
            t.f.append((q, q + 1, q + S + 1, q + S))
    if caps:
        for i, flip in ((0, True), (n - 1, False)):
            c0 = len(t.v)
            t.v.append(pts[i].copy())
            t.uv.append((0.5, 0.5))
            t.c.append(col or (1, 1, 1))
            for k in range(sides):
                f = (c0, i * S + k, i * S + k + 1)
                t.f.append(f if flip else (f[0], f[2], f[1]))
    return t


def leaf(b, p0, d, up, L, W, col, bend=0.3, fold=0.25, tip=None, nl=4):
    """Pointed leaf / bract: a folded, drooping strip (double-sided material)."""
    d = Vector(d).normalized()
    side = d.cross(Vector(up)).normalized()
    nrm = side.cross(d)
    o = len(b.v)
    for i in range(nl + 1):
        s = i / nl
        w = W * (math.sin(math.pi * min(s * 0.92 + 0.08, 1.0)) ** 0.75)
        for tt in (-1, 0, 1):
            b.v.append(Vector(p0) + d * L * s + side * (tt * w / 2) + nrm * (-bend * L * s * s + fold * abs(tt) * w / 2))
            b.uv.append((s, tt))
            c = col if tip is None else tuple(col[q] + (tip[q] - col[q]) * s * s for q in range(3))
            b.c.append(tuple(x * (1.12 if tt == 0 else 1.0) for x in c))
    for i in range(nl):
        for j in range(2):
            a = o + i * 3 + j
            b.f.append((a, a + 1, a + 4, a + 3))


def basis(x, y, z):
    return Matrix((x, y, z)).transposed().to_4x4()


def pine_cone(b, c, axis, L, R):
    axis = Vector(axis).normalized()
    e1 = axis.cross(UP if abs(axis.z) < 0.9 else Vector((1, 0, 0))).normalized()
    e2 = axis.cross(e1)
    core = Builder()
    core.blob((0, 0, L * 0.5), (R * 1.1, R * 1.1, L * 1.0), e=0.8, nu=8, nv=5, col=(0.06, 0.03, 0.015))
    b.extend(core, Mt(c) @ basis(e1, e2, axis))
    N = 46
    for i in range(N):
        s = (i + 0.5) / N
        rp = R * (math.sin(math.pi * (0.08 + 0.86 * s)) ** 0.6) * (1.15 - 0.45 * s)
        ang = i * 2.39996
        rad = e1 * math.cos(ang) + e2 * math.sin(ang)
        pos = Vector(c) + axis * (L * s) + rad * rp * 0.55
        out = (rad * 0.85 - axis * 0.5).normalized()
        tan = axis.cross(rad).normalized()
        sz = R * (0.62 - 0.28 * s)
        tone = 0.8 + 0.4 * rng.random()
        sc = Builder()
        sc.blob((sz * 0.5, 0, 0), (sz * 1.05, sz * 0.95, sz * 0.3), e=0.7, nu=6, nv=3,
                col=lambda w, sz=sz, tone=tone: tuple(tone * (a + (bb - a) * min(max(w.x / sz, 0), 1))
                                                      for a, bb in ((0.07, 0.30), (0.035, 0.19), (0.015, 0.09))))
        b.extend(sc, Mt(pos) @ basis(out, tan, out.cross(tan)))


def framed(cx, cz, w, h, quad, fw=0.035, depth=0.024, col=(0.42, 0.30, 0.24), m_extra=None, y=None):
    """Picture frame with a moulded profile, image from the prints atlas quadrant (0 TL, 1 TR, 2 BL, 3 BR)."""
    fb = Builder()
    prof = [(0, 0.0), (0, -0.7), (0.12, -1.0), (0.45, -0.88), (0.7, -1.0), (0.88, -0.8), (1.0, -0.45), (1.0, -0.3)]
    rows, uvs, cols = [], [], []
    per = 2 * (w + h)
    for pi_, (o_, dz) in enumerate(prof):
        o = o_ * fw
        cr = [(-w / 2 + o, -h / 2 + o), (w / 2 - o, -h / 2 + o), (w / 2 - o, h / 2 - o), (-w / 2 + o, h / 2 - o), (-w / 2 + o, -h / 2 + o)]
        rows.append([(x, dz * depth, zz) for x, zz in cr])
        acc_ = [0, w, w + h, 2 * w + h, per]
        uvs.append([(a / 0.6, pi_ * 0.02) for a in acc_])
        cols.append([col] * 5)
    fb.quad_strip(rows, uvs, cols, flip=True)
    pb = Builder()
    x0, x1, z0, z1 = -w / 2 + fw, w / 2 - fw, -h / 2 + fw, h / 2 - fw
    u0, v0 = (quad % 2) * 0.5, 0.5 - (quad // 2) * 0.5
    for p_, uv_ in (((x0, z0), (u0 + 0.004, v0 + 0.004)), ((x1, z0), (u0 + 0.496, v0 + 0.004)),
                    ((x1, z1), (u0 + 0.496, v0 + 0.496)), ((x0, z1), (u0 + 0.004, v0 + 0.496))):
        pb.v.append(Vector((p_[0], -0.3 * depth, p_[1])))
        pb.uv.append(uv_)
        pb.c.append((1, 1, 1))
    pb.f.append((0, 1, 2, 3))
    m = Mt((cx, WALL_Y if y is None else y, cz)) @ (m_extra or Matrix.Identity(4))
    DB["dwood"].extend(fb, m)
    DB["print"].extend(pb, m)


# ---- curtains: tartan wool, tied back, on a wooden rod
CUR_Y, ROD_Z = 2.09, 2.78


def curtain(xo, d):
    ztop, zt, zb = ROD_Z - 0.035, 1.30, 0.60
    W0, Wt, Wb = 0.66, 0.15, 0.30
    NU, NV = 40, 44
    ph = rng.random() * 3
    rows, uvs = [], []
    for j in range(NV + 1):
        z = ztop - (ztop - zb) * j / NV
        if z >= zt:
            s = (z - zt) / (ztop - zt)
            w = Wt + (W0 - Wt) * (1 - (1 - s) ** 1.7)
        else:
            s = (zt - z) / (zt - zb)
            w = Wt + (Wb - Wt) * smoothstep(0, 1, s) ** 0.7
        comp = 1 - w / W0
        A = 0.022 + 0.06 * comp
        bul = 0.04 * math.exp(-((z - zt - 0.12) / 0.17) ** 2)
        row, uv = [], []
        for i in range(NU + 1):
            u = i / NU
            fold = math.sin(2 * math.pi * 4.5 * u + ph + 0.7 * math.sin(z * 2.3 + u * 4))
            y = CUR_Y - A * (0.5 + 0.5 * fold) - bul * math.sin(math.pi * u) - 0.004 * noise.noise(Vector((u * 5, z * 4, ph)))
            sag = 0.012 * (1 - u) * (1 - smoothstep(0.0, 0.08, ztop - z)) * 0  # flat top hangs from rings
            row.append((xo + d * u * w, y, z + sag))
            uv.append((u * W0 * 1.8 / 0.3 * d, z / 0.3))
        rows.append(row)
        uvs.append(uv)
    DB["plaid"].quad_strip(rows, uvs, flip=(d < 0))
    # tie-back: cream band looped round the gathered fabric to a hook in the wall
    cxb = xo + d * Wt * 0.45
    pts = []
    for k in range(25):
        a = 2 * math.pi * k / 24
        pts.append((cxb + math.cos(a) * (Wt * 0.55 + 0.02), (CUR_Y + WALL_Y) / 2 - 0.035 + math.sin(a) * 0.115, zt))
    rows = [[(x, y, z - 0.022) for x, y, z in pts], [(x, y, z + 0.022) for x, y, z in pts]]
    DB["ribbon_cream"].quad_strip(rows, [[(k / 24, 0) for k in range(25)], [(k / 24, 1) for k in range(25)]])
    DB["brass"].extend(tube([(xo - d * 0.01, WALL_Y + 0.01, zt), (xo - d * 0.01, WALL_Y - 0.05, zt + 0.01),
                             (xo - d * 0.01, WALL_Y - 0.06, zt + 0.04)], 0.006, 6))
    # rings on the rod
    for k in range(8):
        xr = xo + d * W0 * (k / 7) * 0.98
        ring = [(xr, CUR_Y + math.cos(a) * 0.026, ROD_Z + math.sin(a) * 0.026) for a in (2 * math.pi * q / 10 for q in range(11))]
        DB["brass"].extend(tube(ring, 0.004, 5))


curtain(-2.80, 1)
curtain(-0.30, -1)
rod = tube([(-3.02, CUR_Y, ROD_Z), (-0.08, CUR_Y, ROD_Z)], 0.017, 10, col=(0.55, 0.36, 0.25), caps=True)
DB["dwood"].extend(rod)
for xe in (-3.02, -0.08):
    DB["dwood"].blob((xe + (-0.025 if xe < -1 else 0.025), CUR_Y, ROD_Z), (0.05, 0.045, 0.045), e=0.9, nu=12, nv=6,
                     col=(0.5, 0.33, 0.23), uvmode="planar_xz")
for xb in (-2.90, -0.20):
    DB["iron"].extend(tube([(xb, WALL_Y + 0.02, ROD_Z - 0.06), (xb, WALL_Y - 0.03, ROD_Z - 0.05), (xb, CUR_Y + 0.005, ROD_Z - 0.03),
                            (xb, CUR_Y, ROD_Z - 0.018)], 0.007, 6))
    DB["iron"].box(xb - 0.02, xb + 0.02, WALL_Y, WALL_Y + 0.03, ROD_Z - 0.10, ROD_Z - 0.02)

# ---- Santa's snack on a log-round side table by the window: cookies, milk, cocoa with marshmallows
STP = Vector((-1.95, 1.45, 0.0))
st = Builder()
split_piece(st, Vector((0, 0, 0)), 0.50, 0.2, "round", "pine", 3)
DB["firewood"].extend(st, Mt(STP) @ Rx(math.pi / 2))
TZ = 0.505
cream, red_ = (0.80, 0.77, 0.70), (0.36, 0.02, 0.025)
plate = lathe([(0, 0.0), (0.065, 0.0), (0.07, 0.004), (0.098, 0.014), (0.102, 0.018), (0.099, 0.019), (0.093, 0.016),
               (0.068, 0.008), (0, 0.008)], 28,
              cols=[cream, cream, cream, cream, red_, red_, red_, cream, cream])
PL = STP + Vector((0.06, -0.05, TZ))
DB["gloss"].extend(plate, Mt(PL))
for k, (dx, dy, dz, tilt) in enumerate(((-0.03, -0.02, 0.012, 0.05), (0.035, -0.015, 0.012, -0.04), (0.0, 0.035, 0.012, 0.03),
                                        (0.005, 0.0, 0.03, 0.12), (-0.01, 0.01, 0.048, -0.1))):
    ck = Builder()
    ph_ = rng.random() * 9
    ck.blob((0, 0, 0), (0.062, 0.062, 0.014), e=0.55, nu=14, nv=5, jitter=0.06, nfreq=40,
            col=lambda w, ph_=ph_: (lambda n: (0.52 * n, 0.30 * n, 0.11 * n))(
                (0.85 + 0.25 * noise.noise(w * 90 + Vector((ph_, 0, 0)))) * (1 - 2.5 * max(w.length - 0.022, 0))))
    for q in range(5):
        a, rr = rng.random() * 6.3, rng.uniform(0.0, 0.022)
        ck.blob((math.cos(a) * rr, math.sin(a) * rr, 0.0065), (0.009, 0.008, 0.006), e=0.8, nu=6, nv=3, col=(0.04, 0.018, 0.01))
    DB["paint"].extend(ck, Mt(PL + Vector((dx, dy, dz))) @ Matrix.Rotation(tilt, 4, 'X') @ Rz(rng.random() * 6))
GLS = STP + Vector((-0.10, 0.07, TZ))
DB["dglass"].extend(lathe([(0, 0), (0.031, 0), (0.033, 0.006), (0.036, 0.125), (0.034, 0.126), (0.032, 0.012), (0.0, 0.012)], 18), Mt(GLS))
DB["gloss"].extend(lathe([(0.031, 0.012), (0.0335, 0.10), (0.0, 0.101)], 18, cols=[(0.86, 0.86, 0.83)] * 3), Mt(GLS))
MUG = STP + Vector((0.08, 0.10, TZ))
enam, rim_ = (0.82, 0.79, 0.72), (0.06, 0.08, 0.16)
DB["gloss"].extend(lathe([(0, 0), (0.037, 0), (0.04, 0.004), (0.04, 0.084), (0.041, 0.088), (0.038, 0.09), (0.036, 0.086), (0.036, 0.07)], 22,
                         cols=[enam, enam, enam, enam, rim_, rim_, enam, enam]), Mt(MUG))
DB["gloss"].extend(lathe([(0.036, 0.07), (0.0, 0.072)], 22, cols=[(0.09, 0.04, 0.02)] * 2), Mt(MUG))
DB["gloss"].extend(tube([(0.038, 0, 0.074), (0.062, 0, 0.07), (0.066, 0, 0.045), (0.058, 0, 0.022), (0.038, 0, 0.018)], 0.006, 6, col=enam),
                   Mt(MUG) @ Rz(-0.9))
for q in range(4):
    a = q * 1.7 + 0.3
    mm_ = Builder()
    mm_.blob((0, 0, 0), (0.02, 0.02, 0.017), e=0.35, nu=8, nv=4, col=(0.86, 0.83, 0.76))
    DB["paint"].extend(mm_, Mt(MUG + Vector((math.cos(a) * 0.016, math.sin(a) * 0.016, 0.076))) @ Rz(a) @ Rx(0.3 * (q % 2)))

# ---- wicker basket with rolled knit blankets and pine cones
BK = Vector((-2.62, 1.62, 0.0))
bprof = [(0.0, 0.0), (0.17, 0.0), (0.175, 0.01), (0.21, 0.28), (0.202, 0.285), (0.17, 0.02), (0.0, 0.025)]
DB["wicker"].extend(lathe(bprof, 28, uvs=(5.0, 1 / 0.3)), Mt(BK))
DB["wicker"].extend(tube([(math.cos(a) * 0.212, math.sin(a) * 0.212, 0.285) for a in (2 * math.pi * k / 28 for k in range(29))],
                         0.016, 8), Mt(BK))
for h_ in (0.08, 0.17):  # two binding bands
    rb_ = 0.175 + 0.035 * (h_ - 0.01) / 0.27 + 0.004
    DB["wicker"].extend(tube([(math.cos(a) * rb_, math.sin(a) * rb_, h_) for a in (2 * math.pi * k / 28 for k in range(29))], 0.008, 6), Mt(BK))
# a knitted throw stuffed in, one corner spilling over the front rim
DB["knit_r"].blob(BK + Vector((0, 0, 0.27)), (0.40, 0.40, 0.17), e=0.75, nu=22, nv=8, jitter=0.10, nfreq=7,
                  uvmode="planar_xy", uvs=3.0)
rows, uvs = [], []
for j in range(8):
    t_ = j / 7
    row, uv = [], []
    for i in range(15):
        a = -math.pi / 2 - 0.15 + (i / 14 - 0.5) * 1.3
        hem = 0.13 + 0.035 * math.sin(i * 0.9 + 1.0) + 0.06 * abs(i / 14 - 0.5)
        if t_ < 0.35:
            q = t_ / 0.35
            r_, z_ = 0.16 + 0.075 * q, 0.33 - 0.025 * q * q
        else:
            q = (t_ - 0.35) / 0.65
            z_ = 0.305 - (0.305 - hem) * q
            r_ = 0.175 + 0.035 * (z_ - 0.01) / 0.27 + 0.02 + 0.012 * math.sin(i * 1.3) * q
        row.append(BK + Vector((math.cos(a) * r_, math.sin(a) * r_, z_)))
        uv.append((a * 0.23 / 0.33, t_ * 0.28 / 0.33))
    rows.append(row)
    uvs.append(uv)
DB["knit_r"].quad_strip(rows, uvs)
M["knit_r"].use_backface_culling = False
pine_cone(DB["paint"], BK + Vector((0.02, 0.08, 0.40)), (0.6, -0.3, 0.2), 0.09, 0.03)
pine_cone(DB["paint"], BK + Vector((-0.12, 0.0, 0.38)), (-0.2, -0.8, 0.15), 0.085, 0.028)

# ---- a child's wooden sled leaning on the back wall in the corner
sl = Builder()
for xr in (-0.15, 0.15):
    pts = [(xr, y_, 0.015) for y_ in (0.0, 0.25, 0.5, 0.7)] + \
          [(xr, 0.7 + 0.12 * math.sin(a), 0.015 + 0.12 * (1 - math.cos(a))) for a in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)] + [(xr, 0.66, 0.21)]
    DB_t = tube(pts, 0.011, 6, col=(0.30, 0.025, 0.02))
    sl.extend(DB_t)
slw = Builder()
for xr in (-0.15, 0.15):
    for yk in (0.1, 0.4, 0.68):
        slw.box(xr - 0.012, xr + 0.012, yk - 0.02, yk + 0.02, 0.02, 0.105, 2.0, col=(0.30, 0.04, 0.03))
for k, xs_ in enumerate((-0.135, -0.045, 0.045, 0.135)):
    tone = rng.uniform(0.85, 1.05)
    slw.box(xs_ - 0.04, xs_ + 0.04, 0.0, 0.80, 0.105, 0.122, (1.2, 1.2), col=(tone, tone * 0.92, tone * 0.85), uvoff=(rng.random(), k * 0.25))
for yk in (0.1, 0.4):
    slw.box(-0.18, 0.18, yk - 0.025, yk + 0.025, 0.09, 0.105, 2.0, col=(0.75, 0.6, 0.5))
slw.box(-0.21, 0.21, 0.66, 0.71, 0.122, 0.142, 2.0, col=(0.55, 0.38, 0.28))
SLM = Mt((-3.15, WALL_Y - 0.25, 0.012)) @ Rz(0.06) @ Rx(math.radians(74))
DB["paint"].extend(sl, SLM)
DB["dwood"].extend(slw, SLM)
DB["paint"].extend(tube([(-0.2, 0.69, 0.14), (-0.14, 0.82, 0.12), (0.0, 0.86, 0.1), (0.14, 0.82, 0.12), (0.2, 0.69, 0.14)], 0.006, 5,
                        col=(0.55, 0.47, 0.33)), SLM)

# ---- poinsettia in a terracotta pot on the hearth's left end
PP = Vector((0.88, 1.62, HEARTH_Z))
tc, tcl = (0.32, 0.12, 0.055), (0.40, 0.17, 0.08)
DB["paint"].extend(lathe([(0, 0), (0.058, 0), (0.062, 0.006), (0.082, 0.112), (0.093, 0.114), (0.096, 0.14), (0.09, 0.142),
                          (0.086, 0.125), (0.084, 0.12), (0.0, 0.123)], 20,
                         cols=[tc, tc, tc, tc, tcl, tcl, tcl, tc, (0.04, 0.025, 0.015), (0.04, 0.025, 0.015)]), Mt(PP))
DB["ribbon_red"].extend(lathe([(0.0852, 0.085), (0.0875, 0.10), (0.0886, 0.105)], 24), Mt(PP))
GREEN, GTIP = (0.025, 0.075, 0.025), (0.04, 0.10, 0.03)
BR, BTIP = (0.40, 0.012, 0.018), (0.30, 0.008, 0.012)
for k in range(9):
    a = k * 2 * math.pi / 9 + 0.2
    dvec = Vector((math.cos(a), math.sin(a), 0.25))
    leaf(DB["paint"], PP + Vector((0, 0, 0.15)), dvec, UP, 0.15, 0.07, GREEN, bend=0.35, tip=GTIP)
for hc, sc_ in ((Vector((0.0, 0.0, 0.27)), 1.0), (Vector((0.07, 0.035, 0.22)), 0.8), (Vector((-0.06, 0.06, 0.215)), 0.75),
                (Vector((-0.02, -0.07, 0.21)), 0.7)):
    hcw = PP + hc
    DB["paint"].extend(tube([PP + Vector((0, 0, 0.12)), PP + hc * 0.5 + Vector((0, 0, 0.03)), hcw], 0.004, 5, col=(0.05, 0.1, 0.03)))
    r0 = rng.random() * 6
    for k in range(7):
        a = r0 + k * 2 * math.pi / 7
        leaf(DB["paint"], hcw, Vector((math.cos(a), math.sin(a), 0.35)), UP, 0.11 * sc_, 0.05 * sc_, BR, bend=0.3, tip=BTIP)
    for k in range(6):
        a = r0 + (k + 0.5) * 2 * math.pi / 6
        leaf(DB["paint"], hcw + Vector((0, 0, 0.006)), Vector((math.cos(a), math.sin(a), 0.9)), UP, 0.06 * sc_, 0.032 * sc_, BR,
             bend=0.15, tip=(0.45, 0.02, 0.025))
    for k in range(6):
        a = k * 1.05
        DB["paint"].blob(hcw + Vector((math.cos(a) * 0.008, math.sin(a) * 0.008, 0.012)), (0.007, 0.007, 0.008), e=0.8, nu=6, nv=3,
                         col=(0.42, 0.36, 0.03) if k % 2 else (0.15, 0.22, 0.03))

# ---- mantel: a framed photo and a little nutcracker (candles + garland come from the site)
framed(1.56, MANTEL_TOP + 0.105, 0.17, 0.21, 1, fw=0.022, depth=0.016, col=(0.25, 0.17, 0.13), y=FY - 0.05,
       m_extra=Rx(-0.17) @ Mt((0, 0, 0)))
NC = Vector((2.07, FY - 0.07, MANTEL_TOP))
blk, wht, redj, gold, skin = (0.015, 0.015, 0.018), (0.78, 0.76, 0.70), (0.40, 0.02, 0.03), (0.62, 0.44, 0.12), (0.62, 0.42, 0.30)
nprof = [((0, 0), blk), ((0.042, 0), blk), ((0.042, 0.016), blk), ((0.03, 0.02), blk), ((0.024, 0.022), blk), ((0.023, 0.05), blk),
         ((0.023, 0.05), wht), ((0.021, 0.09), wht), ((0.03, 0.095), redj), ((0.033, 0.145), redj), ((0.034, 0.146), gold),
         ((0.034, 0.158), gold), ((0.032, 0.159), redj), ((0.029, 0.18), redj), ((0.016, 0.19), redj), ((0.019, 0.192), skin),
         ((0.021, 0.215), skin), ((0.022, 0.217), blk), ((0.023, 0.262), blk), ((0.024, 0.264), gold), ((0.024, 0.272), gold),
         ((0.0, 0.275), gold)]
DB["gloss"].extend(lathe([p for p, _ in nprof], 16, cols=[c for _, c in nprof]), Mt(NC))
for sx_ in (-1, 1):
    DB["gloss"].extend(tube([(sx_ * 0.034, 0.0, 0.178), (sx_ * 0.042, -0.006, 0.15), (sx_ * 0.04, -0.012, 0.118)], 0.009, 6, col=redj,
                            caps=True), Mt(NC))
    DB["gloss"].blob(NC + Vector((sx_ * 0.04, -0.013, 0.11)), (0.014, 0.014, 0.014), e=1, nu=8, nv=4, col=wht)
DB["gloss"].blob(NC + Vector((0, -0.016, 0.197)), (0.034, 0.016, 0.03), e=0.8, nu=10, nv=5, col=(0.86, 0.85, 0.80))
DB["gloss"].blob(NC + Vector((0, -0.022, 0.207)), (0.008, 0.008, 0.008), e=1, nu=6, nv=4, col=(0.7, 0.35, 0.25))
DB["gloss"].blob(NC + Vector((0, 0, 0.28)), (0.01, 0.01, 0.016), e=1, nu=6, nv=4, col=gold)

# ---- schoolhouse clock between the window and the chimney
CK = Vector((0.40, WALL_Y, 2.56))
walnut = (0.55, 0.36, 0.26)
head = lathe([(0.0, 0.0), (0.205, 0.0), (0.205, 0.05), (0.195, 0.062), (0.17, 0.066), (0.16, 0.062), (0.0, 0.062)], 8,
             cols=[walnut] * 7, uvs=(3.0, 3.0), rot0=math.pi / 8)
DB["dwood"].extend(head, Mt(CK) @ FACE)
DB["brass"].extend(lathe([(0.15, 0.062), (0.158, 0.066), (0.158, 0.078), (0.148, 0.083), (0.139, 0.078)], 40), Mt(CK) @ FACE)
fb_ = Builder()
o = 0
fb_.v.append(Vector((0, 0, 0.071)))
fb_.uv.append((0.25, 0.25))
fb_.c.append((1, 1, 1))
for k in range(40):
    a = 2 * math.pi * k / 40
    fb_.v.append(Vector((math.cos(a) * 0.141, math.sin(a) * 0.141, 0.071)))
    fb_.uv.append((0.25 + math.cos(a) * 0.249, 0.25 + math.sin(a) * 0.249))
    fb_.c.append((1, 1, 1))
for k in range(40):
    fb_.f.append((0, 1 + k, 1 + (k + 1) % 40))
DB["print"].extend(fb_, Mt(CK) @ FACE)
for ang, L_h, w_h in ((math.radians(304), 0.072, 0.009), (math.radians(48), 0.112, 0.006)):
    hb = Builder()
    hb.box(-w_h / 2, w_h / 2, -0.02, L_h, 0.072, 0.075)
    hb.blob((0, L_h * 0.72, 0.0735), (w_h * 2.2, w_h * 2.6, 0.003), e=1, nu=8, nv=2)
    DB["iron"].extend(hb, Mt(CK) @ FACE @ Rz(-ang))
DB["brass"].blob(CK + Vector((0, -0.078, 0)), (0.014, 0.008, 0.014), e=1, nu=8, nv=4)
db_ = Builder()
db_.box(-0.125, 0.125, -0.42, -0.17, 0.0, 0.06, 2.0, col=walnut, vert=True)
db_.box(-0.075, 0.075, -0.46, -0.42, 0.005, 0.05, 2.0, col=walnut)
db_.box(-0.135, 0.135, -0.18, -0.16, 0.0, 0.066, 2.0, col=(0.45, 0.3, 0.22))
DB["dwood"].extend(db_, Mt(CK) @ FACE)
win_ = Builder()
win_.box(-0.072, 0.072, -0.39, -0.22, 0.0, 0.0605, 1.0, col=(0.02, 0.015, 0.012))
DB["paint"].extend(win_, Mt(CK) @ FACE)
DB["brass"].extend(lathe([(0.0, 0.0), (0.034, 0.0), (0.036, 0.004), (0.034, 0.008), (0.0, 0.008)], 20), Mt(CK) @ FACE @ Mt((0, -0.34, 0.058)))
DB["brass"].box(-0.004, 0.004, -0.34, -0.2, 0.058, 0.061)
DB["brass"].v[-24:] = [Mt(CK) @ FACE @ p for p in DB["brass"].v[-24:]]

# ---- wall oil lamps (sconces) with tin reflectors: the flames are 'Glow_OilLamp'
SCONCES = [Vector((-3.08, WALL_Y, 1.42)), Vector((2.93, WALL_Y, 1.50))]
for i, SC in enumerate(SCONCES):
    LA = SC + Vector((0, -0.13, -0.04))
    DB["brass"].extend(lathe([(0.0, 0.0), (0.05, 0.0), (0.052, 0.006), (0.044, 0.012), (0.0, 0.013)], 20), Mt(SC + Vector((0, 0, -0.03))) @ FACE)
    DB["brass"].extend(lathe([(0.0, 0.0), (0.09, 0.0), (0.095, 0.03), (0.091, 0.032), (0.086, 0.004), (0.0, 0.006)], 28),
                       Mt(SC + Vector((0, -0.005, 0.12))) @ FACE)
    DB["brass"].extend(tube([SC + Vector((0, -0.005, -0.03)), SC + Vector((0, -0.06, -0.06)), SC + Vector((0, -0.11, -0.065)),
                             LA + Vector((0, 0.0, -0.025))], 0.007, 6))
    DB["brass"].extend(lathe([(0.03, -0.025), (0.05, -0.006), (0.052, 0.0), (0.046, 0.0), (0.03, -0.018)], 18), Mt(LA))
    DB["dglass"].extend(lathe([(0.0, -0.022), (0.026, -0.02), (0.045, 0.004), (0.046, 0.03), (0.03, 0.052), (0.018, 0.06)], 18), Mt(LA))
    DB["gloss"].extend(lathe([(0.0, -0.018), (0.024, -0.016), (0.041, 0.004), (0.041, 0.012), (0.0, 0.013)], 16,
                             cols=[(0.30, 0.14, 0.03)] * 5), Mt(LA))
    DB["brass"].extend(lathe([(0.017, 0.058), (0.024, 0.06), (0.026, 0.078), (0.031, 0.083), (0.031, 0.09), (0.024, 0.092)], 18), Mt(LA))
    DB["dglass"].extend(lathe([(0.026, 0.09), (0.03, 0.1), (0.043, 0.14), (0.041, 0.17), (0.025, 0.2), (0.022, 0.25), (0.024, 0.255)], 20),
                        Mt(LA))
    DB["lamp"].blob(LA + Vector((0, 0, 0.128)), (0.014, 0.014, 0.042), e=1.0, nu=10, nv=6)
    DB["brass"].cyl(LA + Vector((0, 0, 0.09)), LA + Vector((0, 0, 0.107)), 0.004, 6)
    anchor(f"Anchor_Sconce_{i}", LA + Vector((0, 0, 0.13)))

# ---- wall shelf right of the chimney: jars, books, an enamel mug, a bundle of drying herbs; a print above
SH0, SH1, SHZ = 3.08, 3.66, 1.53
shb = Builder()
shb.box(SH0, SH1, WALL_Y - 0.19, WALL_Y, SHZ, SHZ + 0.028, (1 / 0.8, 1 / 0.8), col=(0.62, 0.45, 0.34))
for xb in (SH0 + 0.07, SH1 - 0.07):
    shb.box(xb - 0.013, xb + 0.013, WALL_Y - 0.03, WALL_Y, SHZ - 0.2, SHZ, 2.0, col=(0.55, 0.4, 0.3), vert=True)
DB["dwood"].extend(shb)
for xb in (SH0 + 0.07, SH1 - 0.07):
    DB["dwood"].extend(tube([(xb, WALL_Y - 0.03, SHZ - 0.17), (xb, WALL_Y - 0.15, SHZ - 0.005)], 0.011, 6, col=(0.55, 0.4, 0.3)))
ST = SHZ + 0.028
for (xj, yj, rj, hj, fill, fillc, lid) in ((3.16, WALL_Y - 0.1, 0.042, 0.13, 0.09, (0.30, 0.02, 0.03), "cloth"),
                                           (3.265, WALL_Y - 0.09, 0.046, 0.17, 0.14, (0.16, 0.08, 0.035), "brass"),
                                           (3.365, WALL_Y - 0.1, 0.037, 0.11, 0.07, (0.70, 0.64, 0.52), "brass")):
    J = Vector((xj, yj, ST))
    DB["dglass"].extend(lathe([(0.0, 0.0), (rj - 0.004, 0.0), (rj, 0.006), (rj, hj - 0.022), (rj - 0.008, hj - 0.012), (rj - 0.008, hj)], 18), Mt(J))
    DB["paint"].extend(lathe([(0.0, 0.003), (rj - 0.005, 0.003), (rj - 0.004, fill), (0.0, fill + 0.006)], 16, cols=[fillc] * 4), Mt(J))
    if lid == "cloth":
        DB["plaid"].extend(lathe([(rj + 0.014, hj - 0.03), (rj + 0.003, hj - 0.012), (rj - 0.004, hj + 0.004), (rj - 0.012, hj + 0.012),
                                  (0.0, hj + 0.016)], 12, uvs=(1.0, 3.0)), Mt(J))
        DB["paint"].extend(lathe([(rj - 0.006, hj - 0.016), (rj - 0.005, hj - 0.008)], 16, cols=[(0.55, 0.47, 0.33)] * 2), Mt(J))
    else:
        DB["brass"].extend(lathe([(rj - 0.008, hj - 0.002), (rj - 0.006, hj + 0.012), (rj - 0.01, hj + 0.016), (0.0, hj + 0.016)], 18), Mt(J))
MG = Vector((3.46, WALL_Y - 0.1, ST))
DB["gloss"].extend(lathe([(0, 0), (0.037, 0), (0.04, 0.004), (0.04, 0.084), (0.041, 0.088), (0.038, 0.09), (0.036, 0.086), (0.0, 0.08)], 20,
                         cols=[(0.08, 0.12, 0.24)] * 4 + [(0.82, 0.8, 0.74)] * 2 + [(0.08, 0.12, 0.24)] * 2), Mt(MG))
DB["gloss"].extend(tube([(0.038, 0, 0.074), (0.062, 0, 0.07), (0.066, 0, 0.045), (0.058, 0, 0.022), (0.038, 0, 0.018)], 0.006, 6,
                        col=(0.08, 0.12, 0.24)), Mt(MG) @ Rz(-2.4))
bx = 3.52
for k, (tk, hb_, dp, cc) in enumerate(((0.034, 0.21, 0.15, (0.30, 0.03, 0.03)), (0.028, 0.19, 0.14, (0.04, 0.12, 0.06)),
                                        (0.042, 0.22, 0.15, (0.20, 0.11, 0.05)), (0.03, 0.18, 0.13, (0.05, 0.06, 0.14)))):
    bkk = Builder()
    bkk.box(0, tk, -dp, 0, 0, hb_, 1.0, col=cc)
    bkk.box(0.003, tk - 0.003, -dp + 0.006, -0.003, 0.004, hb_ + 0.001, 1.0, col=(0.70, 0.64, 0.50))
    for zb_ in (0.03, hb_ - 0.04):
        bkk.box(-0.0005, tk + 0.0005, -dp - 0.0012, -dp + 0.01, zb_, zb_ + 0.008, 1.0, col=(0.55, 0.40, 0.12))
    lean = -0.22 if k == 3 else 0.0
    DB["paint"].extend(bkk, Mt((bx, WALL_Y - 0.01, ST)) @ Matrix.Rotation(lean, 4, 'Y'))
    bx += tk + 0.002 if k < 2 else tk + 0.045
# drying herbs (rosemary + lavender) hanging under the shelf on twine
HB = Vector((3.36, WALL_Y - 0.09, SHZ))
DB["paint"].extend(tube([HB, HB + Vector((0, 0, -0.06))], 0.003, 4, col=(0.55, 0.47, 0.33)))
for k in range(16):
    a = rng.random() * 6.3
    spread = rng.uniform(0.02, 0.07)
    top = HB + Vector((0, 0, -0.06))
    end = top + Vector((math.cos(a) * spread, math.sin(a) * spread * 0.6, -rng.uniform(0.17, 0.24)))
    lav = k % 3 == 0
    DB["paint"].extend(tube([top, top.lerp(end, 0.5) + Vector((0, 0, 0.005)), end], 0.0025, 4, col=(0.12, 0.13, 0.06)))
    for q in range(6 if not lav else 4):
        t_ = 0.35 + 0.65 * q / 6
        pq = top.lerp(end, t_)
        if lav:
            DB["paint"].blob(pq, (0.009, 0.009, 0.02), e=0.9, nu=6, nv=3, col=(0.16, 0.10, 0.22))
        else:
            for sgn in (-1, 1):
                leaf(DB["paint"], pq, (sgn * math.cos(a + 1.2), sgn * math.sin(a + 1.2), -0.6), UP, 0.035, 0.007, (0.10, 0.14, 0.07),
                     bend=0.1, fold=0.3, nl=2)
DB["ribbon_cream"].extend(tube([HB + Vector((0.012 * math.cos(a), 0.012 * math.sin(a), -0.065)) for a in
                                (2 * math.pi * k / 8 for k in range(9))], 0.004, 4))
framed(3.37, 2.17, 0.42, 0.34, 0, fw=0.036, depth=0.026, m_extra=Matrix.Rotation(0.012, 4, 'Y'))
framed(-3.09, 2.12, 0.32, 0.39, 3, fw=0.032, depth=0.024, col=(0.32, 0.22, 0.17), m_extra=Matrix.Rotation(-0.015, 4, 'Y'))

# ---- window sill: a snow globe and two pine cones
SG = Vector((-1.0, 2.30, Z0))
DB["dwood"].extend(lathe([(0.0, 0.0), (0.052, 0.0), (0.052, 0.024), (0.047, 0.032), (0.04, 0.036), (0.0, 0.036)], 20,
                         cols=[(0.35, 0.22, 0.16)] * 6, uvs=(2, 2)), Mt(SG))
sph = [(math.sin(t_) * 0.05, 0.08 - math.cos(t_) * 0.05) for t_ in np.linspace(0.75, math.pi, 10)]
DB["dglass"].extend(lathe(sph, 24), Mt(SG))
DB["paint"].extend(lathe([(0.039, 0.036), (0.03, 0.05), (0.0, 0.055)], 16, cols=[(0.85, 0.87, 0.9)] * 3), Mt(SG))
DB["paint"].extend(lathe([(0.016, 0.05), (0.0, 0.11)], 10, cols=[(0.02, 0.08, 0.035), (0.05, 0.12, 0.05)]), Mt(SG))
pine_cone(DB["paint"], Vector((-1.30, 2.31, Z0 + 0.028)), (0.9, 0.3, 0.05), 0.09, 0.03)
pine_cone(DB["paint"], Vector((-1.44, 2.25, Z0 + 0.026)), (0.3, -0.9, 0.1), 0.08, 0.028)

# ---- mistletoe hanging from the middle beam on a red ribbon
MT = Vector((0.85, -0.2, CEIL - 0.27 - 0.1))  # ribbon starts hidden in the beam
DB["ribbon_red"].quad_strip([[MT + Vector((-0.012, 0, 0.12)), MT + Vector((0.012, 0, 0.12))],
                             [MT + Vector((-0.012, 0, -0.3)), MT + Vector((0.012, 0, -0.3))]], [[(0, 0), (1, 0)], [(0, 1), (1, 1)]])
for s_ in (-1, 1):
    rows = []
    for q in range(13):
        a = 2 * math.pi * q / 12
        c_ = MT + Vector((s_ * (0.035 + math.cos(a) * 0.035), 0, -0.3 + 0.022 + math.sin(a) * 0.022))
        rows.append([c_ - Vector((0, 0.01, 0)), c_ + Vector((0, 0.01, 0))])
    DB["ribbon_red"].quad_strip(rows, [[(0, 0), (1, 0)]] * 13)
    DB["ribbon_red"].quad_strip([[MT + Vector((s_ * 0.005, 0, -0.3)) + Vector((-0.009, 0, 0)), MT + Vector((s_ * 0.005, 0, -0.3)) + Vector((0.009, 0, 0))],
                                 [MT + Vector((s_ * 0.04, -0.01, -0.39)) + Vector((-0.009, 0, 0)), MT + Vector((s_ * 0.04, -0.01, -0.39)) + Vector((0.009, 0, 0))]],
                                [[(0, 0), (1, 0)], [(0, 1), (1, 1)]])
DB["ribbon_red"].blob(MT + Vector((0, 0, -0.30)), (0.022, 0.02, 0.02), e=0.6, nu=8, nv=4)
MC = MT + Vector((0, 0, -0.33))
for k in range(18):
    a = k * 2.39996
    el = rng.uniform(-0.9, 0.2)
    dv = Vector((math.cos(a) * math.cos(el), math.sin(a) * math.cos(el), math.sin(el)))
    base_ = MC + dv * 0.045
    DB["paint"].extend(tube([MC, base_], 0.0025, 4, col=(0.17, 0.2, 0.06)))
    for sgn in (-0.5, 0.5):
        leaf(DB["paint"], base_, dv + Vector((math.cos(a + sgn * 2), math.sin(a + sgn * 2), 0)) * 0.5, UP, 0.085, 0.024,
             (0.16, 0.20, 0.05), bend=0.1, fold=0.2, tip=(0.20, 0.24, 0.06), nl=3)
    if k % 2 == 0:
        DB["gloss"].blob(base_ + Vector((0, 0, -0.004)), (0.011, 0.011, 0.011), e=1, nu=8, nv=4, col=(0.82, 0.84, 0.78))

# ---- hearth: two birch logs waiting by the fire
for (bx_, by_, L_b, R_b, kind_b) in ((2.08, 1.53, 0.40, 0.05, "round"), (2.10, 1.635, 0.38, 0.045, "round")):
    lg_ = Builder()
    split_piece(lg_, Vector((0, 0, 0)), L_b, R_b, kind_b, "birch", rng.randrange(8))
    DB["firewood"].extend(lg_, Mt((bx_, by_, HEARTH_Z + R_b - 0.008)) @ Rz(-math.pi / 2 + rng.uniform(-0.1, 0.1)))

# ---- peg rail on the right wall: a long knitted scarf and a bobble hat
WX = ROOM_X - 0.065
pr = Builder()
pr.box(WX - 0.022, WX, 0.5, 1.5, 1.58, 1.68, (1.2, 1.2), col=(0.6, 0.43, 0.32))
DB["dwood"].extend(pr)
for yp in (0.72, 1.0, 1.28):
    DB["dwood"].extend(tube([(WX - 0.02, yp, 1.63), (WX - 0.1, yp, 1.645)], 0.012, 8, col=(0.5, 0.35, 0.25), caps=True))
    DB["dwood"].blob((WX - 0.105, yp, 1.646), (0.016, 0.03, 0.03), e=0.9, nu=8, nv=4, col=(0.5, 0.35, 0.25), uvmode="planar_yz")
rows, uvs = [], []
path = [(WX - 0.015, 1.44), (WX - 0.035, 1.6), (WX - 0.075, 1.665), (WX - 0.115, 1.64), (WX - 0.13, 1.5), (WX - 0.125, 1.25),
        (WX - 0.12, 1.0), (WX - 0.115, 0.86)]
acc_ = 0.0
for j, (xq, zq) in enumerate(path):
    if j:
        acc_ += math.hypot(xq - path[j - 1][0], zq - path[j - 1][1])
    wv = 0.012 * math.sin(j * 1.3)
    rows.append([(xq + wv, 1.0 - 0.075 + 0.01 * math.sin(j), zq), (xq + 0.006, 1.0, zq + 0.004), (xq - wv, 1.0 + 0.075, zq)])
    uvs.append([(acc_ / 0.3, 0.0), (acc_ / 0.3, 0.25), (acc_ / 0.3, 0.5)])
DB["knit_g"].quad_strip(rows, uvs)
M["knit_g"].use_backface_culling = False
for k in range(9):  # fringe
    yk = 1.0 - 0.07 + 0.14 * k / 8
    DB["ribbon_cream"].extend(tube([(WX - 0.115, yk, 0.86), (WX - 0.112, yk + 0.004, 0.80)], 0.004, 4))
hat = lathe([(0.0, -0.002), (0.095, 0.0), (0.098, 0.07), (0.092, 0.1), (0.075, 0.16), (0.045, 0.2), (0.0, 0.215)], 18, uvs=(2.0, 3.0))
HM = Mt((WX - 0.105, 1.28, 1.52)) @ Matrix.Rotation(math.radians(160), 4, 'Y') @ Rx(0.15)
DB["knit_r"].extend(hat, HM)
DB["paint"].blob(HM @ Vector((0, 0, 0.225)), (0.075, 0.075, 0.07), e=0.9, nu=10, nv=6, jitter=0.25, nfreq=60, col=(0.78, 0.74, 0.66))

# ---- more gifts round the tree (different sizes, a stacked pair)
for k, (gx, gy, w, d, h, tile, rib, rot, gz) in enumerate(((-1.50, 0.70, 0.32, 0.26, 0.24, 2, "ribbon_gold", 0.4, 0.0),
                                                           (-1.49, 0.69, 0.20, 0.17, 0.12, 1, "ribbon_red", 0.75, 0.243),
                                                           (0.30, 0.95, 0.28, 0.24, 0.30, 3, "ribbon_cream", -0.3, 0.0),
                                                           (0.62, 0.50, 0.18, 0.18, 0.10, 0, "ribbon_red", 0.2, 0.0),
                                                           (0.40, 0.0, 0.14, 0.14, 0.10, 2, "ribbon_gold", -0.5, 0.263))):
    gift(gx, gy, w, d, h, tile, rib, rot, 10 + k, z=gz)

for key, b_ in DB.items():
    if b_.v:
        nm = {"dwood": "Decor_Wood", "paint": "Decor_Paint", "gloss": "Decor_Gloss", "plaid": "Decor_Plaid", "wicker": "Decor_Wicker",
              "brass": "Decor_Brass", "dglass": "Decor_Glass", "print": "Decor_Print", "lamp": "Glow_OilLamp"}.get(key, "Decor_" + key)
        b_.build(nm, M[key], smooth=True, cols=key in ("dwood", "paint", "gloss", "firewood"))

# --------------------------------------------------------------------------- anchors
anchor("Anchor_Tree", TREE_POS)
# Props built elsewhere. Convention: the prop is modelled facing its local +Y in Blender (= glTF -Z) and sits
# on its local origin at floor level; parent/copy the anchor's world transform and it faces the right way.
CHAIR = Vector((2.62, 0.62, 0.0))
anchor("Anchor_Chair", CHAIR, math.radians(100))       # rocking chair by the hearth, turned toward the tree
DOGBED = Vector((1.42, 0.72, 0.0))
anchor("Anchor_DogBed", DOGBED, math.radians(160))     # on the rug before the fire, the dog's head toward the room

# --------------------------------------------------------------------------- join per material, export
print("join", flush=True)
groups = {}
for ob in list(COL.all_objects):
    if ob.type != 'MESH' or len(ob.data.materials) != 1:
        continue
    groups.setdefault(ob.data.materials[0].name, []).append(ob)
NAMES = {"LogWall": "LogWalls", "ChinkMortar": "Chinking", "HewnWood": "HewnTimber", "Fieldstone": "Chimney_Stones",
         "StoneGrout": "Chimney_Mortar", "Iron": "Ironwork", "GiftPaper": "Gifts", "CandleWax": "Candles",
         "WindowGlass": "Glass", "Cuff_Wool": "StockingCuffs"}
for mname, obs in groups.items():
    if len(obs) > 1:
        # vertex-colour sanity: give every part a colour layer before joining (missing ones would fill black)
        if any(o.data.color_attributes for o in obs):
            for o in obs:
                if not o.data.color_attributes:
                    ca = o.data.color_attributes.new("Col", 'BYTE_COLOR', 'POINT')
                    ca.data.foreach_set("color", np.ones(len(o.data.vertices) * 4, np.float32))
        bpy.ops.object.select_all(action='DESELECT')
        for o in obs:
            o.select_set(True)
        bpy.context.view_layer.objects.active = obs[0]
        bpy.ops.object.join()
    ob = obs[0]
    if mname in NAMES:
        ob.name = NAMES[mname]
        ob.data.name = NAMES[mname]
for ob in COL.all_objects:
    if ob.type == 'MESH' and not ob.data.color_attributes:
        pass

print("export", flush=True)
bpy.ops.object.select_all(action='DESELECT')
for ob in COL.all_objects:
    ob.select_set(True)
bpy.ops.export_scene.gltf(filepath=os.path.join(OUT, "cabin.glb"), export_format='GLB', use_selection=True,
                          export_yup=True, export_apply=True, export_vertex_color='ACTIVE',
                          export_image_format='WEBP', export_image_quality=86, export_extras=True)
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(ROOT, "dist", "ikons_cabin.blend"), compress=True)
meshes = [ob for ob in COL.all_objects if ob.type == 'MESH']
tris = sum(sum(len(p.vertices) - 2 for p in ob.data.polygons) for ob in meshes)
print(f"CABIN DONE tris={tris:,} meshes={len(meshes)} size={os.path.getsize(os.path.join(OUT, 'cabin.glb')) / 1e6:.2f}MB",
      flush=True)
for ob in sorted(meshes, key=lambda o: -len(o.data.polygons)):
    print(f"  {ob.name:24s} {ob.data.materials[0].name if ob.data.materials else '-':18s} "
          f"{sum(len(p.vertices) - 2 for p in ob.data.polygons):7,d}")
