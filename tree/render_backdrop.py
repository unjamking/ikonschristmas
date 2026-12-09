"""IKONS Christmas 2026 — the winter night outside the cabin window.

Run:  blender -b --factory-startup -P tree/render_backdrop.py [-- quick]
Out:  dist/cabin_textures/outdoor_sky.png      equirect strip (seen from the window), everything beyond R_SKY
      dist/cabin_textures/outdoor_ground.png   Cycles bake of the near snowfield (moon, tree shadows, lamp + window glow)
      dist/cabin_textures/outdoor_cards.png    RGBA impostor atlas: near/mid snowy firs, split-rail fence, lamp post
      dist/cabin_textures/outdoor_layout.json  + outdoor_ground.npz: geometry the cabin build turns into Outside_* meshes

A full 3D landscape (snowy firs with needle fronds and snow on the branches, drifts, a valley, forested hills,
moonlit mountains, stars, a low moon) is built here and rendered with Cycles. The website then gets it as three
unlit layers at the right depths, so it parallaxes like the real thing as the camera orbits, for 4 draw calls.
Blender Z-up, metres, same frame as build_cabin.py.
"""
import bpy, bmesh, math, random, os, sys, json
import numpy as np
from mathutils import Vector, Matrix, noise

QUICK = "quick" in sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else False
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEX = os.path.join(ROOT, "dist", "cabin_textures")
QC = os.environ.get("IKONS_QC", "")
os.makedirs(TEX, exist_ok=True)

C = Vector((-1.55, 2.43, 1.68))       # projection centre = middle of the window glass
R_SKY = 30.0                           # sky/landscape cylinder radius (everything farther is in the sky strip)
LON = (-66.0, 34.0)                    # strip covers 66 deg left .. 34 deg right of straight out (+Y)
LAT = (-8.0, 34.0)
SKY_W, SKY_H = 4096, 1728
GROUND_AZ = (-55.0, 82.0)              # az, + = left (toward -X)
EXPO = 0.0                             # stops, applied identically to the strip, the cards and the ground bake
MOON_AZ, MOON_EL = 19.0, 7.0           # the visible moon (left of straight out, low over a mountain saddle)
LIGHT_AZ, LIGHT_EL = 58.0, 26.0        # moonlight direction (artistic: from the left, so snow on the firs catches it)
SEED = 2026
rng = random.Random(SEED)
UP = Vector((0, 0, 1))


def az_dir(az, el=0.0):
    a, e = math.radians(az), math.radians(el)
    return Vector((-math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)))


def smooth(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def fbm2(x, y, oct=4, seed=0.0):
    v, a, f = 0.0, 0.5, 1.0
    for _ in range(oct):
        v += a * noise.noise(Vector((x * f, y * f, seed + 0.37 * f)))
        a *= 0.5
        f *= 2.03
    return v


def terrain(x, y):
    """Ground height outside (scalar). Flat-ish snowfield, a drift against the cabin wall, a valley opening
    toward the moon, rising forested ground to both sides."""
    dx, dy = x - C.x, y - C.y
    r = math.hypot(dx, dy)
    az = math.degrees(math.atan2(-dx, dy))
    h = 0.30
    h += 0.40 * math.exp(-max(y - 2.5, 0.0) / 0.75) * (1 + 0.25 * noise.noise(Vector((x * 0.7, 0.3, 1.1))))
    h += 0.20 * fbm2(x * 0.11, y * 0.11, 4, 3.0) + 0.05 * fbm2(x * 0.7, y * 0.7, 2, 7.0)
    # wind-sculpted ripple across the field
    h += 0.035 * math.sin(x * 0.9 + y * 0.35 + 2 * noise.noise(Vector((x * 0.2, y * 0.2, 9))))
    va = math.exp(-((az - 12.0) / 30.0) ** 2)            # valley toward the moon
    h -= float(smooth(38, 220, r)) * 26.0 * va
    h += float(smooth(30, 260, r)) * 34.0 * (1 - va) * (0.7 + 0.6 * fbm2(x * 0.004, y * 0.004, 3, 11))
    h += float(smooth(150, 900, r)) * (40.0 * (fbm2(x * 0.0025, y * 0.0025, 4, 5) + 0.3))
    return h


# --------------------------------------------------------------------------- scene setup
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "METAL"
prefs.get_devices()
for d in prefs.devices:
    d.use = True
scene.cycles.device = 'GPU'
scene.cycles.use_denoising = True
scene.cycles.max_bounces = 6
scene.view_settings.view_transform = 'Standard'
scene.view_settings.look = 'None'
scene.view_settings.exposure = EXPO
scene.render.film_transparent = False
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGBA'
scene.render.image_settings.color_depth = '8'


def link(ob, coll=None):
    (coll or scene.collection).objects.link(ob)
    return ob


def mk_mesh(name, verts, faces, uvs=None, smooth_=True):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], [tuple(f) for f in faces])
    if uvs is not None:
        uvl = me.uv_layers.new(name="UVMap")
        li = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", li)
        uvl.data.foreach_set("uv", np.asarray(uvs, np.float32)[li].ravel())
    me.polygons.foreach_set("use_smooth", [smooth_] * len(me.polygons))
    me.validate()
    me.update()
    return me


def img_from_np(name, rgba, noncolor=False):
    h, w, _ = rgba.shape
    im = bpy.data.images.new(name, w, h, alpha=True, float_buffer=False)
    im.pixels.foreach_set(np.ascontiguousarray(rgba[::-1], np.float32).ravel())
    if noncolor:
        im.colorspace_settings.name = 'Non-Color'
    return im


def to_srgb(lin):
    lin = np.clip(lin, 0, 1)
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(lin, 1 / 2.4) - 0.055)


def save_np(path, arr):
    """arr: HxWx(3|4) display values (already sRGB), row 0 = top."""
    h, w, c = arr.shape
    px = np.ones((h, w, 4), np.float32)
    px[..., :c] = arr
    im = bpy.data.images.new(os.path.basename(path), w, h, alpha=True)
    im.pixels.foreach_set(np.clip(px[::-1], 0, 1).ravel())
    im.filepath_raw = path
    im.file_format = 'PNG'
    im.save()
    bpy.data.images.remove(im)


def sock(coll, ident):
    return next(x for x in coll if x.identifier == ident)


def mixrgb(nt, blend='MIX', fac=None):
    n = nt.nodes.new("ShaderNodeMix")
    n.data_type = 'RGBA'
    n.blend_type = blend
    if fac is not None:
        n.inputs[0].default_value = fac
    return n, sock(n.inputs, 'A_Color'), sock(n.inputs, 'B_Color'), sock(n.outputs, 'Result_Color')


HAZE = (0.030, 0.040, 0.062)


def add_haze(mat, k=2600.0, alpha=None):
    """Night aerial perspective: blend toward the horizon sky colour with distance from the window."""
    nt = mat.node_tree
    out = next(n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL')
    src = out.inputs["Surface"].links[0].from_socket
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    vm = nt.nodes.new("ShaderNodeVectorMath")
    vm.operation = 'DISTANCE'
    vm.inputs[1].default_value = (-1.55, 2.43, 1.68)
    nt.links.new(geo.outputs["Position"], vm.inputs[0])
    m1 = nt.nodes.new("ShaderNodeMath")
    m1.operation = 'MULTIPLY'
    m1.inputs[1].default_value = -1.0 / k
    nt.links.new(vm.outputs["Value"], m1.inputs[0])
    m2 = nt.nodes.new("ShaderNodeMath")
    m2.operation = 'EXPONENT'
    nt.links.new(m1.outputs[0], m2.inputs[0])
    m3 = nt.nodes.new("ShaderNodeMath")
    m3.operation = 'SUBTRACT'
    m3.inputs[0].default_value = 1.0
    nt.links.new(m2.outputs[0], m3.inputs[1])
    fac = m3.outputs[0]
    if alpha is not None:
        m4 = nt.nodes.new("ShaderNodeMath")
        m4.operation = 'MULTIPLY'
        nt.links.new(fac, m4.inputs[0])
        nt.links.new(alpha, m4.inputs[1])
        fac = m4.outputs[0]
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*HAZE, 1)
    mx = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(fac, mx.inputs[0])
    nt.links.new(src, mx.inputs[1])
    nt.links.new(em.outputs[0], mx.inputs[2])
    nt.links.new(mx.outputs[0], out.inputs["Surface"])


# --------------------------------------------------------------------------- materials
def principled(name, col, rough=0.6):
    m = bpy.data.materials.new(name)
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*col, 1)
    b.inputs["Roughness"].default_value = rough
    return m, m.node_tree, b


def snow_material(name="Snow", bump=True):
    m, nt, b = principled(name, (0.82, 0.86, 0.94), 0.55)
    b.inputs["Subsurface Weight"].default_value = 0.12
    b.inputs["Subsurface Radius"].default_value = (0.6, 0.8, 1.0)
    b.inputs["Subsurface Scale"].default_value = 0.02
    b.inputs["Specular IOR Level"].default_value = 0.35
    if bump:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        n1 = nt.nodes.new("ShaderNodeTexNoise")
        n1.inputs["Scale"].default_value = 0.55
        n1.inputs["Detail"].default_value = 6
        n1.inputs["Roughness"].default_value = 0.62
        n2 = nt.nodes.new("ShaderNodeTexNoise")
        n2.inputs["Scale"].default_value = 9.0
        n2.inputs["Detail"].default_value = 4
        nt.links.new(tc.outputs["Object"], n1.inputs["Vector"])
        nt.links.new(tc.outputs["Object"], n2.inputs["Vector"])
        mx = nt.nodes.new("ShaderNodeMath")
        mx.operation = 'MULTIPLY_ADD'
        mx.inputs[1].default_value = 0.25
        nt.links.new(n2.outputs["Fac"], mx.inputs[0])
        nt.links.new(n1.outputs["Fac"], mx.inputs[2])
        bp = nt.nodes.new("ShaderNodeBump")
        bp.inputs["Strength"].default_value = 0.35
        bp.inputs["Distance"].default_value = 0.08
        nt.links.new(mx.outputs[0], bp.inputs["Height"])
        nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])
    return m


SNOW = snow_material()
SNOW_B = snow_material("SnowBranch", bump=False)
add_haze(SNOW_B)
BARK, _, _ = principled("Bark", (0.035, 0.025, 0.02), 0.85)
WOOD, wnt, wb = principled("FenceWood", (0.11, 0.095, 0.08), 0.8)
IRON, _, ib = principled("LampIron", (0.02, 0.02, 0.02), 0.45)
ib.inputs["Metallic"].default_value = 0.8
LAMP_GLASS, lnt, lb = principled("LampGlass", (1.0, 0.7, 0.4), 0.2)
lb.inputs["Emission Color"].default_value = (1.0, 0.62, 0.28, 1)
lb.inputs["Emission Strength"].default_value = 14.0


# fir frond: a flat spray of needles (alpha), the tree is built out of hundreds of these
def frond_texture(W=1024, H=256, seed=5):
    """Dense spray of needles inside a ragged leaf-like envelope: stem along x at mid height."""
    g = np.random.default_rng(seed)
    rgb = np.zeros((H, W, 3), np.float32)
    al = np.zeros((H, W), np.float32)

    def stamp(x0, y0, x1, y1, wid, col):
        xa, xb = int(max(0, min(x0, x1) - wid - 2)), int(min(W, max(x0, x1) + wid + 3))
        ya, yb = int(max(0, min(y0, y1) - wid - 2)), int(min(H, max(y0, y1) + wid + 3))
        if xb <= xa or yb <= ya:
            return
        yy, xx = np.mgrid[ya:yb, xa:xb] + 0.5
        dx, dy = x1 - x0, y1 - y0
        L2 = dx * dx + dy * dy + 1e-9
        t = np.clip(((xx - x0) * dx + (yy - y0) * dy) / L2, 0, 1)
        d = np.hypot(xx - (x0 + t * dx), yy - (y0 + t * dy))
        w = wid * (1 - 0.6 * t)
        a = np.clip(w / 2 + 0.5 - d, 0, 1)
        sl = (slice(ya, yb), slice(xa, xb))
        c = np.asarray(col, np.float32) * (0.7 + 0.6 * t[..., None])  # tips catch more light
        rgb[sl] = rgb[sl] * (1 - a[..., None]) + c * a[..., None]
        al[sl] = al[sl] + a * (1 - al[sl])

    stem_y = H / 2

    def needles_along(x0, y0, x1, y1, nlen, dens, ang, depth):
        L = math.hypot(x1 - x0, y1 - y0)
        ux, uy = (x1 - x0) / L, (y1 - y0) / L
        for k in range(int(L * dens)):
            t = g.uniform(0, 1)
            px, py = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
            side = 1 if g.random() < 0.5 else -1
            a = math.radians(ang + g.uniform(-18, 18)) * side
            ca, sa = math.cos(a), math.sin(a)
            vx, vy = ux * ca - uy * sa, ux * sa + uy * ca
            ln = nlen * g.uniform(0.7, 1.15) * (1 - 0.3 * t)
            shade = g.uniform(0.55, 1.3) * depth
            stamp(px, py, px + vx * ln, py + vy * ln, 2.6, (0.022 * shade, 0.055 * shade, 0.034 * shade))

    # two layers: a darker under-layer of twigs, then the lit top layer
    for layer, (n_tw, dep) in enumerate(((34, 0.55), (30, 1.0))):
        for i in range(n_tw):
            t = 0.03 + 0.94 * (i + g.uniform(0, 1)) / n_tw
            x0 = W * (0.02 + 0.95 * t)
            side = 1 if (i + layer) % 2 else -1
            ln = H * 0.5 * (1 - 0.5 * t) * g.uniform(0.8, 1.05)
            ang = math.radians(45 + g.uniform(-10, 12))
            x1, y1 = x0 + math.cos(ang) * ln, stem_y + side * math.sin(ang) * ln
            needles_along(x0, stem_y, x1, y1, 22, 2.2, 58, dep)
            if layer == 1:
                stamp(x0, stem_y, x1, y1, 1.6, (0.05, 0.035, 0.022))
    needles_along(W * 0.02, stem_y, W * 0.98, stem_y, 24, 2.0, 66, 1.0)
    stamp(W * 0.01, stem_y, W * 0.98, stem_y, 2.8, (0.06, 0.04, 0.025))
    out = np.dstack([rgb / np.maximum(al[..., None], 1e-4), al])
    return np.clip(out, 0, 1)


FROND_IMG = img_from_np("fir_frond", (lambda a: np.dstack([to_srgb(a[..., :3]), a[..., 3]]))(frond_texture()))
FROND = bpy.data.materials.new("FirFrond")
nt = FROND.node_tree
b = nt.nodes["Principled BSDF"]
tx = nt.nodes.new("ShaderNodeTexImage")
tx.image = FROND_IMG
oc = nt.nodes.new("ShaderNodeObjectInfo")
hue = nt.nodes.new("ShaderNodeHueSaturation")
nt.links.new(tx.outputs["Color"], hue.inputs["Color"])
mr = nt.nodes.new("ShaderNodeMapRange")
mr.inputs["To Min"].default_value = 0.75
mr.inputs["To Max"].default_value = 1.25
nt.links.new(oc.outputs["Random"], mr.inputs["Value"])
nt.links.new(mr.outputs["Result"], hue.inputs["Value"])
nt.links.new(hue.outputs["Color"], b.inputs["Base Color"])
nt.links.new(tx.outputs["Alpha"], b.inputs["Alpha"])
b.inputs["Roughness"].default_value = 0.62
b.inputs["Specular IOR Level"].default_value = 0.4
b.inputs["Transmission Weight"].default_value = 0.0
b.inputs["Subsurface Weight"].default_value = 0.0
CORE, _, _ = principled("FirCore", (0.010, 0.022, 0.014), 0.9)
add_haze(FROND, alpha=tx.outputs["Alpha"])
add_haze(CORE)


# --------------------------------------------------------------------------- snowy fir (render-only geometry)
class Acc:
    def __init__(self):
        self.v, self.f, self.uv = [], [], []

    def build(self, name, mat, coll=None, smooth_=True):
        me = mk_mesh(name, self.v, self.f, self.uv, smooth_)
        me.materials.append(mat)
        return link(bpy.data.objects.new(name, me), coll)


def ribbon(acc, pts, sides, ups, widths, sag=0.28, u0=0.02, u1=0.98):
    o = len(acc.v)
    n = len(pts)
    for i in range(n):
        p, sd, up, w = pts[i], sides[i], ups[i], widths[i]
        for off in (-1, 0, 1):
            q = p + sd * (off * w / 2) + up * (-sag * w * abs(off))
            acc.v.append(tuple(q))
            acc.uv.append((u0 + (u1 - u0) * i / (n - 1), 0.5 + off * 0.5))
    for i in range(n - 1):
        a = o + i * 3
        acc.f.append((a, a + 3, a + 4, a + 1))
        acc.f.append((a + 1, a + 4, a + 5, a + 2))


def snow_blob(acc, c, ax_d, ax_s, ax_u, rd, rs, ru, ph):
    nu, nv = 10, 6
    o = len(acc.v)
    for i in range(nv + 1):
        th = -math.pi / 2 + math.pi * i / nv
        for k in range(nu):
            fi = 2 * math.pi * k / nu
            x, y, z = math.cos(th) * math.cos(fi), math.cos(th) * math.sin(fi), math.sin(th)
            if z < 0:
                z *= 0.3  # sits flat on the branch
            f = 1 + 0.28 * noise.noise(Vector((x * 1.7 + ph, y * 1.7, z * 1.7 + ph * 0.3)))
            q = c + ax_d * (x * rd * f) + ax_s * (y * rs * f) + ax_u * (z * ru * f)
            acc.v.append(tuple(q))
            acc.uv.append((k / nu, i / nv))
    for i in range(nv):
        for k in range(nu):
            k2 = (k + 1) % nu
            a, b_ = o + i * nu, o + (i + 1) * nu
            acc.f.append((a + k, a + k2, b_ + k2, b_ + k))


def fir(name, H, seed, coll, snow_amt=1.0, slender=1.0):
    """Norway-spruce-like fir: whorls of drooping primary branches, curtains of hanging branchlets (needle
    fronds), lumpy snow clumps riding on the upper branches."""
    g = random.Random(seed)
    fr, sn, tr, co = Acc(), Acc(), Acc(), Acc()
    base_r = H * 0.25 * slender
    sides_n = 10
    for i in range(2):
        for k in range(sides_n + 1):
            a = 2 * math.pi * k / sides_n
            rr = H * 0.017 * (1 - i * 0.92)
            tr.v.append((rr * math.cos(a), rr * math.sin(a), -0.3 + i * (H + 0.3)))
            tr.uv.append((k / sides_n, i))
    for k in range(sides_n):
        tr.f.append((k, k + 1, sides_n + 2 + k, sides_n + 1 + k))
    for i in range(7):
        z = H * (0.08 + 0.85 * i / 6)
        rr = base_r * 0.30 * (1 - (z / H)) ** 1.05 + 0.02
        for k in range(12):
            a = 2 * math.pi * k / 12
            co.v.append((rr * math.cos(a), rr * math.sin(a), z))
            co.uv.append((0, 0))
    for i in range(6):
        for k in range(12):
            a, b_ = i * 12 + k, i * 12 + (k + 1) % 12
            co.f.append((a, b_, b_ + 12, a + 12))
    z = H * 0.05
    level = 0
    while z < H * 0.985:
        rel = z / H
        L_full = base_r * (1 - rel) ** 0.92 * g.uniform(0.88, 1.1) + 0.10
        n_br = max(3, int(5 + 3 * (1 - rel) + g.uniform(-1, 1.5)))
        phase = g.random() * 2 * math.pi
        for bi in range(n_br):
            ang = phase + 2 * math.pi * bi / n_br + g.uniform(-0.3, 0.3)
            L = L_full * g.uniform(0.8, 1.08) * (0.7 if level % 2 else 1.0)
            d = Vector((math.cos(ang), math.sin(ang), 0))
            side = d.cross(UP).normalized()
            droop = (0.12 + 0.40 * (1 - rel)) * L * g.uniform(0.7, 1.25)
            rise = (0.05 + 0.35 * rel) * L
            nseg = 8
            path = []
            for s_ in range(nseg + 1):
                t = s_ / nseg
                p = Vector((0, 0, z)) + d * (L * t) + UP * (rise * t - droop * t * t + 0.35 * droop * t ** 5)
                p += side * (0.05 * L * math.sin(t * 3 + ang * 5))
                path.append(p)
            tang = [(path[min(i + 1, nseg)] - path[max(i - 1, 0)]).normalized() for i in range(nseg + 1)]
            W1 = L * g.uniform(0.55, 0.7)
            ws = [max(0.03, W1 * math.sin(math.pi * (0.15 + 0.85 * i / nseg)) ** 0.5) for i in range(nseg + 1)]
            sds = [tang[i].cross(UP).normalized() for i in range(nseg + 1)]
            ups = [sds[i].cross(tang[i]).normalized() for i in range(nseg + 1)]
            ribbon(fr, path, sds, ups, ws, 0.25)
            # hanging branchlets: the shaggy curtain that makes a spruce read as a spruce
            n2 = int(6 + L * 9 * (0.6 + 0.4 * (1 - rel)))
            for j in range(n2):
                t = g.uniform(0.12, 0.95)
                fi = min(t * nseg, nseg - 1e-4)
                i0 = int(fi)
                p0 = path[i0].lerp(path[i0 + 1], fi - i0)
                td = tang[i0]
                sgn = 1 if j % 2 else -1
                fwd = math.radians(g.uniform(25, 60))
                drop = math.radians(g.uniform(25, 70) * (0.6 + 0.6 * (1 - rel)))
                hd = (td * math.cos(fwd) + sds[i0] * sgn * math.sin(fwd))
                hd.z = 0
                hd.normalize()
                d2 = (hd * math.cos(drop) - UP * math.sin(drop)).normalized()
                l2 = L * g.uniform(0.22, 0.40) * (1 - 0.45 * t) + 0.05
                ns = 4
                pts2 = [p0 + d2 * (l2 * k / ns) - UP * (0.12 * l2 * (k / ns) ** 2) for k in range(ns + 1)]
                s2 = d2.cross(UP).normalized()
                roll = g.uniform(-0.7, 0.7)
                u2 = s2.cross(d2).normalized()
                s2r = (s2 * math.cos(roll) + u2 * math.sin(roll)).normalized()
                u2r = s2r.cross(d2).normalized()
                w2 = [max(0.02, l2 * 0.85 * math.sin(math.pi * (0.2 + 0.8 * k / ns)) ** 0.6) for k in range(ns + 1)]
                ribbon(fr, pts2, [s2r] * (ns + 1), [u2r] * (ns + 1), w2, 0.15, 0.3, 0.98)
            # snow: a lumpy pillow along the top of the branch, plus clumps on it
            if g.random() < 0.92 * snow_amt:
                t0 = g.uniform(0.06, 0.3)
                t1 = g.uniform(0.72, 0.97)
                ns, ring = 12, 9
                o = len(sn.v)
                ph = g.random() * 50
                cover = g.uniform(0.45, 0.75) * snow_amt ** 0.5
                for s_ in range(ns + 1):
                    t = t0 + (t1 - t0) * s_ / ns
                    fi = min(t * nseg, nseg - 1e-4)
                    i0 = int(fi)
                    p0 = path[i0].lerp(path[i0 + 1], fi - i0)
                    env = math.sin(math.pi * s_ / ns) ** 0.45
                    env *= float(smooth(0.30, 0.55, noise.noise(Vector((t * 5, ph * 1.3, 2.0))) * 0.5 + 0.5 + 0.15))
                    lump = 0.65 + 0.7 * (noise.noise(Vector((t * 9, ph, seed * 0.1))) * 0.5 + 0.5)
                    wsn = ws[i0] * cover * env * (0.8 + 0.4 * lump)
                    hs = (0.04 + 0.06 * (1 - rel)) * env * lump * snow_amt
                    for j in range(ring):
                        a_ = math.pi * j / (ring - 1)
                        edge_n = 1 + 0.3 * noise.noise(Vector((t * 14, j * 0.7, ph)))
                        q = p0 + sds[i0] * (-math.cos(a_) * wsn * edge_n) + ups[i0] * (math.sin(a_) * hs - 0.012)
                        q -= ups[i0] * (0.25 * ws[i0] * abs(math.cos(a_)) ** 2 * 0.5)  # follow the frond sag
                        sn.v.append(tuple(q))
                        sn.uv.append((t, j / (ring - 1)))
                for s_ in range(ns):
                    for j in range(ring - 1):
                        a_ = o + s_ * ring + j
                        sn.f.append((a_, a_ + 1, a_ + ring + 1, a_ + ring))
                for k in range(g.randint(1, 3)):
                    t = g.uniform(t0 + 0.1, t1 - 0.05)
                    fi = min(t * nseg, nseg - 1e-4)
                    i0 = int(fi)
                    p0 = path[i0].lerp(path[i0 + 1], fi - i0)
                    sz = g.uniform(0.6, 1.1)
                    snow_blob(sn, p0 + ups[i0] * 0.03, tang[i0], sds[i0], ups[i0], L * 0.09 * sz, ws[i0] * 0.3 * sz,
                              (0.04 + 0.04 * (1 - rel)) * sz, g.random() * 40)
        level += 1
        z += (0.28 + 0.12 * (1 - rel)) * g.uniform(0.8, 1.2) * H / 8
    # a little snow cap on the leader
    snow_blob(sn, Vector((0, 0, H * 0.93)), Vector((1, 0, 0)), Vector((0, 1, 0)), UP, 0.06, 0.06, 0.09, 3.0)
    obs = [fr.build(name + "_fronds", FROND, coll), sn.build(name + "_snow", SNOW_B, coll),
           tr.build(name + "_trunk", BARK, coll), co.build(name + "_core", CORE, coll)]
    return obs, base_r * 1.12


TREETEST = "treetest" in (sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])


# --------------------------------------------------------------------------- terrain meshes
print("terrain", flush=True)
NR, NA = 90, 140
r0 = 0.12
rs = [r0 + (R_SKY + 0.6 - r0) * (i / (NR - 1)) ** 1.9 for i in range(NR)]
azs = [GROUND_AZ[0] + (GROUND_AZ[1] - GROUND_AZ[0]) * k / (NA - 1) for k in range(NA)]
gv, gu, gf = [], [], []
for i, r in enumerate(rs):
    for k, az in enumerate(azs):
        d = az_dir(az)
        x, y = C.x + d.x * r, max(C.y + d.y * r, 2.47)
        gv.append((x, y, terrain(x, y)))
        gu.append(((az - GROUND_AZ[0]) / (GROUND_AZ[1] - GROUND_AZ[0]),
                   (math.sqrt(r) - math.sqrt(r0)) / (math.sqrt(R_SKY + 0.6) - math.sqrt(r0))))
for i in range(NR - 1):
    for k in range(NA - 1):
        a = i * NA + k
        gf.append((a, a + NA, a + NA + 1, a + 1))
GROUND_MAT = snow_material("GroundSnow")
ground = link(bpy.data.objects.new("Ground", mk_mesh("Ground", gv, gf, gu)))
ground.data.materials.append(GROUND_MAT)
np.savez(os.path.join(TEX, "outdoor_ground.npz"), v=np.array(gv, np.float32), f=np.array(gf, np.int32),
         uv=np.array(gu, np.float32))

# far terrain: rings from R_SKY out to 1.6 km (valley, hills)
far_rs = [R_SKY - 0.5 + (1600 - R_SKY) * (i / 79) ** 2.2 for i in range(80)]
far_az = [-110 + 240 * k / 239 for k in range(240)]
fv, ff = [], []
for r in far_rs:
    for az in far_az:
        d = az_dir(az)
        x, y = C.x + d.x * r, C.y + d.y * r
        fv.append((x, y, terrain(x, y) if y > 2.47 else terrain(x, 2.47)))
for i in range(len(far_rs) - 1):
    for k in range(len(far_az) - 1):
        a = i * len(far_az) + k
        ff.append((a, a + len(far_az), a + len(far_az) + 1, a + 1))
FAR_MAT = snow_material("FarSnow")
far = link(bpy.data.objects.new("TerrainFar", mk_mesh("TerrainFar", fv, ff)))
far.data.materials.append(FAR_MAT)

# mountains 1.4 .. 7 km
print("mountains", flush=True)
mv, mf = [], []
m_rs = [1400 + 5600 * (i / 59) ** 1.4 for i in range(60)]
m_az = [-120 + 260 * k / 519 for k in range(520)]
for r in m_rs:
    for az in m_az:
        d = az_dir(az)
        x, y = C.x + d.x * r, C.y + d.y * r
        p = Vector((x * 0.00055, y * 0.00055, 0.5))
        ridge = noise.ridged_multi_fractal(p, 0.95, 2.1, 6, 1.0, 2.0, noise_basis='PERLIN_ORIGINAL')
        base = noise.noise(p * 0.35 + Vector((3, 1, 0))) * 0.5 + 0.5
        fall = float(smooth(1400, 3200, r)) * (1 - 0.35 * float(smooth(4500, 7000, r)))
        saddle = 1 - 0.55 * math.exp(-((az - MOON_AZ + 2) / 9.0) ** 2)
        h = (120 + 520 * base + 240 * max(ridge, 0) ** 1.5) * fall * saddle - 60 * (1 - fall)
        mv.append((x, y, h + terrain(x, y) * 0.2))
for i in range(len(m_rs) - 1):
    for k in range(len(m_az) - 1):
        a = i * len(m_az) + k
        mf.append((a, a + len(m_az), a + len(m_az) + 1, a + 1))
mnt_mat = bpy.data.materials.new("Mountain")
nt = mnt_mat.node_tree
b = nt.nodes["Principled BSDF"]
geo = nt.nodes.new("ShaderNodeNewGeometry")
sep = nt.nodes.new("ShaderNodeSeparateXYZ")
nt.links.new(geo.outputs["Normal"], sep.inputs[0])
nz = nt.nodes.new("ShaderNodeTexNoise")
nz.inputs["Scale"].default_value = 0.004
nz.inputs["Detail"].default_value = 10
tcm = nt.nodes.new("ShaderNodeTexCoord")
nt.links.new(tcm.outputs["Object"], nz.inputs["Vector"])
add_ = nt.nodes.new("ShaderNodeMath")
add_.operation = 'MULTIPLY_ADD'
add_.inputs[1].default_value = 0.35
nt.links.new(nz.outputs["Fac"], add_.inputs[0])
nt.links.new(sep.outputs["Z"], add_.inputs[2])
ramp = nt.nodes.new("ShaderNodeValToRGB")
ramp.color_ramp.elements[0].position = 0.80
ramp.color_ramp.elements[0].color = (0.035, 0.035, 0.04, 1)
ramp.color_ramp.elements[1].position = 0.93
ramp.color_ramp.elements[1].color = (0.80, 0.84, 0.92, 1)
nt.links.new(add_.outputs[0], ramp.inputs[0])
# forest speckle low on the slopes
sepp = nt.nodes.new("ShaderNodeSeparateXYZ")
nt.links.new(geo.outputs["Position"], sepp.inputs[0])
alt = nt.nodes.new("ShaderNodeMapRange")
alt.inputs["From Min"].default_value = 120
alt.inputs["From Max"].default_value = 320
alt.inputs["To Min"].default_value = 1
alt.inputs["To Max"].default_value = 0
nt.links.new(sepp.outputs["Z"], alt.inputs["Value"])
vor = nt.nodes.new("ShaderNodeTexVoronoi")
vor.inputs["Scale"].default_value = 0.12
nt.links.new(tcm.outputs["Object"], vor.inputs["Vector"])
fm = nt.nodes.new("ShaderNodeMath")
fm.operation = 'MULTIPLY'
nt.links.new(alt.outputs["Result"], fm.inputs[0])
gt = nt.nodes.new("ShaderNodeMath")
gt.operation = 'LESS_THAN'
gt.inputs[1].default_value = 0.55
nt.links.new(vor.outputs["Distance"], gt.inputs[0])
nt.links.new(gt.outputs[0], fm.inputs[1])
mixf, mA, mB, mR = mixrgb(nt)
nt.links.new(fm.outputs[0], mixf.inputs[0])
nt.links.new(ramp.outputs["Color"], mA)
mB.default_value = (0.01, 0.02, 0.015, 1)
nt.links.new(mR, b.inputs["Base Color"])
b.inputs["Roughness"].default_value = 0.7
add_haze(mnt_mat)
add_haze(FAR_MAT)
mtn = link(bpy.data.objects.new("Mountains", mk_mesh("Mountains", mv, mf)))
mtn.data.materials.append(mnt_mat)

# --------------------------------------------------------------------------- world: night sky, stars, moon
print("sky", flush=True)
world = bpy.data.worlds.new("Night")
scene.world = world
nt = world.node_tree
nt.nodes.clear()
out = nt.nodes.new("ShaderNodeOutputWorld")
tc = nt.nodes.new("ShaderNodeTexCoord")
sep = nt.nodes.new("ShaderNodeSeparateXYZ")
nt.links.new(tc.outputs["Generated"], sep.inputs[0])
grad = nt.nodes.new("ShaderNodeValToRGB")
cr = grad.color_ramp
cr.elements[0].position = 0.0
cr.elements[0].color = (0.030, 0.040, 0.062, 1)
cr.elements[1].position = 0.55
cr.elements[1].color = (0.0028, 0.0045, 0.0105, 1)
e = cr.elements.new(0.12)
e.color = (0.013, 0.019, 0.034, 1)
nt.links.new(sep.outputs["Z"], grad.inputs[0])
# moon glow (all rays: it also tints the sky light a touch)
MD = az_dir(MOON_AZ, MOON_EL)
dp = nt.nodes.new("ShaderNodeVectorMath")
dp.operation = 'DOT_PRODUCT'
dp.inputs[1].default_value = tuple(MD)
nt.links.new(tc.outputs["Generated"], dp.inputs[0])
glow = nt.nodes.new("ShaderNodeMath")  # exp(k*(dot-1))
glow.operation = 'MULTIPLY_ADD'
glow.inputs[1].default_value = 60.0
glow.inputs[2].default_value = -60.0
nt.links.new(dp.outputs["Value"], glow.inputs[0])
ex = nt.nodes.new("ShaderNodeMath")
ex.operation = 'EXPONENT'
nt.links.new(glow.outputs[0], ex.inputs[0])
glow2 = nt.nodes.new("ShaderNodeMath")
glow2.operation = 'MULTIPLY_ADD'
glow2.inputs[1].default_value = 900.0
glow2.inputs[2].default_value = -900.0
nt.links.new(dp.outputs["Value"], glow2.inputs[0])
ex2 = nt.nodes.new("ShaderNodeMath")
ex2.operation = 'EXPONENT'
nt.links.new(glow2.outputs[0], ex2.inputs[0])
gsum = nt.nodes.new("ShaderNodeMath")
gsum.operation = 'MULTIPLY_ADD'
gsum.inputs[1].default_value = 0.6
nt.links.new(ex2.outputs[0], gsum.inputs[0])
nt.links.new(ex.outputs[0], gsum.inputs[2])
gcol, gA, gB, gR = mixrgb(nt, 'ADD', 1.0)
nt.links.new(grad.outputs["Color"], gA)
gscale, sA, sB, sR = mixrgb(nt, 'MULTIPLY', 1.0)
sA.default_value = (0.055, 0.060, 0.070, 1)
nt.links.new(gsum.outputs[0], sB)
nt.links.new(sR, gB)
# thin high cloud, lit from the moon side
cl = nt.nodes.new("ShaderNodeTexNoise")
cl.noise_dimensions = '3D'
cl.inputs["Scale"].default_value = 2.2
cl.inputs["Detail"].default_value = 8
cl.inputs["Roughness"].default_value = 0.6
cmap = nt.nodes.new("ShaderNodeMapping")
cmap.inputs["Scale"].default_value = (1.0, 1.0, 5.0)
nt.links.new(tc.outputs["Generated"], cmap.inputs["Vector"])
nt.links.new(cmap.outputs["Vector"], cl.inputs["Vector"])
cr2 = nt.nodes.new("ShaderNodeMapRange")
cr2.inputs["From Min"].default_value = 0.52
cr2.inputs["From Max"].default_value = 0.75
nt.links.new(cl.outputs["Fac"], cr2.inputs["Value"])
band = nt.nodes.new("ShaderNodeMapRange")  # clouds live low in the sky
band.inputs["From Min"].default_value = 0.05
band.inputs["From Max"].default_value = 0.40
band.inputs["To Min"].default_value = 1.0
band.inputs["To Max"].default_value = 0.0
nt.links.new(sep.outputs["Z"], band.inputs["Value"])
cm = nt.nodes.new("ShaderNodeMath")
cm.operation = 'MULTIPLY'
nt.links.new(cr2.outputs["Result"], cm.inputs[0])
nt.links.new(band.outputs["Result"], cm.inputs[1])
cm2 = nt.nodes.new("ShaderNodeMath")
cm2.operation = 'MULTIPLY'
cm2.inputs[1].default_value = 0.55
nt.links.new(cm.outputs[0], cm2.inputs[0])
clcol, cA, cB, cR = mixrgb(nt)
nt.links.new(cm2.outputs[0], clcol.inputs[0])
nt.links.new(gR, cA)
cloudlit = nt.nodes.new("ShaderNodeMath")
cloudlit.operation = 'MULTIPLY_ADD'
cloudlit.inputs[1].default_value = 3.0
cloudlit.inputs[2].default_value = 0.02
nt.links.new(ex.outputs[0], cloudlit.inputs[0])
clc = nt.nodes.new("ShaderNodeCombineColor")
cmul = [nt.nodes.new("ShaderNodeMath") for _ in range(3)]
for i, (cmn, k) in enumerate(zip(cmul, (0.62, 0.66, 0.78))):
    cmn.operation = 'MULTIPLY'
    cmn.inputs[1].default_value = k * 0.06
    nt.links.new(cloudlit.outputs[0], cmn.inputs[0])
    nt.links.new(cmn.outputs[0], clc.inputs[i])
nt.links.new(clc.outputs["Color"], cB)
# stars (camera rays only), dimmed by cloud and near the moon
vs = nt.nodes.new("ShaderNodeTexVoronoi")
vs.inputs["Scale"].default_value = 260.0
vs.inputs["Randomness"].default_value = 1.0
nt.links.new(tc.outputs["Generated"], vs.inputs["Vector"])
sz = nt.nodes.new("ShaderNodeMapRange")
sz.inputs["From Min"].default_value = 0.0
sz.inputs["From Max"].default_value = 0.11
sz.inputs["To Min"].default_value = 1.0
sz.inputs["To Max"].default_value = 0.0
nt.links.new(vs.outputs["Distance"], sz.inputs["Value"])
sc_ = nt.nodes.new("ShaderNodeSeparateColor")
nt.links.new(vs.outputs["Color"], sc_.inputs[0])
pw = nt.nodes.new("ShaderNodeMath")  # few bright, many faint
pw.operation = 'POWER'
pw.inputs[1].default_value = 9.0
nt.links.new(sc_.outputs[0], pw.inputs[0])
st = nt.nodes.new("ShaderNodeMath")
st.operation = 'MULTIPLY'
nt.links.new(sz.outputs["Result"], st.inputs[0])
nt.links.new(pw.outputs[0], st.inputs[1])
st2 = nt.nodes.new("ShaderNodeMath")
st2.operation = 'MULTIPLY'
st2.inputs[1].default_value = 1.6
nt.links.new(st.outputs[0], st2.inputs[0])
ncl = nt.nodes.new("ShaderNodeMath")
ncl.operation = 'SUBTRACT'
ncl.inputs[0].default_value = 1.0
nt.links.new(cm.outputs[0], ncl.inputs[1])
st3 = nt.nodes.new("ShaderNodeMath")
st3.operation = 'MULTIPLY'
nt.links.new(st2.outputs[0], st3.inputs[0])
nt.links.new(ncl.outputs[0], st3.inputs[1])
hz = nt.nodes.new("ShaderNodeMapRange")  # extinction toward the horizon
hz.inputs["From Min"].default_value = 0.0
hz.inputs["From Max"].default_value = 0.25
nt.links.new(sep.outputs["Z"], hz.inputs["Value"])
st4 = nt.nodes.new("ShaderNodeMath")
st4.operation = 'MULTIPLY'
nt.links.new(st3.outputs[0], st4.inputs[0])
nt.links.new(hz.outputs["Result"], st4.inputs[1])
# moon disc with maria
cosr = math.cos(math.radians(0.62))
mdisc = nt.nodes.new("ShaderNodeMapRange")
mdisc.inputs["From Min"].default_value = cosr - 0.0000045
mdisc.inputs["From Max"].default_value = cosr + 0.0000045
nt.links.new(dp.outputs["Value"], mdisc.inputs["Value"])
mn = nt.nodes.new("ShaderNodeTexNoise")
mn.inputs["Scale"].default_value = 160.0
mn.inputs["Detail"].default_value = 6
nt.links.new(tc.outputs["Generated"], mn.inputs["Vector"])
mr2 = nt.nodes.new("ShaderNodeMapRange")
mr2.inputs["From Min"].default_value = 0.35
mr2.inputs["From Max"].default_value = 0.65
mr2.inputs["To Min"].default_value = 0.62
mr2.inputs["To Max"].default_value = 1.0
nt.links.new(mn.outputs["Fac"], mr2.inputs["Value"])
mb = nt.nodes.new("ShaderNodeMath")
mb.operation = 'MULTIPLY'
nt.links.new(mdisc.outputs["Result"], mb.inputs[0])
nt.links.new(mr2.outputs["Result"], mb.inputs[1])
mb2 = nt.nodes.new("ShaderNodeMath")
mb2.operation = 'MULTIPLY'
mb2.inputs[1].default_value = 1.8
nt.links.new(mb.outputs[0], mb2.inputs[0])
emitsum = nt.nodes.new("ShaderNodeMath")
emitsum.operation = 'ADD'
nt.links.new(st4.outputs[0], emitsum.inputs[0])
nt.links.new(mb2.outputs[0], emitsum.inputs[1])
lp = nt.nodes.new("ShaderNodeLightPath")
cam_only = nt.nodes.new("ShaderNodeMath")
cam_only.operation = 'MULTIPLY'
nt.links.new(emitsum.outputs[0], cam_only.inputs[0])
nt.links.new(lp.outputs["Is Camera Ray"], cam_only.inputs[1])
fin, fA, fB, fR = mixrgb(nt, 'ADD', 1.0)
nt.links.new(cR, fA)
mcol, mcA, mcB, mcR = mixrgb(nt, 'MULTIPLY', 1.0)
mcA.default_value = (1.0, 0.94, 0.82, 1)
nt.links.new(cam_only.outputs[0], mcB)
nt.links.new(mcR, fB)
bg = nt.nodes.new("ShaderNodeBackground")
nt.links.new(fR, bg.inputs["Color"])
nt.links.new(bg.outputs[0], out.inputs[0])

# --------------------------------------------------------------------------- lights
moon_l = bpy.data.lights.new("Moonlight", 'SUN')
moon_l.energy = 0.55
moon_l.color = (0.72, 0.80, 1.0)
moon_l.angle = math.radians(0.6)
mo = link(bpy.data.objects.new("Moonlight", moon_l))
mo.rotation_euler = (-az_dir(LIGHT_AZ, LIGHT_EL)).to_track_quat('-Z', 'Y').to_euler()

win_l = bpy.data.lights.new("WindowSpill", 'AREA')
win_l.shape = 'RECTANGLE'
win_l.size, win_l.size_y = 1.6, 1.65
win_l.energy = 9.0
win_l.color = (1.0, 0.58, 0.28)
wo = link(bpy.data.objects.new("WindowSpill", win_l))
wo.location = (C.x, 2.56, C.z)
wo.rotation_euler = (math.radians(90), 0, 0)  # -Z of the light -> +Y (out into the snow)

# --------------------------------------------------------------------------- the near world: firs, fence, lamp
print("trees", flush=True)
CARD_COLL = bpy.data.collections.new("Cards")
scene.collection.children.link(CARD_COLL)
if TREETEST:
    obs, rad = fir("T", 8.6, 100, CARD_COLL, 0.9, 0.95)
    tp = az_dir(34) * 6.5 + C
    for o in obs:
        o.location = (tp.x, tp.y, terrain(tp.x, tp.y))
    tc_ = bpy.data.cameras.new("T")
    tc_.lens_unit = 'FOV'
    tc_.sensor_fit = 'VERTICAL'
    tc_.angle_y = math.radians(55)
    to_ = link(bpy.data.objects.new("T", tc_))
    to_.location = C
    to_.rotation_euler = (Vector((tp.x, tp.y, 3.6)) - C).to_track_quat('-Z', 'Y').to_euler()
    scene.camera = to_
    scene.render.resolution_x, scene.render.resolution_y = 720, 900
    scene.cycles.samples = 48
    scene.view_settings.view_transform = 'AgX'
    scene.render.image_settings.color_mode = 'RGB'
    scene.render.filepath = os.path.join(QC, "treetest.png")
    FROND_IMG.filepath_raw = os.path.join(QC, "frond.png")
    FROND_IMG.file_format = 'PNG'
    FROND_IMG.save()
    bpy.ops.render.render(write_still=True)
    sys.exit(0)
items = []  # dict(name, objs, base, w, h, kind)


def place(obs, loc, rot):
    for o in obs:
        o.location = loc
        o.rotation_euler = (0, 0, rot)


# near + mid firs (become impostor cards), placed by (az from the window, distance, height).
# Kept clear: the moon (az 11..27) and the finale corridor (az -13..18 closer than ~9 m: the wish lights settle at y 9.2)
NEAR = [(34, 6.5, 8.6), (52, 8.5, 10.5), (-28, 6.0, 8.0), (-45, 8.0, 9.6), (-65, 7.5, 9.0), (70, 7.0, 9.4),
        (40, 12.5, 7.4), (-12, 11.0, 6.4)]
MID = [(30, 16, 11.0), (40, 20, 12.5), (31, 26, 12.0), (48, 15, 11.8), (55, 24, 13.5), (4, 15, 9.0), (-3, 21, 10.5),
       (7, 26, 9.5), (-18, 16, 10.5), (-30, 14, 12.0), (-26, 22, 12.0), (-42, 18, 11.5), (-55, 13, 11.0),
       (62, 17, 12.5)]
NEAR = [(C.x + az_dir(a).x * r, C.y + az_dir(a).y * r, h) for a, r, h in NEAR]
MID = [(C.x + az_dir(a).x * r, C.y + az_dir(a).y * r, h) for a, r, h in MID]
for n, (x, y, h) in enumerate(NEAR + MID):
    seed = 100 + n
    obs, rad = fir(f"Fir{n}", h, seed, CARD_COLL, snow_amt=rng.uniform(0.75, 1.0), slender=rng.uniform(0.85, 1.05))
    base = Vector((x, y, terrain(x, y) - 0.05))
    place(obs, base, rng.random() * 6.28)
    items.append(dict(name=f"Fir{n}", objs=obs, base=base, w=rad * 2.15, h=h + 0.6, kind="tree", near=n < len(NEAR)))

# forest beyond the sky radius: instanced variants (rendered in the sky strip, not cards)
VAR = bpy.data.collections.new("FirVariants")
scene.collection.children.link(VAR)
VAR.hide_render = False
variants = []
for vi in range(6):
    vc = bpy.data.collections.new(f"FirVar{vi}")
    VAR.children.link(vc)
    obs, _ = fir(f"FirV{vi}", 1.0 * 12, 900 + vi, vc, snow_amt=rng.uniform(0.7, 1.0), slender=rng.uniform(0.8, 1.0))
    variants.append(vc)
bpy.context.view_layer.layer_collection.children["FirVariants"].exclude = True
FOREST = bpy.data.collections.new("Forest")
scene.collection.children.link(FOREST)
g = random.Random(77)
n_inst = 0
for _ in range(14000 if not QUICK else 4000):
    r = R_SKY + 6 + (1100 - R_SKY) * g.random() ** 2.0
    az = g.uniform(-100, 110)
    d = az_dir(az)
    x, y = C.x + d.x * r, C.y + d.y * r
    if y < 2.5:
        continue
    # the valley toward the moon stays open until the far hills
    va = math.exp(-((az - 14.0) / 20.0) ** 2) * (1 - float(smooth(420, 750, r)))
    clump = float(smooth(0.35, 0.62, fbm2(x * 0.02, y * 0.02, 3, 21) * 0.5 + 0.5))
    dens = (0.25 + 0.75 * clump) * (1 - va)
    if g.random() > dens:
        continue
    e = bpy.data.objects.new("ft", None)
    e.instance_type = 'COLLECTION'
    e.instance_collection = variants[g.randrange(6)]
    e.location = (x, y, terrain(x, y) - 0.2)
    s_ = g.uniform(0.6, 1.25) * (1 + 0.25 * min(r / 600, 1))
    e.scale = (s_, s_, s_ * g.uniform(0.9, 1.15))
    e.rotation_euler = (0, 0, g.random() * 6.28)
    FOREST.objects.link(e)
    n_inst += 1
print("forest instances", n_inst, flush=True)

# split-rail fence across the field (one plane: the card is the fence itself)
FENCE_Y = 12.8
fence = Acc()
fsnow = Acc()


def fbox(acc, p0, p1, w, h, top_snow=None):
    """Box from p0 to p1 (axis along the segment), cross-section w x h."""
    p0, p1 = Vector(p0), Vector(p1)
    ax = (p1 - p0).normalized()
    sd = ax.cross(UP).normalized() if abs(ax.z) < 0.9 else Vector((1, 0, 0))
    up = sd.cross(ax).normalized()
    o = len(acc.v)
    for p in (p0, p1):
        for a, b_ in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            acc.v.append(tuple(p + sd * a * w / 2 + up * b_ * h / 2))
            acc.uv.append((0, 0))
    for f in ((0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (3, 2, 1, 0), (4, 5, 6, 7)):
        acc.f.append(tuple(o + i for i in f))
    if top_snow is not None:
        o = len(top_snow.v)
        ring = 6
        for s in range(9):
            t = s / 8
            p = p0.lerp(p1, t) + up * h / 2
            env = math.sin(math.pi * (0.04 + 0.92 * t)) ** 0.3
            hs = 0.05 * env * (0.8 + 0.4 * noise.noise(Vector((p.x * 3, p.y * 3, 1))))
            for j in range(ring):
                a = math.pi * j / (ring - 1)
                top_snow.v.append(tuple(p + sd * (-math.cos(a) * w * 0.62) + up * (math.sin(a) * hs - 0.01)))
                top_snow.uv.append((0, 0))
        for s in range(8):
            for j in range(ring - 1):
                a = o + s * ring + j
                top_snow.f.append((a, a + 1, a + ring + 1, a + ring))


xs = np.arange(-12.0, 4.01, 2.5)
for i, xp in enumerate(xs):
    yp = FENCE_Y + 0.15 * math.sin(i * 1.7)
    zg = terrain(xp, yp)
    lean = rng.uniform(-0.05, 0.05)
    fbox(fence, (xp, yp, zg - 0.3), (xp + lean, yp, zg + 1.15), 0.13, 0.12, fsnow)
    if i + 1 < len(xs):
        xq = xs[i + 1]
        yq = FENCE_Y + 0.15 * math.sin((i + 1) * 1.7)
        zq = terrain(xq, yq)
        for hh in (0.45, 0.92):
            fbox(fence, (xp - 0.05, yp - 0.07, zg + hh + rng.uniform(-0.04, 0.04)),
                 (xq + 0.05, yq - 0.07, zq + hh + rng.uniform(-0.04, 0.04)), 0.09, 0.11, fsnow)
fo = fence.build("Fence", WOOD, CARD_COLL, smooth_=False)
fs = fsnow.build("FenceSnow", SNOW_B, CARD_COLL)
fz = [terrain(float(x_), FENCE_Y) for x_ in xs]
items.append(dict(name="Fence", objs=[fo, fs], base=Vector((float(xs.mean()), FENCE_Y, min(fz))),
                  w=float(xs[-1] - xs[0]) + 0.6, h=1.9 + max(fz) - min(fz), kind="fence", near=True))

# lamp post with a warm lantern
_ld = az_dir(9.0) * 9.0 + C
LAMP = Vector((_ld.x, _ld.y, terrain(_ld.x, _ld.y)))
lp_ = Acc()
lsn = Acc()
fbox(lp_, LAMP + Vector((0, 0, -0.3)), LAMP + Vector((0, 0, 2.35)), 0.13, 0.13, None)
fbox(lp_, LAMP + Vector((0, 0, 2.2)), LAMP + Vector((0.5, 0, 2.2)), 0.07, 0.08, lsn)
lo_post = lp_.build("LampPost", WOOD, CARD_COLL, smooth_=False)
lant = Acc()
lc = LAMP + Vector((0.45, 0, 1.92))
fbox(lant, lc + Vector((0, 0, -0.16)), lc + Vector((0, 0, 0.14)), 0.17, 0.17, None)
lant_o = lant.build("LanternGlass", LAMP_GLASS, CARD_COLL, smooth_=False)
cage = Acc()
fbox(cage, lc + Vector((0, 0, 0.14)), lc + Vector((0, 0, 0.22)), 0.23, 0.23, lsn)
fbox(cage, lc + Vector((0, 0, -0.19)), lc + Vector((0, 0, -0.15)), 0.21, 0.21, None)
for sx_, sy_ in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
    fbox(cage, lc + Vector((sx_ * 0.088, sy_ * 0.088, -0.16)), lc + Vector((sx_ * 0.088, sy_ * 0.088, 0.15)), 0.02, 0.02, None)
fbox(cage, lc + Vector((0, 0, 0.22)), lc + Vector((0, 0, 0.30)), 0.02, 0.02, None)
cage_o = cage.build("LanternCage", IRON, CARD_COLL, smooth_=False)
lsn_o = lsn.build("LampSnow", SNOW_B, CARD_COLL)
lamp_l = bpy.data.lights.new("LampLight", 'POINT')
lamp_l.energy = 22.0
lamp_l.color = (1.0, 0.60, 0.30)
lamp_l.shadow_soft_size = 0.06
lamp_lo = link(bpy.data.objects.new("LampLight", lamp_l))
lamp_lo.location = lc
items.append(dict(name="Lamp", objs=[lo_post, lant_o, cage_o, lsn_o], base=LAMP.copy(), w=1.25, h=3.05, kind="lamp",
                  near=True, center_x=0.2))

# --------------------------------------------------------------------------- 1) the sky strip (everything beyond R_SKY)
SAMPLES = 32 if QUICK else 160
scene.cycles.samples = SAMPLES
cam = bpy.data.cameras.new("Pano")
cam.type = 'PANO'
cam.panorama_type = 'EQUIRECTANGULAR'
cam.longitude_min, cam.longitude_max = math.radians(LON[0]), math.radians(LON[1])
cam.latitude_min, cam.latitude_max = math.radians(LAT[0]), math.radians(LAT[1])
cam.clip_start = R_SKY
cam.clip_end = 20000
pano = link(bpy.data.objects.new("Pano", cam))
pano.location = C
pano.rotation_euler = (math.radians(90), 0, 0)
scene.camera = pano
ground.visible_camera = False  # (also clipped; belt and braces)
for it in items:
    for o in it["objs"]:
        o.visible_camera = False
scene.render.resolution_x, scene.render.resolution_y = (SKY_W // 2, SKY_H // 2) if QUICK else (SKY_W, SKY_H)
scene.render.film_transparent = False
scene.render.image_settings.color_mode = 'RGB'
scene.render.filepath = os.path.join(TEX, "outdoor_sky.png")
print("render sky", flush=True)
bpy.ops.render.render(write_still=True)

# --------------------------------------------------------------------------- 2) impostor cards
print("render cards", flush=True)
ATW, ATH = 4096, 4096
for it in items:
    dist = (it["base"].xy - C.xy).length
    it["dist"] = dist
    px_per_m = min(150.0, 2600.0 / max(dist, 1.0))
    it["tw"] = int(max(64, min(2048, it["w"] * px_per_m)) // 16 * 16)
    it["th"] = int(max(128, min(1024, it["h"] * px_per_m)) // 16 * 16)


def pack(scale):
    x = y = shelf = 0
    for it in sorted(items, key=lambda i: -i["th"]):
        tw, th = int(it["tw"] * scale) // 8 * 8, int(it["th"] * scale) // 8 * 8
        if x + tw > ATW:
            x, y, shelf = 0, y + shelf + 4, 0
        if y + th > ATH:
            return False
        it["rect"] = (x, y, tw, th)
        x += tw + 4
        shelf = max(shelf, th)
    return True


sc_ = 1.0
while not pack(sc_):
    sc_ *= 0.94
print("atlas scale", round(sc_, 3), flush=True)

ocam = bpy.data.cameras.new("Ortho")
ocam.type = 'ORTHO'
oc_ = link(bpy.data.objects.new("Ortho", ocam))
scene.camera = oc_
scene.render.film_transparent = True
scene.render.image_settings.color_mode = 'RGBA'
atlas = np.zeros((ATH, ATW, 4), np.float32)
far.visible_camera = mtn.visible_camera = False
for o in FOREST.objects:
    o.visible_camera = False
scene.cycles.samples = 24 if QUICK else 128
cards_out = []
for it in items:
    x, y, tw, th = it["rect"]
    if it["kind"] == "fence":
        dirh = Vector((0, 1, 0))
    else:
        dirh = (it["base"].xy - C.xy).normalized().to_3d()
    right = dirh.cross(UP).normalized()  # +X when looking +Y
    for o in it["objs"]:
        o.visible_camera = True
    ctr = it["base"] + right * it.get("center_x", 0.0) + UP * (it["h"] / 2 - 0.45)
    oc_.location = ctr - dirh * 40
    oc_.rotation_euler = dirh.to_track_quat('-Z', 'Y').to_euler()
    scene.render.resolution_x, scene.render.resolution_y = tw, th
    aw = it["w"] if it["w"] >= it["h"] else it["h"] * tw / th
    ah = it["h"] if it["h"] >= it["w"] else it["w"] * th / tw
    ocam.ortho_scale = max(aw, ah)
    ocam.clip_start, ocam.clip_end = 1, 120
    path = os.path.join(QC or TEX, f"_card_{it['name']}.png")
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    im = bpy.data.images.load(path)
    px = np.array(im.pixels[:], np.float32).reshape(th, tw, 4)[::-1]
    bpy.data.images.remove(im)
    os.remove(path)
    # dilate colour under transparent texels (avoid dark fringes on the alpha edge)
    rgb, a = px[..., :3].copy(), px[..., 3:4]
    acc, wsum = rgb * (a > 0.02), (a > 0.02).astype(np.float32)
    for _ in range(6):
        k = lambda q: (np.roll(q, 1, 0) + np.roll(q, -1, 0) + np.roll(q, 1, 1) + np.roll(q, -1, 1))
        acc2, w2 = acc + k(acc), wsum + k(wsum)
        acc, wsum = np.where(wsum > 0, acc, acc2), np.where(wsum > 0, wsum, w2)
    fill = acc / np.maximum(wsum, 1e-6)
    px[..., :3] = np.where(a > 0.02, rgb, fill)
    atlas[y:y + th, x:x + tw] = px
    for o in it["objs"]:
        o.visible_camera = False
    cards_out.append(dict(name=it["name"], kind=it["kind"], base=list(it["base"]), dir=list(dirh), right=list(right),
                          w=aw, h=ah, cx=it.get("center_x", 0.0), z0=it["base"].z + it["h"] / 2 - 0.45 - ah / 2,
                          rect=[x / ATW, y / ATH, tw / ATW, th / ATH], dist=it["dist"]))
save_np(os.path.join(TEX, "outdoor_cards.png"), atlas)

# --------------------------------------------------------------------------- 3) bake the near snowfield
print("bake ground", flush=True)
for it in items:
    for o in it["objs"]:
        o.visible_camera = True
ground.visible_camera = True
GW = 1024 if QUICK else 2048
bimg = bpy.data.images.new("GroundBake", GW, GW, float_buffer=True)
nt = GROUND_MAT.node_tree
bn = nt.nodes.new("ShaderNodeTexImage")
bn.image = bimg
nt.nodes.active = bn
for o in scene.objects:
    o.select_set(False)
ground.select_set(True)
bpy.context.view_layer.objects.active = ground
scene.cycles.samples = 64 if QUICK else 384
scene.render.bake.margin = 8
bpy.ops.object.bake(type='COMBINED')
gp = np.array(bimg.pixels[:], np.float32).reshape(GW, GW, 4)[::-1]
save_np(os.path.join(TEX, "outdoor_ground.png"), to_srgb(gp[..., :3] * 2 ** EXPO))

# --------------------------------------------------------------------------- layout for build_cabin.py
lamp_glow = list(lc)
json.dump(dict(C=list(C), R=R_SKY, lon=LON, lat=LAT, ground_az=GROUND_AZ, moon=dict(az=MOON_AZ, el=MOON_EL, r=0.62),
               lamp=lamp_glow, cards=cards_out, atlas=[ATW, ATH]),
          open(os.path.join(TEX, "outdoor_layout.json"), "w"), indent=1)

if QC:  # a straight preview through the window for judging the whole landscape at once
    scene.render.film_transparent = False
    for o in FOREST.objects:
        o.visible_camera = True
    far.visible_camera = mtn.visible_camera = True
    pc = bpy.data.cameras.new("Prev")
    pc.lens_unit = 'FOV'
    pc.sensor_fit = 'VERTICAL'
    pc.angle_y = math.radians(30)
    po = link(bpy.data.objects.new("Prev", pc))
    po.location = (-0.8, -2.0, 1.6)
    po.rotation_euler = (Vector((-3.6, 12, 2.2)) - po.location).to_track_quat('-Z', 'Y').to_euler()
    scene.camera = po
    scene.render.resolution_x, scene.render.resolution_y = 1280, 720
    scene.cycles.samples = 64
    scene.view_settings.view_transform = 'AgX'
    scene.render.image_settings.color_mode = 'RGB'
    scene.render.filepath = os.path.join(QC, "outdoor_preview_agx.png")
    bpy.ops.render.render(write_still=True)
print("BACKDROP DONE", flush=True)
