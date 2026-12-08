"""Transparent 256px thumbnail per wish variant for the website's ornament picker.

blender -b --factory-startup -P tree/render_thumbs.py
Out: site/public/thumbs/<variant>.webp
"""
import bpy, math, os
from mathutils import Vector

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "site", "public", "thumbs")
os.makedirs(OUT, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=os.path.join(ROOT, "site", "public", "models", "ikons_wish_ornaments.glb"))
sc = bpy.context.scene
cap = bpy.data.objects["WishCap"]
items = [o for o in bpy.data.objects if o.name.startswith("Wish_") and o.type == 'MESH']
for o in items:
    o.matrix_world.translation = (0, 0, 0)
    o.hide_render = True
cap.matrix_world.translation = (0, 0, 0)

w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.05, 0.035, 0.025, 1)  # warm room bounce for metals
for loc, e, col in (((1.2, -1.6, 0.9), 60, (1, .78, .55)), ((-1.4, -0.8, 0.3), 25, (.75, .82, 1)), ((0.2, 1.4, 1.0), 40, (1, .9, .8))):
    l = bpy.data.lights.new("l", 'AREA'); l.energy = e; l.size = 1.0; l.color = col
    ob = bpy.data.objects.new("l", l); sc.collection.objects.link(ob); ob.location = loc
    ob.rotation_euler = (Vector((0, 0, -0.04)) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
cam = bpy.data.cameras.new("c"); cam.type = 'ORTHO'
co = bpy.data.objects.new("c", cam); sc.collection.objects.link(co); sc.camera = co
co.rotation_euler = (math.pi / 2 - 0.12, 0, 0)

sc.render.engine = 'CYCLES'; sc.cycles.samples = 48; sc.cycles.device = 'GPU'; sc.cycles.use_denoising = True
p = bpy.context.preferences.addons["cycles"].preferences; p.compute_device_type = "METAL"; p.get_devices()
for d in p.devices: d.use = True
sc.render.film_transparent = True
sc.render.resolution_x = sc.render.resolution_y = 256
sc.view_settings.view_transform = 'AgX'
sc.render.image_settings.file_format = 'WEBP'; sc.render.image_settings.color_mode = 'RGBA'; sc.render.image_settings.quality = 88

for o in items:
    clip = o.name.startswith("Wish_bird")
    o.hide_render = False
    cap.hide_render = clip
    pts = [o.matrix_world @ Vector(c) for c in o.bound_box] + ([] if clip else [Vector((0, 0, 0))])
    lo = Vector([min(p_[i] for p_ in pts) for i in range(3)]); hi = Vector([max(p_[i] for p_ in pts) for i in range(3)])
    mid = (lo + hi) / 2
    cam.ortho_scale = max(hi.x - lo.x, hi.z - lo.z) * 1.12
    co.location = mid + Vector((0, -1.0, 0.12))
    sc.render.filepath = os.path.join(OUT, o.name[5:] + ".webp")
    bpy.ops.render.render(write_still=True)
    o.hide_render = True
print("THUMBS DONE", len(items), flush=True)
