"""Render QC / presentation views from the master blend.

blender -b dist/ikons_christmas_tree.blend -P tree/render.py -- \
    --rig studio|cine --cams Cam_Front,Cam_Side --samples 64 --pct 50 --tag v1
"""
import bpy, sys, os, argparse

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
ap = argparse.ArgumentParser()
ap.add_argument("--rig", default="studio")
ap.add_argument("--cams", default="Cam_Front")
ap.add_argument("--samples", type=int, default=64)
ap.add_argument("--pct", type=int, default=50)
ap.add_argument("--tag", default="qc")
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "renders"))
ap.add_argument("--glare", type=float, default=-1, help="bloom mix; <0 = rig default")
a = ap.parse_args(argv)

sc = bpy.context.scene
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "METAL"
prefs.get_devices()
for d in prefs.devices:
    d.use = d.type == "METAL"
sc.cycles.device = "GPU"
sc.cycles.samples = a.samples
sc.cycles.use_denoising = True
sc.render.resolution_percentage = a.pct
sc.render.image_settings.file_format = "PNG"

cine = a.rig == "cine"
sc.view_settings.exposure = 0.35 if cine else 0.0
bpy.data.collections["Rig_Studio"].hide_render = cine
bpy.data.collections["Rig_Cinematic"].hide_render = not cine
sc.world = bpy.data.worlds["World_Cinematic" if cine else "World_Studio"]

# bloom so the fairy lights read as light, not dots
glare = a.glare if a.glare >= 0 else (0.35 if cine else 0.15)
if glare > 0:
    try:
        ng = bpy.data.node_groups.new("Comp", "CompositorNodeTree")
        sc.compositing_node_group = ng
        rl = ng.nodes.new("CompositorNodeRLayers")
        gl = ng.nodes.new("CompositorNodeGlare")
        out = ng.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        go = ng.nodes.new("NodeGroupOutput")
        for k, v in (("Type", "Bloom"), ("Quality", "High")):
            if k in gl.inputs:
                gl.inputs[k].default_value = v
        if hasattr(gl, "glare_type"):
            gl.glare_type = "BLOOM"
        for k, v in (("Threshold", 1.0), ("Strength", glare), ("Size", 0.6)):
            if k in gl.inputs:
                gl.inputs[k].default_value = v
        ng.links.new(rl.outputs["Image"], gl.inputs["Image"])
        ng.links.new(gl.outputs["Image"], go.inputs[0])
    except Exception as e:
        print("GLARE SETUP FAILED:", e)

os.makedirs(a.out, exist_ok=True)
for cam in a.cams.split(","):
    sc.camera = bpy.data.objects[cam]
    sc.render.filepath = os.path.join(a.out, f"{a.tag}_{a.rig}_{cam.replace('Cam_', '').lower()}.png")
    bpy.ops.render.render(write_still=True)
    print("WROTE", sc.render.filepath, flush=True)
