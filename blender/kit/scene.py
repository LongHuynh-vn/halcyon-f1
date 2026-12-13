"""Blender bridge: objects, preview materials, studio and cameras."""
import os
import shutil

import bpy
import numpy as np
from mathutils import Vector

from .mesh import merge

# Preview/export materials. The web viewer re-creates these by name with its own
# textures, so the values here only need to be faithful, not final.
#            base colour (linear)     metal rough coat coat_rough  emission
MATERIALS = {
    "paint_primary":   ((0.006, 0.060, 0.082), 0.55, 0.34, 1.0, 0.03, None),
    "paint_secondary": ((0.74, 0.70, 0.62), 0.0, 0.38, 1.0, 0.03, None),
    "paint_accent":    ((0.80, 0.16, 0.035), 0.15, 0.36, 1.0, 0.03, None),
    "carbon_gloss":    ((0.012, 0.012, 0.013), 0.0, 0.42, 1.0, 0.06, None),
    "carbon_satin":    ((0.016, 0.016, 0.017), 0.0, 0.46, 0.35, 0.32, None),
    "carbon_floor":    ((0.016, 0.016, 0.017), 0.0, 0.46, 0.35, 0.32, None),
    "carbon_arm":      ((0.013, 0.013, 0.014), 0.0, 0.36, 1.0, 0.06, None),
    "halo_satin":      ((0.012, 0.012, 0.013), 0.0, 0.42, 0.75, 0.14, None),
    "gap":             ((0.002, 0.002, 0.002), 0.0, 0.9, 0.0, 0.0, None),
    "rubber_tread":    ((0.018, 0.018, 0.019), 0.0, 0.78, 0.0, 0.0, None),
    "rubber_wall":     ((0.013, 0.013, 0.014), 0.0, 0.55, 0.0, 0.0, None),
    "tyre_mark":       ((0.74, 0.72, 0.66), 0.0, 0.6, 0.0, 0.0, None),
    "tyre_accent":     ((0.80, 0.16, 0.035), 0.0, 0.6, 0.0, 0.0, None),
    "metal_machined":  ((0.62, 0.63, 0.65), 1.0, 0.28, 0.0, 0.0, None),
    "metal_titanium":  ((0.36, 0.33, 0.30), 1.0, 0.34, 0.0, 0.0, None),
    "metal_dark":      ((0.05, 0.05, 0.055), 1.0, 0.36, 0.0, 0.0, None),
    "metal_anodised":  ((0.80, 0.27, 0.075), 1.0, 0.30, 0.0, 0.0, None),
    "metal_exhaust":   ((0.30, 0.24, 0.19), 1.0, 0.42, 0.0, 0.0, None),
    "disc_carbon":     ((0.035, 0.034, 0.034), 0.0, 0.5, 0.0, 0.0, None),
    "plastic_black":   ((0.012, 0.012, 0.013), 0.0, 0.5, 0.0, 0.0, None),
    "plastic_gloss":   ((0.008, 0.008, 0.009), 0.0, 0.25, 0.6, 0.05, None),
    "foam":            ((0.020, 0.021, 0.023), 0.0, 0.95, 0.0, 0.0, None),
    "fabric":          ((0.030, 0.032, 0.036), 0.0, 0.9, 0.0, 0.0, None),
    "strap":           ((0.70, 0.14, 0.035), 0.0, 0.8, 0.0, 0.0, None),
    "mirror_glass":    ((0.80, 0.82, 0.84), 1.0, 0.03, 0.0, 0.0, None),
    "glass_dark":      ((0.004, 0.004, 0.005), 0.0, 0.08, 1.0, 0.02, None),
    "polycarbonate":   ((0.80, 0.84, 0.86), 0.0, 0.04, 0.0, 0.0, None),
    "light_red":       ((0.45, 0.006, 0.004), 0.0, 0.25, 1.0, 0.03, ((1.0, 0.02, 0.01), 2.2)),
    "screen":          ((0.004, 0.006, 0.008), 0.0, 0.2, 1.0, 0.03, None),
    "screen_glow":     ((0.1, 0.8, 0.7), 0.0, 0.4, 0.0, 0.0, ((0.15, 0.85, 0.75), 1.6)),
    "button_green":    ((0.03, 0.35, 0.12), 0.0, 0.45, 0.0, 0.0, None),
    "button_red":      ((0.55, 0.02, 0.015), 0.0, 0.45, 0.0, 0.0, None),
    "button_blue":     ((0.02, 0.13, 0.55), 0.0, 0.45, 0.0, 0.0, None),
    "button_yellow":   ((0.75, 0.45, 0.03), 0.0, 0.45, 0.0, 0.0, None),
    "decal_light":     ((0.74, 0.70, 0.62), 0.0, 0.38, 1.0, 0.03, None),
    "decal_dark":      ((0.010, 0.013, 0.015), 0.0, 0.42, 1.0, 0.03, None),
    "decal_accent":    ((0.80, 0.16, 0.035), 0.0, 0.36, 1.0, 0.03, None),
    "plank":           ((0.10, 0.066, 0.040), 0.0, 0.8, 0.0, 0.0, None),
    "clay":            ((0.42, 0.42, 0.43), 0.0, 0.45, 0.6, 0.08, None),
}


def material(name):
    m = bpy.data.materials.get(name)
    if m:
        return m
    col, metal, rough, coat, coat_r, emit = MATERIALS[name]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes.get("Principled BSDF")
    b.inputs["Base Color"].default_value = (*col, 1)
    b.inputs["Metallic"].default_value = metal
    b.inputs["Roughness"].default_value = rough
    b.inputs["Coat Weight"].default_value = coat
    b.inputs["Coat Roughness"].default_value = coat_r
    if name == "polycarbonate":
        b.inputs["Transmission Weight"].default_value = 1.0
        b.inputs["IOR"].default_value = 1.02
    if emit:
        b.inputs["Emission Color"].default_value = (*emit[0], 1)
        b.inputs["Emission Strength"].default_value = emit[1]
    m.diffuse_color = (*col, 1)
    return m


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def collection(name, parent=None):
    c = bpy.data.collections.get(name)
    if not c:
        c = bpy.data.collections.new(name)
        (parent or bpy.context.scene.collection).children.link(c)
    return c


def drop_slivers(m, height=2e-6):
    """Remove faces thinner than two microns: they carry no usable normal."""
    f, v = m.f, m.v
    area = np.linalg.norm(m._fn_mixed(), axis=1)
    d = np.where(f[:, 3:] >= 0, f[:, 3:], f[:, 2:3])[:, 0]
    L = np.max([np.linalg.norm(v[f[:, a]] - v[b], axis=1) for a, b in
                ((0, f[:, 1]), (1, f[:, 2]), (2, d), (0, d), (0, f[:, 2]))], axis=0)
    return m.select(2 * area > height * np.maximum(L, 1e-9))


def weld_exact(m):
    """Share vertices that agree in position, normal and UV."""
    key = np.column_stack([np.round(m.v * 2e5), np.round(m.n * 512), np.round(m.uv[:, :2] * 2e4)]).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    f = np.where(m.f >= 0, inv[m.f], -1)
    # welding can fold a quad into a triangle, or a sliver shut; clean() sorts out both
    return type(m)(m.v[first], f, m.n[first], m.uv[first, :2]).clean(1e-13)


REGISTRY = {}               # object name -> [(material, Mesh, (first vertex, last vertex))]


def add(name, pieces, coll=None):
    """Create one object from [(Mesh, material_name), ...]."""
    by_mat = {}
    for m, mat in pieces:
        if m is not None and len(m.f):
            by_mat.setdefault(mat, []).append(m)
    if not by_mat:
        return None
    mats = list(by_mat)
    merged = [weld_exact(drop_slivers(merge(by_mat[k]))) for k in mats]
    whole = merge(merged)
    off = np.cumsum([0] + [len(m.v) for m in merged])
    REGISTRY[name] = [(k, m, (off[i], off[i + 1])) for i, (k, m) in enumerate(zip(mats, merged))]
    midx = np.concatenate([np.full(len(m.f), i) for i, m in enumerate(merged)])
    me = bpy.data.meshes.new(name)
    f = whole.f
    q = f[:, 3] >= 0
    total = np.where(q, 4, 3)
    start = np.concatenate([[0], np.cumsum(total)[:-1]])
    loops = f[f >= 0]
    me.vertices.add(len(whole.v))
    me.vertices.foreach_set("co", whole.v.astype(np.float32).ravel())
    me.loops.add(len(loops))
    me.loops.foreach_set("vertex_index", loops.astype(np.int32))
    me.polygons.add(len(f))
    me.polygons.foreach_set("loop_start", start.astype(np.int32))
    me.polygons.foreach_set("loop_total", total.astype(np.int32))
    for k in mats:
        me.materials.append(material(k))
    me.polygons.foreach_set("material_index", midx.astype(np.int32))
    me.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
    uv = me.uv_layers.new(name="UVMap")
    uv.data.foreach_set("uv", whole.uv[loops].astype(np.float32).ravel())
    me.update(calc_edges=True)
    me.validate(clean_customdata=False)
    if len(me.loops) == len(loops):
        me.normals_split_custom_set_from_vertices(whole.n.astype(np.float32))
    ob = bpy.data.objects.new(name, me)
    (coll or bpy.context.scene.collection).objects.link(ob)
    return ob


# --------------------------------------------------------------------------- #
#  Preview studio
# --------------------------------------------------------------------------- #
def use_gpu(samples=64):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    p = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("METAL", "OPTIX", "CUDA", "HIP", "ONEAPI"):
        try:
            p.compute_device_type = kind
            p.get_devices()
            if any(d.type == kind for d in p.devices):
                for d in p.devices:
                    d.use = d.type == kind
                sc.cycles.device = "GPU"
                break
        except TypeError:
            continue
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 8


def area(name, loc, target, size, power, color=(1, 1, 1)):
    l = bpy.data.lights.new(name, "AREA")
    l.shape = "RECTANGLE"
    l.size, l.size_y = size
    l.energy = power
    l.color = color
    o = bpy.data.objects.new(name, l)
    o.location = loc
    o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.collection.objects.link(o)
    return o


def studio(floor_col=0.05, world=0.05, hdr=None):
    sc = bpy.context.scene
    w = bpy.data.worlds.new("studio")
    sc.world = w
    w.use_nodes = True
    nt = w.node_tree
    bg = nt.nodes.get("Background")
    if hdr and os.path.exists(hdr):
        t = nt.nodes.new("ShaderNodeTexEnvironment")
        t.image = bpy.data.images.load(hdr)
        nt.links.new(t.outputs[0], bg.inputs[0])
        bg.inputs[1].default_value = 1.0
    else:
        bg.inputs[0].default_value = (world, world, world * 1.03, 1)
        area("top", (0, 1.2, 4.2), (0, 1.4, 0), (3.2, 6.5), 420)
        area("left", (5.0, 0.4, 1.7), (0, 1.2, 0.4), (6.0, 1.0), 230)
        area("right", (-5.0, 0.9, 1.7), (0, 1.2, 0.4), (6.0, 1.0), 230)
        area("front", (0.8, -6.0, 2.2), (0, 0, 0.3), (3.5, 1.2), 150)
        area("back", (0, 8.5, 2.4), (0, 3, 0.5), (4.5, 1.2), 240)
    me = bpy.data.meshes.new("floor")
    s = 40
    me.from_pydata([(-s, -s, 0), (s, -s, 0), (s, s, 0), (-s, s, 0)], [], [(0, 1, 2, 3)])
    fl = bpy.data.objects.new("studio_floor", me)
    m = bpy.data.materials.new("studio_floor")
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (floor_col,) * 3 + (1,)
    b.inputs["Roughness"].default_value = 0.42
    me.materials.append(m)
    sc.collection.objects.link(fl)
    sc.view_settings.view_transform = "AgX"
    return fl


def save_portable(path):
    """Save with images packed and no trace of this machine's folders.

    Blender keeps the absolute path of a packed image, even after the visible path
    is shortened, so each one is loaded again from a neutral folder first."""
    neutral = "/tmp/halcyon-pack"
    os.makedirs(neutral, exist_ok=True)
    for old in list(bpy.data.images):
        src = bpy.path.abspath(old.filepath)
        if old.users and old.source == "FILE" and os.path.exists(src):
            base = os.path.basename(src)
            shutil.copyfile(src, os.path.join(neutral, base))
            new = bpy.data.images.load(os.path.join(neutral, base))
            new.colorspace_settings.name = old.colorspace_settings.name
            new.pack()
            new.filepath = "//../public/assets/" + base
            old.user_remap(new)
        if old.users == 0:
            bpy.data.images.remove(old)
    for screen in bpy.data.screens:
        for a in screen.areas:
            for sp in a.spaces:
                if sp.type == "FILE_BROWSER" and sp.params:
                    # a shorter path leaves the end of the old one in the buffer
                    sp.params.directory = b"/" + b"-" * 500
                    sp.params.directory = b"//"
    bpy.ops.wm.save_as_mainfile(filepath=path, compress=True, relative_remap=False)
    shutil.rmtree(neutral)


#          location                target              lens
VIEWS = {
    "hero":    ((2.95, -3.95, 1.32), (-0.10, 1.12, 0.40), 50),
    "hero2":   ((-3.35, -3.6, 1.05), (0.05, 1.2, 0.42), 50),
    "front":   ((0, -9.0, 0.62), (0, 0, 0.46), 110),
    "rear":    ((0, 12.6, 0.80), (0, 3.6, 0.48), 110),
    "side":    ((12.0, 1.48, 0.75), (0, 1.48, 0.50), 72),
    "top":     ((0.001, 1.48, 11.5), (0, 1.48, 0), 66),
    "q_rear":  ((3.5, 7.0, 1.55), (0.0, 1.95, 0.42), 50),
    "q_rear2": ((-3.4, 7.1, 1.1), (0.0, 1.95, 0.42), 50),
    "low":     ((1.9, -4.2, 0.35), (0.1, 0.3, 0.40), 45),
    "nose":    ((1.35, -2.35, 0.95), (0.05, -0.45, 0.33), 45),
    "fsusp":   ((1.15, -1.45, 0.98), (0.40, 0.02, 0.42), 45),
    "fsusp2":  ((0.10, -1.65, 0.80), (0.48, 0.05, 0.42), 45),
    "rsusp":   ((1.35, 2.35, 1.35), (0.33, 3.55, 0.38), 45),
    "rsusp2":  ((0.25, 5.6, 0.85), (0.35, 3.6, 0.40), 55),
    "cockpit": ((0.95, 0.35, 1.45), (0.0, 1.45, 0.66), 45),
    "pod":     ((2.3, -0.1, 0.95), (0.40, 1.7, 0.42), 45),
    "coke":    ((2.5, 4.2, 1.25), (0.25, 2.75, 0.40), 45),
    "wheel":   ((2.35, -0.55, 0.62), (0.9, 0.0, 0.36), 70),
    "wing":    ((1.9, -2.7, 0.75), (0.50, -0.85, 0.22), 50),
    "rwing":   ((1.9, 5.9, 1.5), (0.1, 3.95, 0.68), 50),
    "rwing2":  ((0.55, 5.5, 0.95), (-0.35, 3.95, 0.72), 50),
    "rwing3":  ((0.15, 3.05, 1.02), (0.46, 3.95, 0.86), 70),
    "rwing4":  ((1.45, 3.10, 1.25), (0.48, 3.98, 0.78), 70),
    "tail":    ((0.95, 5.15, 0.95), (0.08, 3.75, 0.42), 50),
    "hubf":    ((0.36, 0.86, 0.60), (0.62, 0.0, 0.39), 45),
    "hubf2":   ((0.30, -0.62, 0.62), (0.60, 0.02, 0.40), 50),
    "side_lo": ((5.6, 0.7, 0.42), (0.4, 1.9, 0.36), 70),
    "hubr":    ((0.02, 4.75, 0.80), (0.52, 3.62, 0.38), 50),
    "wheelc":  ((1.75, -0.35, 0.45), (0.95, 0.0, 0.355), 50),
    "inlet":   ((1.15, 0.35, 0.72), (0.45, 1.5, 0.48), 50),
    "driver":  ((0.18, 2.05, 1.35), (0.0, 1.30, 0.62), 35),
    "fin":     ((1.35, 3.35, 1.10), (0.02, 3.20, 0.86), 60),
    "fin_x":   ((0.40, 3.20, 0.885), (0.0, 3.20, 0.885), 60),
    "tip":     ((0.35, -2.05, 0.55), (0.0, -1.12, 0.25), 60),
    "hoop":    ((1.10, 1.45, 1.35), (0.10, 2.10, 0.86), 50),
}


def aim(view, res):
    """Point the scene camera at a named view."""
    sc = bpy.context.scene
    loc, tgt, lens = VIEWS[view] if isinstance(view, str) else view
    cam = bpy.data.objects.get("cam")
    if not cam:
        cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
        sc.collection.objects.link(cam)
    cam.data.lens = lens
    cam.data.clip_start = 0.02
    cam.location = loc
    cam.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    sc.camera = cam
    sc.render.resolution_x, sc.render.resolution_y = res


def shoot(view, path, res=(1600, 900), samples=64):
    sc = bpy.context.scene
    aim(view, res)
    sc.cycles.samples = samples
    sc.render.filepath = path
    sc.render.image_settings.file_format = "PNG" if path.endswith("png") else "JPEG"
    bpy.ops.render.render(write_still=True)
