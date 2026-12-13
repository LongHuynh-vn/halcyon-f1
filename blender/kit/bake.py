"""Cycles bakes that give the real-time view path-traced light transport.

Per vertex:
    irr    diffuse irradiance from the studio HDR, with shadows and bounces
    ao     fraction of the sphere the rest of the car leaves open (no floor)
    bent   average unoccluded direction
On the floor:
    a map of the light that still reaches the ground under and around the car
"""
import os

import bpy
import numpy as np

from . import scene


def _world(kind, hdr=None):
    w = bpy.data.worlds.new("bake_" + str(kind))
    bpy.context.scene.world = w
    w.use_nodes = True
    nt = w.node_tree
    bg = nt.nodes.get("Background")
    if kind == "hdr":
        t = nt.nodes.new("ShaderNodeTexEnvironment")
        t.image = bpy.data.images.load(os.path.abspath(hdr), check_existing=True)
        nt.links.new(t.outputs[0], bg.inputs[0])
    elif kind == "white":
        bg.inputs[0].default_value = (1, 1, 1, 1)
    else:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        ma = nt.nodes.new("ShaderNodeMath")
        ma.operation = "MULTIPLY_ADD"
        ma.inputs[1].default_value = .5
        ma.inputs[2].default_value = .5
        nt.links.new(tc.outputs["Generated"], sep.inputs[0])
        nt.links.new(sep.outputs["XYZ".index(kind)], ma.inputs[0])
        nt.links.new(ma.outputs[0], bg.inputs[0])


def _diffuse(name, albedo):
    m = bpy.data.materials.get(name)
    if not m:
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        d = nt.nodes.new("ShaderNodeBsdfDiffuse")
        o = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(d.outputs[0], o.inputs[0])
    m.node_tree.nodes["Diffuse BSDF"].inputs[0].default_value = (albedo, albedo, albedo, 1)
    return m


def _bake(objs, samples, bounces, key):
    sc = bpy.context.scene
    sc.cycles.samples = samples
    sc.cycles.max_bounces = bounces
    sc.cycles.diffuse_bounces = bounces
    sc.cycles.use_denoising = False
    sc.render.bake.margin = 0
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        a = o.data.color_attributes.get(key) or o.data.color_attributes.new(key, "FLOAT_COLOR", "POINT")
        o.data.color_attributes.active_color = a
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.bake(type="DIFFUSE", pass_filter={"DIRECT", "INDIRECT"}, target="VERTEX_COLORS")
    out = {}
    for o in objs:
        a = o.data.color_attributes[key]
        c = np.empty(len(a.data) * 4, np.float32)
        a.data.foreach_get("color", c)
        out[o.name] = c.reshape(-1, 4)[:, :3].copy()
        o.data.color_attributes.remove(a)
    return out


def relax(name, data, rounds=3):
    """Edge-aware smoothing of the per-vertex bake.

    Removes sampling noise, and lets light creep one or two cells into vertices
    that sit inside another part, which would otherwise draw a dark staircase
    where surfaces intersect.
    """
    from .mesh import merge
    whole = merge([m for _, m, _ in scene.REGISTRY[name]])
    ids = whole.weld_ids(1e-5)
    f = whole.f
    q = f[:, 3] >= 0
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[q][:, [2, 3]], f[q][:, [3, 0]], f[~q][:, [2, 0]]])
    keep = (whole.n[e[:, 0]] * whole.n[e[:, 1]]).sum(1) > .80
    e = np.vstack([e[keep], e[keep][:, ::-1]])
    # vertices that share a place and a direction count as one
    key = np.column_stack([ids, np.round(whole.n * 3).astype(int)])
    _, g = np.unique(key, axis=0, return_inverse=True)
    g = g.ravel()
    n = g.max() + 1
    size = np.bincount(g, minlength=n).astype(float)
    A = np.column_stack([data["irr"], data["ao"], data["bent"] * data["ao"][:, None]])
    V = np.stack([np.bincount(g, A[:, k], n) for k in range(A.shape[1])], 1) / size[:, None]
    a, b = g[e[:, 0]], g[e[:, 1]]
    ok = a != b
    a, b = a[ok], b[ok]
    buried = V[:, 1] < .012
    for _ in range(2):
        w = (~buried[b]).astype(float)
        cnt = np.bincount(a, w, n)
        s = np.stack([np.bincount(a, w * V[b, k], n) for k in range(V.shape[1])], 1)
        fill = buried & (cnt > 0)
        V[fill] = s[fill] / cnt[fill, None]
        buried = buried & ~fill
    cnt = np.maximum(np.bincount(a, minlength=n), 1)
    for _ in range(rounds):
        s = np.stack([np.bincount(a, V[b, k], n) for k in range(V.shape[1])], 1) / cnt[:, None]
        V = .45 * V + .55 * np.where((np.bincount(a, minlength=n) > 0)[:, None], s, V)
    out = V[g]
    bent = out[:, 2:]
    bent = np.where(np.linalg.norm(bent, axis=1, keepdims=True) > 1e-4, bent, whole.n)
    return dict(irr=out[:, 0], ao=np.clip(out[:, 1], 0, 1),
                bent=bent / np.linalg.norm(bent, axis=1, keepdims=True))


FLOOR_LO, FLOOR_HI = (-3.2, -3.4), (3.2, 6.4)


def floor_grid(step=.0125):
    nx = int(round((FLOOR_HI[0] - FLOOR_LO[0]) / step)) + 1
    ny = int(round((FLOOR_HI[1] - FLOOR_LO[1]) / step)) + 1
    x, y = np.linspace(FLOOR_LO[0], FLOOR_HI[0], nx), np.linspace(FLOOR_LO[1], FLOOR_HI[1], ny)
    Y, X = np.meshgrid(y, x, indexing="ij")
    v = np.stack([X, Y, 0 * X], -1).reshape(-1, 3)
    i = np.arange(nx * ny).reshape(ny, nx)
    f = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
    me = bpy.data.meshes.new("floor_bake")
    me.vertices.add(len(v))
    me.vertices.foreach_set("co", v.astype(np.float32).ravel())
    me.loops.add(f.size)
    me.loops.foreach_set("vertex_index", f.astype(np.int32).ravel())
    me.polygons.add(len(f))
    me.polygons.foreach_set("loop_start", np.arange(0, f.size, 4, dtype=np.int32))
    me.polygons.foreach_set("loop_total", np.full(len(f), 4, np.int32))
    me.update(calc_edges=True)
    o = bpy.data.objects.new("floor_bake", me)
    bpy.context.scene.collection.objects.link(o)
    return o, (ny, nx)


def run(hdr, samples=256, log=print):
    cars = [o for o in bpy.data.objects if o.type == "MESH"]
    scene.use_gpu(samples)
    grey = _diffuse("bake_grey", .16)
    keep = {o.name: [s.material for s in o.material_slots] for o in cars}
    for o in cars:
        for s in o.material_slots:
            s.material = grey
        # film lettering floats half a millimetre up and must not shade its panel
        if o.name.startswith("lettering"):
            o.visible_diffuse = o.visible_shadow = o.visible_glossy = o.visible_transmission = False
    log("bake: self occlusion")
    _world("white")
    e0 = _bake(cars, samples, 0, "k0")
    mom = []
    for ax in "XYZ":
        _world(ax)
        mom.append(_bake(cars, samples, 0, "k" + ax))
    log("bake: irradiance")
    _world("hdr", hdr)
    fl, shape = floor_grid()
    fl.data.materials.append(_diffuse("bake_floor", .085))
    irr = _bake(cars, samples * 2, 3, "ki")
    log("bake: floor")
    ground = _bake([fl], samples * 4, 2, "kf")["floor_bake"].mean(1).reshape(shape)
    for o in cars:
        o.hide_render = True
    open_ground = _bake([fl], samples, 0, "kg")["floor_bake"].mean(1).reshape(shape)
    for o in cars:
        o.hide_render = False
        for s, m in zip(o.material_slots, keep[o.name]):
            s.material = m
    bpy.data.objects.remove(fl)
    out = {}
    for o in cars:
        a = e0[o.name].mean(1)
        b = np.stack([2 * mom[i][o.name].mean(1) - a for i in range(3)], 1)
        n = np.linalg.norm(b, axis=1, keepdims=True)
        out[o.name] = relax(o.name, dict(ao=np.clip(a, 0, 1), bent=b / np.maximum(n, 1e-5), irr=irr[o.name].mean(1)))
    # smooth reference so the floor map stores shadow only
    ref = float(np.median(open_ground[shape[0] // 3: 2 * shape[0] // 3, shape[1] // 3: 2 * shape[1] // 3]))
    return out, dict(light=ground / np.maximum(open_ground, 1e-4), open=open_ground, reference=ref)
