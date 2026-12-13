"""Minimal glTF 2.0 binary writer.

Writing the file directly keeps the exact analytic normals and lets the baked
light travel as one compact custom vertex attribute:

    _LIGHT (u8 x4)  sqrt(irradiance / 4), sqrt(ambient occlusion),
                    octahedral bent normal (two channels)
"""
import json
import struct

import numpy as np

from .mesh import merge
from .scene import MATERIALS

UV_SPAN, UV_LOW = 8.0, -3.0  # surface metres [-3, 5] are stored as UV 0..1


def _triangulate(m):
    f, v = m.f, m.v
    q = f[:, 3] >= 0
    a = f[q]
    d0 = ((v[a[:, 0]] - v[a[:, 2]]) ** 2).sum(1)
    d1 = ((v[a[:, 1]] - v[a[:, 3]]) ** 2).sum(1)
    s = d0 <= d1
    A, B = a[s], a[~s]
    return np.vstack([f[~q][:, :3], A[:, [0, 1, 2]], A[:, [0, 2, 3]], B[:, [0, 1, 3]], B[:, [1, 2, 3]]])


def octahedral(n):
    """Unit vectors to the octahedral square, Y being the pole axis."""
    n = n / np.maximum(np.abs(n).sum(1, keepdims=True), 1e-9)
    p = n[:, [0, 2]]
    s = np.where(p >= 0, 1.0, -1.0)
    return np.where(n[:, 1:2] < 0, (1 - np.abs(p[:, ::-1])) * s, p)


def axes(a):
    """Blender (X, Y rear, Z up) to glTF (X, Y up, Z front)."""
    return np.stack([a[:, 0], a[:, 2], -a[:, 1]], 1)


def write(path, registry, baked, extras=None):
    groups = {}
    for name, parts in registry.items():
        for mat, m, (lo, hi) in parts:
            groups.setdefault(mat, []).append((m, {k: v[lo:hi] for k, v in baked[name].items()} if baked else None))
    blob = bytearray()
    views, acc, meshes, nodes, mats = [], [], [], [], []

    def push(arr, target, ctype, kind, normalized=False, bounds=False):
        while len(blob) % 4:
            blob.append(0)
        raw = arr.tobytes()
        stride = arr.strides[0] if arr.ndim == 2 and target == 34962 else None
        view = dict(buffer=0, byteOffset=len(blob), byteLength=len(raw), target=target)
        if stride:
            view["byteStride"] = stride
        views.append(view)
        blob.extend(raw)
        a = dict(bufferView=len(views) - 1, componentType=ctype, count=len(arr), type=kind)
        if normalized:
            a["normalized"] = True
        if bounds:
            a["min"], a["max"] = [float(x) for x in arr.min(0)], [float(x) for x in arr.max(0)]
        acc.append(a)
        return len(acc) - 1

    tri = 0
    for mat, items in sorted(groups.items()):
        m = merge([i[0] for i in items])
        col, metal, rough, coat, coat_r, emit = MATERIALS[mat]
        entry = dict(name=mat, pbrMetallicRoughness=dict(baseColorFactor=[*map(float, col), 1.0],
                                                         metallicFactor=metal, roughnessFactor=rough))
        if coat:
            entry["extensions"] = dict(KHR_materials_clearcoat=dict(clearcoatFactor=coat,
                                                                    clearcoatRoughnessFactor=coat_r))
        if emit:
            entry["emissiveFactor"] = [float(min(1, c)) for c in emit[0]]
        mats.append(entry)
        t = _triangulate(m).astype(np.uint32).reshape(-1)
        tri += len(t) // 3
        attr = dict(POSITION=push(axes(m.v).astype(np.float32), 34962, 5126, "VEC3", bounds=True),
                    NORMAL=push(axes(m.n).astype(np.float32), 34962, 5126, "VEC3"),
                    TEXCOORD_0=push(((m.uv[:, :2] - UV_LOW) / UV_SPAN).astype(np.float32), 34962, 5126, "VEC2"))
        if items[0][1] is not None:
            b = {k: np.concatenate([i[1][k] for i in items]) for k in items[0][1]}
            e = np.sqrt(np.clip(np.stack([b["irr"] / 4, b["ao"]], 1), 0, 1))
            q = np.column_stack([e, octahedral(axes(b["bent"])) * .5 + .5])
            attr["_LIGHT"] = push(np.round(np.clip(q, 0, 1) * 255).astype(np.uint8), 34962, 5121, "VEC4", True)
        meshes.append(dict(name=mat, primitives=[dict(attributes=attr, indices=push(t, 34963, 5125, "SCALAR"),
                                                      material=len(mats) - 1)]))
        nodes.append(dict(name=mat, mesh=len(meshes) - 1))
    root = dict(asset=dict(version="2.0", generator="Halcyon build", extras=extras or {}), scene=0,
                scenes=[dict(nodes=list(range(len(nodes))))], nodes=nodes, meshes=meshes, materials=mats,
                accessors=acc, bufferViews=views, buffers=[dict(byteLength=len(blob) + (-len(blob) % 4))],
                extensionsUsed=["KHR_materials_clearcoat"])
    js = json.dumps(root, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    blob += b"\0" * (-len(blob) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(js) + 8 + len(blob)))
        f.write(struct.pack("<I4s", len(js), b"JSON") + js)
        f.write(struct.pack("<I4s", len(blob), b"BIN\0") + blob)
    return tri, len(blob)
