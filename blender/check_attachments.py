"""Looks for floating parts: every piece of the car must be joined to the rest.

    Blender -b --python-exit-code 1 --python blender/check_attachments.py -- [report.txt]

The finished meshes are split into connected pieces. Two pieces are joined when
they intersect or come within half a millimetre. Lettering is film laid half a
millimetre proud, so it gets twice that, and the floors of shut lines sit up to
four millimetres below the panels they separate. Starting from the survival
cell, every piece has to be reachable.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
from mathutils import Vector  # noqa: E402
from mathutils.bvhtree import BVHTree  # noqa: E402

from kit import scene  # noqa: E402
from kit.mesh import merge, pieces  # noqa: E402
from parts import assemble  # noqa: E402


def reach(name, mat):
    return .0010 if name.startswith("lettering") else .0040 if mat == "gap" else .0005


def run():
    scene.reset()
    assemble.run([])
    names, meshes = [], []
    for name, parts in scene.REGISTRY.items():
        for mat, m, _ in parts:
            names += [(name, mat)] * len(m.f)
            meshes.append(m)
    car = merge(meshes)
    part = pieces(car)
    n = part.max() + 1
    faces = [tuple(int(i) for i in r if i >= 0) for r in car.f]
    world = BVHTree.FromPolygons(car.v.tolist(), faces)
    order = np.argsort(part, kind="stable")
    cut = np.searchsorted(part[order], np.arange(n + 1))
    root = list(range(n))

    def find(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    big = max(range(n), key=lambda i: cut[i + 1] - cut[i])
    for i in sorted(range(n), key=lambda i: cut[i + 1] - cut[i]):
        own = order[cut[i]:cut[i + 1]]
        if len(own) > 90000:
            continue
        m = car.select(np.isin(np.arange(len(car.f)), own)) if len(own) > 5000 else None
        v = m.v if m else car.v[np.unique(car.f[own][car.f[own] >= 0])]
        if m:
            tree = BVHTree.FromPolygons(m.v.tolist(), [tuple(int(k) for k in r if k >= 0) for r in m.f])
        else:
            tree = BVHTree.FromPolygons(car.v.tolist(), [faces[k] for k in own])
        hits = {int(part[b]) for _, b in tree.overlap(world)}
        for p in v[:: max(1, len(v) // 300)]:
            hits.update(int(part[k]) for _, _, k, _ in world.find_nearest_range(Vector(p), reach(*names[own[0]])))
        for j in hits:
            a, b = find(i), find(j)
            if a != b:
                root[a] = b
    home = find(int(part[next(k for k, (o, _) in enumerate(names) if o == "monocoque")]))
    loose = [i for i in range(n) if find(i) != home]
    lines = [f"{n} connected pieces, {len(car.f)} faces"]
    for i in loose:
        own = order[cut[i]:cut[i + 1]]
        c = car.centroids()[own].mean(0)
        lines.append(f"LOOSE {names[own[0]][0]} / {names[own[0]][1]}: {len(own)} faces at {np.round(c, 3)}")
    lines.append("every piece is joined to the car" if not loose else f"{len(loose)} loose pieces")
    print("\n".join(lines))
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if argv:
        with open(argv[0], "w") as f:
            f.write("\n".join(lines) + "\n")
    if loose:
        raise SystemExit(1)


run()
