"""Checks every suspension joint on the finished geometry.

    Blender -b --python-exit-code 1 --python blender/check_suspension.py -- [report.txt]

Nothing here trusts the hard-point table on its own. Link axes are fitted to the
link meshes, joints are tested as touching surfaces, and inboard pivots are
tested against the body panel each link has to pass through.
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
from kit.mesh import merge  # noqa: E402
from parts import assemble, suspension  # noqa: E402
from parts.spec import AXLE_Z, FRONT, REAR  # noqa: E402

TOUCH = .0004            # two parts closer than this are joined
lines, failed = [], []


def say(text=""):
    lines.append(text)
    print(text)


def check(ok, text):
    say(f"  {'ok  ' if ok else 'FAIL'} {text}")
    if not ok:
        failed.append(text)


def tree(m):
    f = m.f
    return BVHTree.FromPolygons(m.v.tolist(), [tuple(int(i) for i in r if i >= 0) for r in f])


def gap(a, b):
    """Smallest distance between two meshes, zero when they intersect."""
    ta, tb = tree(a), tree(b)
    if ta.overlap(tb):
        return 0.0
    near = lambda m, t: min((t.find_nearest(Vector(p))[3] for p in m.v[:: max(1, len(m.v) // 6000)]), default=9)
    return min(near(a, tb), near(b, ta))


def section_centre(m, o, t):
    """Area centroid of the mesh where the plane through o with normal t cuts it."""
    tri = m.v[m.tris()]
    d = (tri - o) @ t
    cut = (d.min(1) < 0) & (d.max(1) >= 0)
    tri, d = tri[cut], d[cut]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    u = np.cross(t, [0, 0, 1.0])
    u /= np.linalg.norm(u)
    v = np.cross(t, u)
    area, moment = 0.0, np.zeros(2)
    for p, s, k in zip(tri, d, n):
        ends = []
        for i in range(3):
            j = (i + 1) % 3
            if (s[i] < 0) != (s[j] < 0):
                ends.append(p[i] + (p[j] - p[i]) * s[i] / (s[i] - s[j]))
        a, b = ends[0], ends[1]
        if np.cross(t, b - a) @ k > 0:
            a, b = b, a
        a, b = np.array([(a - o) @ u, (a - o) @ v]), np.array([(b - o) @ u, (b - o) @ v])
        w = a[0] * b[1] - a[1] * b[0]
        area += w / 2
        moment += (a + b) * w / 6
    c = moment / area
    return o + u * c[0] + v * c[1]


def axis_of(m, a, b):
    """Centre line of a link, from the cross-sections of its mesh at 35% and 65% of its length."""
    t = (b - a) / np.linalg.norm(b - a)
    p, q = (section_centre(m, a + (b - a) * k, t) for k in (.35, .65))
    return p, (q - p) / np.linalg.norm(q - p)


def meet(o1, d1, o2, d2):
    """Point halfway between two lines where they pass closest, and that distance."""
    s, t = np.linalg.lstsq(np.column_stack([d1, -d2]), o2 - o1, rcond=None)[0]
    p, q = o1 + d1 * s, o2 + d2 * t
    return .5 * (p + q), np.linalg.norm(p - q)


def burial(pivot, ball, body):
    """How far the pivot lies behind the panel that the link passes through, negative when in front."""
    L = np.linalg.norm(ball - pivot)
    d = (pivot - ball) / L
    hit, _, _, dist = body.ray_cast(Vector(ball + d * .10), Vector(d), float(L + .15))
    return -.15 if hit is None else L - dist - .10


def whole(name):
    return merge([m for _, m, _ in scene.REGISTRY[name]])


def run():
    scene.reset()
    assemble.run([])
    for axle, tag, spec in (("front", "F", FRONT), ("rear", "R", REAR)):
        h = suspension.HARD[axle]
        raw = {label: m for label, m, _ in suspension.pieces(axle)}
        panels = merge([whole(n) for n in (["monocoque"] if axle == "front" else ["bodywork", "rear_wing"])])
        skin = tree(panels)
        for side, word in ((1, "left"), (-1, "right")):
            flip = np.array([side, 1, 1])
            P = {k: v * flip for k, v in h.items()}
            part = {k: (m if side > 0 else m.mirror()) for k, m in raw.items()}
            say(f"\n{axle} {word}")
            for arm in ("upper", "lower"):
                ball = P[arm + "_ball"]
                fits = [axis_of(part[f"{arm}_{leg}"], ball, P[f"{arm}_{leg}"]) for leg in ("fore", "aft")]
                where, miss = meet(*fits[0], *fits[1])
                off = np.linalg.norm(where - ball)
                spread = np.linalg.norm(P[arm + "_fore"] - P[arm + "_aft"])
                ok = miss < .003 and off < .005 and spread > .25
                check(ok, f"{arm} A-arm: leg axes cross {off * 1e3:.1f} mm from the ball joint, "
                          f"inboard pivots {spread * 1e3:.0f} mm apart")
                for leg in ("fore", "aft"):
                    deep = burial(P[f"{arm}_{leg}"], ball, skin)
                    check(.008 < deep < .20, f"{arm} {leg} leg enters the body, pivot {1e3 * deep:.0f} mm behind the panel")
                    check(gap(part[f"{arm}_{leg}"], part[arm + "_knuckle"]) < TOUCH, f"{arm} {leg} leg joins the knuckle")
                check(gap(part[arm + "_knuckle"], part[arm + "_pin"]) < .0012, f"{arm} ball pin seated in the knuckle")
                check(gap(part[arm + "_pin"], part[arm + "_clevis"]) < TOUCH, f"{arm} ball pin carried by the clevis")
                check(gap(part[arm + "_clevis"], part["upright"]) < TOUCH, f"{arm} clevis joins the upright")
            for rod, into, text in (("push", "lower_knuckle", "push rod bracket joins the lower arm"),
                                    ("link", "upright", ("track rod" if axle == "front" else "toe link")
                                     + " bracket joins the upright")):
                deep = burial(P[rod + "_in"], P[rod + "_out"], skin)
                check(.008 < deep < .20, f"{rod} rod enters the body, inner joint {1e3 * deep:.0f} mm behind the panel")
                check(gap(part[rod + "_rod"], part[rod + "_end"]) < TOUCH, f"{rod} rod joins its rod end")
                check(gap(part[rod + "_end"], part[rod + "_bracket"]) < .0012, f"{rod} rod end held by its bracket")
                check(gap(part[rod + "_bracket"], part[into]) < TOUCH, text)
            wheel = whole(f"wheel_{tag}{'L' if side > 0 else 'R'}")
            brake = whole(f"brake_{tag}{'L' if side > 0 else 'R'}")
            check(gap(part["upright"], merge([wheel, brake])) < TOUCH, "upright carries the hub and brake")
            axis = np.array([P["hub"][0], spec["y"], AXLE_Z])
            check(np.linalg.norm(P["hub"] - axis) < 1e-6, "hub centre lies on the wheel axis")
            links = ["upper_fore", "upper_aft", "lower_fore", "lower_aft", "push_rod", "link_rod"]
            if axle == "rear":
                links.append("drive_shaft")
            near = [(gap(part[a], part[b]), a, b) for i, a in enumerate(links) for b in links[i + 1:]
                    if a.split("_")[0] != b.split("_")[0]]
            g, a, b = min(near)
            check(g > .002, f"links clear each other, closest {g * 1e3:.0f} mm ({a}, {b})")
            g = min(gap(part[k], wheel) for k in links)
            check(g > .004, f"links clear the wheel, closest {g * 1e3:.0f} mm")
    say(f"\n{'all joints connect' if not failed else str(len(failed)) + ' problems'}")
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if argv:
        with open(argv[0], "w") as f:
            f.write("\n".join(lines).strip() + "\n")
    if failed:
        raise SystemExit(1)


run()
