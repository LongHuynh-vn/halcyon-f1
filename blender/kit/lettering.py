"""Original lettering for the livery, drawn as polygons and laid on to surfaces.

Two alphabets: a heavy extended face used for the HALCYON wordmark and race
number, and a plain monoline face for small technical markings.
"""
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import tessellate_polygon

from .curves import unit
from .forms import fillet_poly
from .mesh import Mesh, grid, merge, split

S = .205                    # stem weight of the heavy face (cap height = 1)
B = .175                    # bar weight


def _r(pts, r, seg=6):
    return fillet_poly(np.array(pts, float), r, seg, closed=True)


HEAVY = {
    "H": (1.04, [[(0, 0), (S, 0), (S, .41), (1.04 - S, .41), (1.04 - S, 0), (1.04, 0), (1.04, 1), (1.04 - S, 1),
                  (1.04 - S, .41 + B), (S, .41 + B), (S, 1), (0, 1)]]),
    "A": (1.16, [[(0, 0), (.455, 1), (.705, 1), (1.16, 0), (.925, 0), (.58, .775), (.235, 0)]]),
    "L": (.88, [[(0, 0), (.88, 0), (.88, B), (S, B), (S, 1), (0, 1)]]),
    "C": (1.00, [_r([(0, 0), (1.0, 0), (1.0, B), (S, B), (S, 1 - B), (1.0, 1 - B), (1.0, 1), (0, 1)],
                    [.25, 0, 0, .075, .075, 0, 0, .25])]),
    "Y": (1.12, [[(0, 1), (.245, 1), (.56, .565), (.875, 1), (1.12, 1), (.56 + S / 2, .37), (.56 + S / 2, 0),
                  (.56 - S / 2, 0), (.56 - S / 2, .37)]]),
    "O": (1.08, [_r([(0, 0), (1.08, 0), (1.08, 1), (0, 1)], .25),
                 _r([(S, B), (S, 1 - B), (1.08 - S, 1 - B), (1.08 - S, B)], .075)]),
    "N": (1.06, [[(0, 0), (S, 0), (S, .705), (.800, 0), (1.06, 0), (1.06, 1), (1.06 - S, 1), (1.06 - S, .295),
                  (.260, 1), (0, 1)]]),
    "7": (.92, [[(0, 1), (.92, 1), (.92, .80), (.43, 0), (.185, 0), (.665, .80), (0, .80)]]),
    "1": (.50, [[(.275, 0), (.50, 0), (.50, 1), (.32, 1), (0, .80), (0, .585), (.275, .755)]]),
}

# monoline skeletons on a unit cap height: list of polylines, optional corner radius
_c = .20
MONO = {
    "A": (.80, [[(0, 0), (.40, 1), (.80, 0)], [(.14, .34), (.66, .34)]]),
    "C": (.74, [[(.74, 1), (_c, 1), (0, 1 - _c), (0, _c), (_c, 0), (.74, 0)]]),
    "D": (.76, [[(0, 0), (0, 1), (.56, 1), (.76, .80), (.76, .20), (.56, 0), (0, 0)]]),
    "E": (.66, [[(.66, 1), (0, 1), (0, 0), (.66, 0)], [(0, .5), (.58, .5)]]),
    "F": (.62, [[(.62, 1), (0, 1), (0, 0)], [(0, .5), (.54, .5)]]),
    "H": (.76, [[(0, 0), (0, 1)], [(.76, 0), (.76, 1)], [(0, .5), (.76, .5)]]),
    "I": (.0, [[(0, 0), (0, 1)]]),
    "K": (.72, [[(0, 0), (0, 1)], [(.72, 1), (.03, .42)], [(.26, .60), (.74, 0)]]),
    "L": (.60, [[(0, 1), (0, 0), (.60, 0)]]),
    "M": (.92, [[(0, 0), (0, 1), (.46, .34), (.92, 1), (.92, 0)]]),
    "N": (.78, [[(0, 0), (0, 1), (.78, 0), (.78, 1)]]),
    "O": (.80, [[(.4, 1), (_c, 1), (0, 1 - _c), (0, _c), (_c, 0), (.80 - _c, 0), (.80, _c), (.80, 1 - _c), (.80 - _c, 1), (.4, 1)]]),
    "P": (.70, [[(0, 0), (0, 1), (.54, 1), (.70, .85), (.70, .60), (.54, .45), (0, .45)]]),
    "R": (.74, [[(0, 0), (0, 1), (.54, 1), (.70, .85), (.70, .62), (.54, .47), (0, .47)], [(.40, .47), (.74, 0)]]),
    "S": (.72, [[(.70, 1), (.16, 1), (0, .86), (0, .64), (.14, .51), (.58, .49), (.72, .36), (.72, .14), (.56, 0), (.02, 0)]]),
    "T": (.76, [[(0, 1), (.76, 1)], [(.38, 1), (.38, 0)]]),
    "U": (.76, [[(0, 1), (0, _c), (_c, 0), (.76 - _c, 0), (.76, _c), (.76, 1)]]),
    "V": (.80, [[(0, 1), (.40, 0), (.80, 1)]]),
    "Y": (.78, [[(0, 1), (.39, .48), (.78, 1)], [(.39, .48), (.39, 0)]]),
    "0": (.72, [[(.36, 1), (.18, 1), (0, .82), (0, .18), (.18, 0), (.54, 0), (.72, .18), (.72, .82), (.54, 1), (.36, 1)]]),
    "1": (.30, [[(0, .76), (.28, 1), (.28, 0)]]),
    "2": (.70, [[(0, 1), (.54, 1), (.70, .85), (.70, .62), (0, 0), (.72, 0)]]),
    "3": (.68, [[(0, 1), (.52, 1), (.68, .86), (.68, .64), (.52, .52), (.14, .52)], [(.52, .52), (.68, .38), (.68, .14), (.52, 0), (0, 0)]]),
    "4": (.76, [[(.56, 0), (.56, 1), (0, .28), (.76, .28)]]),
    "5": (.68, [[(.64, 1), (.04, 1), (0, .54), (.52, .58), (.68, .44), (.68, .14), (.52, 0), (0, 0)]]),
    "7": (.68, [[(0, 1), (.68, 1), (.22, 0)]]),
    "8": (.72, [[(.36, .52), (.16, .52), (.02, .66), (.02, .86), (.16, 1), (.56, 1), (.70, .86), (.70, .66), (.56, .52),
                 (.16, .52), (0, .38), (0, .14), (.16, 0), (.56, 0), (.72, .14), (.72, .38), (.56, .52), (.36, .52)]]),
    "/": (.46, [[(0, -.08), (.46, 1.08)]]),
    "-": (.40, [[(0, .48), (.40, .48)]]),
    ".": (.0, [[(0, 0), (0, .13)]]),
    " ": (.30, []),
}


def _poly_mesh(loops):
    flat = [[Vector((p[0], p[1], 0)) for p in l] for l in loops]
    v = np.array([p[:] for l in flat for p in l])
    t = np.array([list(x) for x in tessellate_polygon(flat)], int)
    m = Mesh(v, t)
    if (m._fn_mixed()[:, 2]).sum() < 0:
        m = m.flip()
    m.n = np.tile([0, 0, 1.0], (len(v), 1))
    return m


def _stroke_mesh(line, w):
    """Ribbon of width w along a polyline with mitred joints."""
    p = np.asarray(line, float)
    closed = np.allclose(p[0], p[-1]) and len(p) > 3
    q = p[:-1] if closed else p
    n = len(q)
    L, R = [], []
    for i in range(n):
        a = q[i - 1] if (i > 0 or closed) else None
        b = q[(i + 1) % n] if (i < n - 1 or closed) else None
        d0 = unit(q[i] - a) if a is not None else None
        d1 = unit(b - q[i]) if b is not None else None
        if d0 is None:
            d0 = d1
        if d1 is None:
            d1 = d0
        n0, n1 = np.array([-d0[1], d0[0]]), np.array([-d1[1], d1[0]])
        m = unit(n0 + n1)
        k = 1 / max(m @ n0, .35)
        L.append(q[i] + m * k * w / 2)
        R.append(q[i] - m * k * w / 2)
    L, R = np.array(L), np.array(R)
    v = np.vstack([L, R])
    idx = np.arange(n if closed else n - 1)
    f = np.stack([idx + n, (idx + 1) % n + n, (idx + 1) % n, idx], 1)
    m = Mesh(np.column_stack([v, np.zeros(len(v))]), f)
    if m._fn_mixed()[:, 2].sum() < 0:
        m = m.flip()
    m.n = np.tile([0, 0, 1.0], (len(v), 1))
    return m


def heavy(text, height=1.0, track=.17, slant=.17):
    """Lay out heavy lettering; origin at the left of the baseline."""
    x, parts = 0.0, []
    for ch in text:
        if ch == " ":
            x += .5
            continue
        w, loops = HEAVY[ch]
        parts.append(_poly_mesh(loops).translate(x, 0, 0))
        x += w + track
    m = merge(parts)
    m.v[:, 0] += slant * m.v[:, 1]
    m.v *= height
    return m, (x - track) * height


def mono(text, height=1.0, weight=.15, track=.30, slant=0.0):
    x, parts = 0.0, []
    for ch in text:
        w, lines = MONO[ch]
        for l in lines:
            parts.append(_stroke_mesh(l, weight).translate(x, 0, 0))
        x += w + track
    m = merge(parts)
    m.v[:, 0] += slant * m.v[:, 1]
    m.v *= height
    return m, (x - track) * height


def pill(w, h, n=36):
    """Round-ended bar as a light regular grid, ready to bend round a tyre."""
    r = h / 2
    e = np.linspace(0, np.pi / 2, 7)
    u = np.concatenate([r * (1 - np.cos(e)), np.linspace(r, w - r, n)[1:-1], w - r * (1 - np.cos(e[::-1]))])
    d = np.minimum(u, w - u)
    hh = np.where(d < r, np.sqrt(np.clip(r * r - (r - d) ** 2, 0, None)), r)
    P = np.stack([np.stack([u, r + s * hh, 0 * u], 1) for s in (-1, 0, 1)], 1)
    m = grid(P).facing((0, 0, 1)).clean()
    m.n = np.tile([0, 0, 1.0], (len(m.v), 1))
    return m


def outline(poly, r=0.0):
    return _poly_mesh([_r(poly, r) if r else np.array(poly, float)])


def dice(m, h):
    """Cut a flat mesh along a square lattice so it can follow curvature."""
    for ax in (0, 1):
        lo, hi = m.v[:, ax].min(), m.v[:, ax].max()
        levels = np.arange(np.floor(lo / h) + 1, np.ceil(hi / h)) * h
        out, rest = [], m
        for l in levels:
            if not len(rest.f):
                break
            a, rest = split(rest, rest.v[:, ax], l)
            out.append(a)
        m = merge(out + [rest])
    return m


# --------------------------------------------------------------------------- #
class Surface:
    """Ray-castable copy of a mesh with smooth normals."""

    def __init__(self, mesh):
        self.m = mesh
        polys = [[int(i) for i in f if i >= 0] for f in mesh.f]
        self.polys = polys
        self.tree = BVHTree.FromPolygons([Vector(p) for p in mesh.v], polys)

    def cast(self, o, d, dist=10.0):
        """First front-facing hit. Rays that slip through a shared edge and
        strike the far side are nudged and tried again."""
        o, d = np.asarray(o, float), np.asarray(d, float)
        for k in range(6):
            jitter = np.array([.83, .57, .71]) * 1.3e-5 * k * (-1) ** k
            hit, _, i, _ = self.tree.ray_cast(Vector(o + jitter), Vector(d), dist)
            if hit is None:
                continue
            h, n = self._smooth(np.array(hit), i)
            if n @ d < 0.02:
                return h, n
        return (None, None) if hit is None else (h, n)

    def nearest(self, p):
        hit, n, i, _ = self.tree.find_nearest(Vector(p))
        return self._smooth(np.array(hit), i)

    def _smooth(self, h, i):
        idx = self.polys[i]
        d = np.linalg.norm(self.m.v[idx] - h, axis=1) + 1e-6
        w = (1 / d ** 2)[:, None]
        return h, unit((self.m.n[idx] * w).sum(0) / w.sum())


def lay(m, surface, origin, direction, offset=.0005):
    """Project a flat decal on to a surface.

    origin(v)    3-D start points for the decal's flat coordinates (N, 2)
    direction    ray direction
    """
    P = origin(m.v[:, :2])
    d = np.asarray(direction, float)
    V, N = np.empty_like(P), np.empty_like(P)
    miss = np.zeros(len(P), bool)
    for i, p in enumerate(P):
        h, n = surface.cast(p, d)
        if h is None:
            miss[i] = True
            h, n = p, -d
        V[i], N[i] = h, n
    out = Mesh(V + N * offset, m.f, N, m.v[:, :2])
    if miss.any():
        bad = np.where(out.f >= 0, miss[out.f], False).any(1)
        out = out.select(~bad)
    fn = out._fn_mixed()
    cn = out.n[out.f[:, 0]]
    if np.einsum("ij,ij->", fn, cn) < 0:
        out = out.flip_winding()
    return out
