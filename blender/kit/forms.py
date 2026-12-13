"""Form generators: aerofoil lofts, faired tubes, revolved parts, blended solids."""
import numpy as np

from .curves import unit, tangents, cosine_space
from .mesh import Mesh, grid, merge


# --------------------------------------------------------------------------- #
#  Aerofoil-style lofts
# --------------------------------------------------------------------------- #
def foil_profile(n=26, te=0.0, kind="foil", le_len=None, te_len=None, camber_pos=0.45):
    """Chordwise stations x (0..1) and half-thickness shape h (max 1).

    'foil'  aerofoil thickness with a finite trailing edge
    'plate' constant thickness with an elliptical nose and a rounded tail
    'lens'  symmetric ellipse, used for suspension fairings
    """
    if kind == "foil":
        x = cosine_space(n)
        h = 5 * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1036 * x ** 4)
        h = h / h.max()
        h = np.clip(h, 0, None) * (1 - te) + te * np.sqrt(np.clip(x, 0, 1)) * (x > 0)
        # close the tail with a tiny radius
        x = np.concatenate([x, [1.0]])
        h = np.concatenate([h, [0.0]])
    elif kind == "strut":
        # fully rounded streamline section, thickest at about 43 % chord
        x = cosine_space(n)
        h = np.sqrt(np.clip(1 - (2 * x ** .82 - 1) ** 2, 0, None))
    elif kind == "lens":
        x = cosine_space(n)
        h = np.sqrt(np.clip(1 - (2 * x - 1) ** 2, 0, None))
    elif kind == "teardrop":
        x = cosine_space(n)
        h = np.sqrt(x) * (1 - x) ** 0.72
        h = h / h.max()
    else:
        le = 0.04 if le_len is None else le_len
        ta = le * 0.6 if te_len is None else te_len
        a = np.linspace(0, np.pi / 2, 7)
        x0 = le * (1 - np.cos(a))
        h0 = np.sin(a)
        mid = np.linspace(le, 1 - ta, max(n - 14, 3))[1:-1]
        x1 = 1 - ta * (1 - np.cos(a[::-1]))
        h1 = np.sin(a[::-1])
        x = np.concatenate([x0, mid, x1])
        h = np.concatenate([h0, np.ones_like(mid), h1])
    return x, h


def shell(P, th, rim=4, uv=None):
    """Give a surface patch (M, N, 3) real thickness with rounded edges."""
    P = np.asarray(P, float)
    base = grid(P)
    N = base.n.reshape(P.shape)
    h = np.broadcast_to(np.asarray(th, float), P.shape[:2]) / 2
    top, bot = P + N * h[..., None], P - N * h[..., None]
    parts = [grid(top), grid(bot).flip()]
    M, K = P.shape[:2]

    def edge(line, nrm, inner, hh):
        out_dir = line - inner
        out_dir = unit(out_dir - nrm * (out_dir * nrm).sum(1, keepdims=True))
        rows = []
        for a in np.linspace(0, np.pi, rim + 3):
            rows.append(line + nrm * (hh * np.cos(a))[:, None] + out_dir * (hh * np.sin(a))[:, None])
        g = grid(np.array(rows))
        s = np.einsum("ij,ij->", g._fn_mixed(), g.centroids() - np.repeat(
            (0.5 * (line[:-1] + line[1:]))[None], rim + 2, 0).reshape(-1, 3))
        return g if s > 0 else g.flip()

    parts.append(edge(P[0], N[0], P[1], h[0]))
    parts.append(edge(P[-1], N[-1], P[-2], h[-1]))
    parts.append(edge(P[:, 0], N[:, 0], P[:, 1], h[:, 0]))
    parts.append(edge(P[:, -1], N[:, -1], P[:, -2], h[:, -1]))
    # spherical-ish corners are tiny at these thicknesses; overlap hides them
    return merge([p.clean() for p in parts])


def wing(LE, TE, thick, camber=0.0, profile="foil", n=26, te=0.06, le_len=None, te_len=None,
         up=None, round_tips=(0.0, 0.0), cap=True, camber_pos=0.45, spline=0, camber_fn=None):
    """Loft an aerofoil between a leading-edge and a trailing-edge curve.

    LE, TE    (M, 3) spanwise curves; spline > 0 refines them with a C2 spline
    thick     maximum thickness in metres, scalar or (M,)
    camber    maximum camber as a fraction of chord, scalar or (M,); + is towards the normal
    up        reference direction that fixes the sign of the section normal
    """
    LE, TE = np.asarray(LE, float), np.asarray(TE, float)
    M0 = len(LE)
    thick = np.broadcast_to(np.asarray(thick, float), (M0,)).astype(float)
    camber = np.broadcast_to(np.asarray(camber, float), (M0,)).astype(float)
    if spline:
        stack = np.hstack([LE, TE, thick[:, None], camber[:, None]])
        mid = 0.5 * (LE + TE)
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(mid, axis=0), axis=1))])
        fine = _spline_by_param(s, stack, np.linspace(0, s[-1], spline))
        LE, TE, thick, camber = fine[:, :3], fine[:, 3:6], fine[:, 6], fine[:, 7]
    M = len(LE)
    chord = TE - LE
    c = np.linalg.norm(chord, axis=1)
    span = tangents(0.5 * (LE + TE))
    nrm = unit(np.cross(chord, span))
    if up is not None:
        ref = np.asarray(up, float)
        ref = np.broadcast_to(ref, (M, 3))
        # one sign for the whole span keeps the loft from twisting
        if (nrm * ref).sum() < 0:
            nrm = -nrm
    x, h = foil_profile(n, te=te, kind=profile, le_len=le_len, te_len=te_len)
    cp = camber_pos
    yc = np.where(x < cp, (2 * cp * x - x ** 2) / cp ** 2,
                  ((1 - 2 * cp) + 2 * cp * x - x ** 2) / (1 - cp) ** 2)
    if camber_fn is not None:
        yc = camber_fn(x)
    xs = np.concatenate([x[::-1], x[1:]])
    hs = np.concatenate([h[::-1], -h[1:]])
    ys = np.concatenate([yc[::-1], yc[1:]])

    def ring(i, shrink=1.0, push=0.0, mid=0.0):
        base = LE[i] + chord[i] * xs[:, None]
        off = nrm[i] * (camber[i] * c[i] * ys + 0.5 * thick[i] * hs * shrink)[:, None]
        return base + off + span[i] * push

    rings = []
    r0, r1 = round_tips
    k = 6
    if r0:
        for a in np.linspace(np.pi / 2, 0, k, endpoint=False):
            rings.append(ring(0, np.cos(a) + 1e-4, -r0 * np.sin(a)))
    rings += [ring(i) for i in range(M)]
    if r1:
        for a in np.linspace(0, np.pi / 2, k + 1)[1:]:
            rings.append(ring(M - 1, np.cos(a) + 1e-4, r1 * np.sin(a)))
    P = np.array(rings)
    parts = [grid(P)]
    if cap:
        for end in (0, -1):
            parts.append(_ladder_cap(P[end], len(x)))
    parts = [p.clean() for p in parts]
    # caps inherit their orientation from the loft so the solid closes cleanly
    body = parts[0]
    mid = merge(parts).v.mean(0)
    if merge(parts).volume() < 0:
        body = body.flip()
    out = [body]
    for c, end, sgn in zip(parts[1:], (0, -1), (-1, 1)):
        want = sgn * span[end]
        out.append(c.flip() if (c._fn_mixed() @ want).sum() < 0 else c)
    m = merge(out)
    return m if m.volume() > 0 else merge([body.flip()] + out[1:])


def _ladder_cap(loop, nx):
    """Cap an aerofoil loop by pairing upper and lower points."""
    up = loop[:nx][::-1]
    lo = loop[nx - 1:]
    return grid(np.stack([up, lo], axis=0))


def _spline_by_param(s, Y, sq):
    m = len(s)
    if m == 2:
        t = ((sq - s[0]) / (s[1] - s[0]))[:, None]
        return Y[0] * (1 - t) + Y[1] * t
    h = np.diff(s)
    A = np.zeros((m, m))
    b = np.zeros((m, Y.shape[1]))
    A[0, 0] = A[-1, -1] = 1
    for i in range(1, m - 1):
        A[i, i - 1], A[i, i], A[i, i + 1] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
        b[i] = 6 * ((Y[i + 1] - Y[i]) / h[i] - (Y[i] - Y[i - 1]) / h[i - 1])
    Mm = np.linalg.solve(A, b)
    i = np.clip(np.searchsorted(s, sq, side="right") - 1, 0, m - 2)
    a = (s[i + 1] - sq)[:, None]
    bb = (sq - s[i])[:, None]
    hh = h[i][:, None]
    return (Mm[i] * a ** 3 + Mm[i + 1] * bb ** 3) / (6 * hh) \
        + (Y[i] / hh - Mm[i] * hh / 6) * a + (Y[i + 1] / hh - Mm[i + 1] * hh / 6) * bb


# --------------------------------------------------------------------------- #
#  Sweeps and revolves
# --------------------------------------------------------------------------- #
def tube(path, r, n=24, up=(0, 0, 1), ry=None, caps="flat", power=2.0, twist=0.0):
    """Sweep an ellipse (or superellipse) along a path. r/ry scalar or per-point.

    r is the radius along the side axis, ry along the 'up' axis.
    """
    p = np.asarray(path, float)
    M = len(p)
    r = np.broadcast_to(np.asarray(r, float), (M,))
    ry = r if ry is None else np.broadcast_to(np.asarray(ry, float), (M,))
    t = tangents(p)
    u = np.broadcast_to(np.asarray(up, float), (M, 3))
    side = unit(np.cross(t, u))
    upv = unit(np.cross(side, t))
    if np.any(twist):
        tw = np.broadcast_to(np.asarray(twist, float), (M,))[:, None]
        side, upv = side * np.cos(tw) + upv * np.sin(tw), upv * np.cos(tw) - side * np.sin(tw)
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ca, sa = np.cos(a), np.sin(a)
    e = 2.0 / power
    ca = np.sign(ca) * np.abs(ca) ** e
    sa = np.sign(sa) * np.abs(sa) ** e

    def ring(i, k=1.0, push=0.0):
        return p[i] + side[i] * (r[i] * k * ca)[:, None] + upv[i] * (ry[i] * k * sa)[:, None] + t[i] * push

    rings = []
    if caps == "round":
        rm = min(r[0], ry[0])
        for b in np.linspace(np.pi / 2, 0, 6, endpoint=False):
            rings.append(ring(0, max(np.cos(b), 1e-4), -rm * np.sin(b)))
    rings += [ring(i) for i in range(M)]
    if caps == "round":
        rm = min(r[-1], ry[-1])
        for b in np.linspace(0, np.pi / 2, 7)[1:]:
            rings.append(ring(M - 1, max(np.cos(b), 1e-4), rm * np.sin(b)))
    P = np.array(rings)
    parts = [grid(P, closed_v=True).clean()]
    if caps == "flat":
        parts += [disc_fan(P[0]), disc_fan(P[-1])]
    return _orient_parts(parts)


def disc_fan(loop, centre=None):
    loop = np.asarray(loop, float)
    c = loop.mean(0) if centre is None else np.asarray(centre, float)
    n = len(loop)
    v = np.vstack([loop, c])
    f = np.stack([np.arange(n), (np.arange(n) + 1) % n, np.full(n, n)], 1)
    uv = v[:, :2] - c[:2]
    return Mesh(v, f, uv=uv)


def _orient_parts(parts):
    """Make separately shaded patches agree, then point the solid outwards."""
    centre = merge(parts).v.mean(0)
    body = parts[0]
    out = [body]
    s = np.einsum("ij,ij->", body._fn_mixed(), body.centroids() - centre)
    if s < 0:
        out = [body.flip()]
    for c in parts[1:]:
        s = np.einsum("ij,ij->", c._fn_mixed(), c.centroids() - centre)
        out.append(c.flip() if s < 0 else c)
    return merge(out)


def revolve(profile, n=96, axis="x", closed=False, arc=2 * np.pi, start=0.0, flip=None, smooth=True):
    """Revolve (axial, radius) points around an axis through the origin."""
    pr = np.asarray(profile, float)
    full = abs(arc - 2 * np.pi) < 1e-9
    a = start + (np.linspace(0, arc, n, endpoint=not full) if not full
                 else np.linspace(0, 2 * np.pi, n, endpoint=False))
    ca, sa = np.cos(a), np.sin(a)
    ax, r = pr[:, 0], pr[:, 1]
    Z = np.zeros((len(pr), len(a), 3))
    if axis == "x":
        Z[..., 0] = ax[:, None]
        Z[..., 1] = r[:, None] * ca
        Z[..., 2] = r[:, None] * sa
    elif axis == "y":
        Z[..., 1] = ax[:, None]
        Z[..., 0] = r[:, None] * sa
        Z[..., 2] = r[:, None] * ca
    else:
        Z[..., 2] = ax[:, None]
        Z[..., 0] = r[:, None] * ca
        Z[..., 1] = r[:, None] * sa
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pr, axis=0), axis=1))])
    aa = np.concatenate([a, [start + 2 * np.pi]]) if full else a
    rm = max(r.mean(), 1e-6)
    uv = np.stack([np.repeat(s[:, None], len(aa), 1), np.repeat((aa * rm)[None], len(pr), 0)], -1)
    m = grid(Z, closed_u=closed, closed_v=full, uv=None if closed else uv)
    if flip:
        m = m.flip()
    return m.clean()


def turned(profiles, n=96, axis="x"):
    """Closed turned part from several smooth profile segments."""
    parts = [revolve(p, n, axis) for p in profiles]
    m = merge(parts)
    return m.outward()


def fillet_poly(pts, r, seg=5, closed=False):
    """Round the corners of a polyline in any dimension. r scalar or per-corner."""
    p = np.asarray(pts, float)
    n = len(p)
    r = np.broadcast_to(np.asarray(r, float), (n,))
    out = []
    rng = range(n)
    for i in rng:
        if not closed and i in (0, n - 1):
            out.append(p[i][None])
            continue
        a, b, c = p[(i - 1) % n], p[i], p[(i + 1) % n]
        u, v = a - b, c - b
        lu, lv = np.linalg.norm(u), np.linalg.norm(v)
        u, v = u / max(lu, 1e-12), v / max(lv, 1e-12)
        cosang = np.clip(u @ v, -1, 1)
        half = np.arccos(cosang) / 2
        if r[i] <= 0 or half > np.pi / 2 - 1e-3 or half < 1e-3:
            out.append(b[None])
            continue
        t = min(r[i] / np.tan(half), 0.48 * lu, 0.48 * lv)
        rr = t * np.tan(half)
        bis = unit(u + v)
        o = b + bis * (rr / np.sin(half))
        s, e = b + u * t, b + v * t
        a0, a1 = s - o, e - o
        ang = np.pi - 2 * half
        k = np.linspace(0, 1, seg + 1)[:, None]
        arc = (np.sin((1 - k) * ang) * a0 + np.sin(k * ang) * a1) / np.sin(ang)
        out.append(o + arc)
    return np.vstack(out)


def prism(poly, z0, z1, bevel=0.0, seg=3):
    """Extrude a closed 2-D polygon (x, y) from z0 to z1 with rounded rims."""
    poly = np.asarray(poly, float)
    area = 0.5 * np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1])
    if area < 0:
        poly = poly[::-1]
    n = len(poly)
    e = unit(np.roll(poly, -1, axis=0) - poly)
    en = np.stack([e[:, 1], -e[:, 0]], 1)
    pn = en + np.roll(en, 1, axis=0)
    L = (pn * en).sum(1, keepdims=True)
    pn = pn / np.where(np.abs(L) < 0.3, 0.3, L)

    def lay(off, z):
        return np.hstack([poly - pn * off, np.full((n, 1), z)])

    lo = [lay(bevel * (1 - np.sin(a)), z0 + bevel * (1 - np.cos(a))) for a in np.linspace(0, np.pi / 2, seg + 1)] \
        if bevel else [lay(0, z0)]
    hi = [lay(bevel * (1 - np.cos(a)), z1 - bevel * (1 - np.sin(a))) for a in np.linspace(0, np.pi / 2, seg + 1)] \
        if bevel else [lay(0, z1)]
    wall = grid(np.array(lo + hi), closed_v=True)
    caps = [cap_polygon(lo[0], down=True), cap_polygon(hi[-1])]
    return merge([wall.outward() if bevel == 0 else _out2(wall, poly)] + caps)


def _out2(wall, poly):
    c = np.append(poly.mean(0), wall.v[:, 2].mean())
    s = np.einsum("ij,ij->", wall._fn_mixed(), wall.centroids() - c)
    return wall.flip() if s < 0 else wall


def cap_polygon(loop, down=False):
    """Triangulate a planar loop (ear clipping through Blender's tessellator)."""
    from mathutils import Vector
    from mathutils.geometry import tessellate_polygon
    loop = np.asarray(loop, float)
    t = tessellate_polygon([[Vector(p) for p in loop]])
    f = np.array([list(x) for x in t], int)
    m = Mesh(loop, f, uv=loop[:, :2])
    want = -1 if down else 1
    if m._fn_mixed()[:, 2].sum() * want < 0:
        m = m.flip()
    return m


def rbox(size, r=0.004, seg=3, sub=1, centre=(0, 0, 0)):
    """Rounded box with exact normals."""
    hx, hy, hz = np.asarray(size, float) / 2
    r = min(r, hx * 0.999, hy * 0.999, hz * 0.999)

    def axis_pts(h):
        a = np.sin(np.linspace(-np.pi / 4, 0, seg + 1)) / np.sin(np.pi / 4)
        lo = -h + r * (1 + np.tan(np.linspace(-np.pi / 4, 0, seg + 1)))
        hi = -lo[::-1]
        mid = np.linspace(lo[-1], hi[0], sub + 1)[1:-1]
        return np.concatenate([lo, mid, hi])

    H = np.array([hx, hy, hz])
    parts = []
    for ax in range(3):
        u, v = (ax + 1) % 3, (ax + 2) % 3
        pu, pv = axis_pts(H[u]), axis_pts(H[v])
        for sgn in (-1, 1):
            P = np.zeros((len(pu), len(pv), 3))
            P[..., ax] = sgn * H[ax]
            P[..., u] = pu[:, None]
            P[..., v] = pv[None]
            m = grid(P, flip=sgn < 0)
            core = np.clip(m.v, -(H - r), H - r)
            d = unit(m.v - core)
            m = Mesh(core + d * r, m.f, d, m.uv)
            parts.append(m)
    out = merge(parts)
    if out.volume() < 0:
        out = out.flip()
        out.n = -out.n if (out.n * (out.v)).sum() < 0 else out.n
    return out.translate(centre)


def frame_from(z, x_hint=(1, 0, 0)):
    """Rotation whose local Z follows z; columns are the local axes in world space."""
    z = unit(np.asarray(z, float))
    x = np.asarray(x_hint, float)
    x = x - z * (x @ z)
    if np.linalg.norm(x) < 1e-6:
        x = np.array([0, 1, 0.0]) - z * z[1]
    x = unit(x)
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)


def place(m, pos, z, x_hint=(1, 0, 0)):
    return m.transform(frame_from(z, x_hint), pos)


def cylinder(p0, p1, r, n=32, bevel=0.0, r1=None):
    """Straight turned pin between two points with chamfered ends."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = np.linalg.norm(p1 - p0)
    r1 = r if r1 is None else r1
    b = min(bevel, L * 0.45, r * 0.9, r1 * 0.9)
    if b > 0:
        a = np.linspace(0, np.pi / 2, 4)
        lo = np.stack([b * (1 - np.cos(a)), r - b * (1 - np.sin(a))], 1)
        hi = np.stack([L - b * (1 - np.sin(a)), r1 - b * (1 - np.cos(a))], 1)
        prof = [np.array([[0, 0], [0, r - b]]), np.vstack([lo, hi]), np.array([[L, r1 - b], [L, 0]])]
    else:
        prof = [np.array([[0, 0], [0, r]]), np.array([[0, r], [L, r1]]), np.array([[L, r1], [L, 0]])]
    m = turned(prof, n, axis="z")
    return place(m, p0, p1 - p0)


def bolt(pos, normal, r=0.005, h=0.0022, hexr=None, kind="hex"):
    """Button-head fastener with a recessed hex drive."""
    hexr = r * 0.5 if hexr is None else hexr
    a = np.linspace(0, np.pi / 2, 5)
    dome = np.stack([h * np.sin(a) * 0.55 + h * 0.45, r - r * 0.28 * (1 - np.cos(a))], 1)
    side = np.array([[-0.0006, r], [h * 0.45, r]])
    top = np.array([[h, r * 0.72], [h, hexr * 1.02]])
    parts = [revolve(p, 18, "z") for p in (side, dome, top)]
    w = np.array([[h, hexr], [h * 0.15, hexr]])
    parts.append(revolve(w, 6, "z", flip=True))
    parts.append(disc_fan(np.stack([hexr * np.cos(np.arange(6) * np.pi / 3),
                                    hexr * np.sin(np.arange(6) * np.pi / 3),
                                    np.full(6, h * 0.15)], 1)))
    out = []
    for i, p in enumerate(parts):
        want = p.centroids().copy()
        if i in (0, 1):
            s = (p._fn_mixed() * np.c_[want[:, :2], np.abs(want[:, 2])]).sum()
        elif i == 3:
            s = -(p._fn_mixed()[:, :2] * want[:, :2]).sum()
        else:
            s = p._fn_mixed()[:, 2].sum()
        out.append(p.flip() if s < 0 else p)
    return place(merge(out), pos, normal)


def hexnut(pos, normal, r=0.008, h=0.006, bore=0.0):
    a = np.arange(6) * np.pi / 3
    poly = np.stack([r * np.cos(a), r * np.sin(a)], 1)
    return place(prism(poly, 0, h, bevel=h * 0.12, seg=2), pos, normal)


# --------------------------------------------------------------------------- #
#  Blended solids from signed distance fields
# --------------------------------------------------------------------------- #
def smin(a, b, k):
    """C2 smooth minimum: blends two solids with a fillet of size k."""
    d = np.abs(a - b)
    kk = np.maximum(k - d, 0) / k
    return np.minimum(a, b) - kk ** 3 * k / 6


def smax(a, b, k):
    return -smin(-a, -b, k)


def sdf_mesh(fn, lo, hi, h, project=6):
    """Surface-nets mesh of fn(p) = 0 with vertices snapped to the exact surface."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    n = np.ceil((hi - lo) / h).astype(int) + 1
    ax = [lo[i] + h * np.arange(n[i]) for i in range(3)]
    F = np.empty(tuple(n))
    yy, zz = np.meshgrid(ax[1], ax[2], indexing="ij")
    flat = np.stack([np.zeros(yy.size), yy.ravel(), zz.ravel()], 1)
    for i, x in enumerate(ax[0]):
        flat[:, 0] = x
        F[i] = fn(flat).reshape(n[1], n[2])
    s = F < 0
    corners = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    cnt = sum(s[i:n[0] - 1 + i, j:n[1] - 1 + j, k:n[2] - 1 + k].astype(np.int8) for i, j, k in corners)
    act = (cnt > 0) & (cnt < 8)
    vid = np.full(act.shape, -1)
    cells = np.argwhere(act)
    vid[act] = np.arange(len(cells))
    acc = np.zeros((len(cells), 3))
    num = np.zeros(len(cells))
    ci, cj, ck = cells.T
    for axis in range(3):
        o1, o2 = [a for a in range(3) if a != axis]
        for a in (0, 1):
            for b in (0, 1):
                off = [0, 0, 0]
                off[o1], off[o2] = a, b
                f0 = F[ci + off[0], cj + off[1], ck + off[2]]
                off2 = list(off)
                off2[axis] = 1
                f1 = F[ci + off2[0], cj + off2[1], ck + off2[2]]
                m = (f0 < 0) != (f1 < 0)
                t = f0[m] / (f0[m] - f1[m])
                p = np.tile(np.array(off, float), (m.sum(), 1))
                p[:, axis] = t
                acc[m] += p
                num[m] += 1
    v = lo + h * (cells + acc / num[:, None])
    faces = []
    for axis in range(3):
        o1, o2 = (axis + 1) % 3, (axis + 2) % 3
        sl0 = [slice(None)] * 3
        sl1 = [slice(None)] * 3
        sl0[axis] = slice(0, -1)
        sl1[axis] = slice(1, None)
        a, b = s[tuple(sl0)], s[tuple(sl1)]
        e = np.argwhere(a != b)
        ok = (e[:, o1] > 0) & (e[:, o2] > 0) & (e[:, o1] < n[o1] - 1) & (e[:, o2] < n[o2] - 1)
        e = e[ok]
        inside = a[tuple(e.T)]
        q = []
        for d1, d2 in ((0, 0), (-1, 0), (-1, -1), (0, -1)):
            c = e.copy()
            c[:, o1] += d1
            c[:, o2] += d2
            q.append(vid[tuple(c.T)])
        q = np.stack(q, 1)
        q[~inside] = q[~inside][:, ::-1]
        faces.append(q)
    f = np.vstack(faces)
    f = f[(f >= 0).all(1)]

    def grad(p):
        e = h * 0.05
        g = np.empty_like(p)
        for i in range(3):
            d = np.zeros(3)
            d[i] = e
            g[:, i] = (fn(p + d) - fn(p - d)) / (2 * e)
        return g

    for _ in range(project):
        g = grad(v)
        step = fn(v)[:, None] * g / np.maximum((g ** 2).sum(1, keepdims=True), 1e-9)
        ln = np.linalg.norm(step, axis=1, keepdims=True)
        v = v - step * np.minimum(1, 0.6 * h / np.maximum(ln, 1e-12))
    m = Mesh(v, f, unit(grad(v)), v[:, :2])
    if m.volume() < 0:
        m = m.flip_winding()
    return m


def sd_capsule(p, a, b, ra, rb=None):
    a, b = np.asarray(a, float), np.asarray(b, float)
    rb = ra if rb is None else rb
    e = b - a
    t = np.clip(((p - a) @ e) / (e @ e), 0, 1)
    return np.linalg.norm(p - a - t[:, None] * e, axis=1) - (ra + (rb - ra) * t)


def sd_tube(p, path, ra, rb, up=(0, 0, 1)):
    """Approximate distance to an elliptical tube swept along a dense path.

    ra is the half-width across the path, rb the half-height along 'up'; both
    may vary per path point.
    """
    path = np.asarray(path, float)
    M = len(path)
    ra = np.broadcast_to(np.asarray(ra, float), (M,))
    rb = np.broadcast_to(np.asarray(rb, float), (M,))
    up = np.broadcast_to(np.asarray(up, float), (M, 3))
    t = tangents(path)
    side = unit(np.cross(t, up))
    upv = unit(np.cross(side, t))
    best = np.full(len(p), np.inf)
    idx = np.zeros(len(p), int)
    par = np.zeros(len(p))
    for i in range(M - 1):
        e = path[i + 1] - path[i]
        w = p - path[i]
        k = np.clip((w @ e) / (e @ e), 0, 1)
        d = ((w - k[:, None] * e) ** 2).sum(1)
        m = d < best
        best[m], idx[m], par[m] = d[m], i, k[m]
    k = par[:, None]
    c = path[idx] * (1 - k) + path[idx + 1] * k
    s = unit(side[idx] * (1 - k) + side[idx + 1] * k)
    u = unit(upv[idx] * (1 - k) + upv[idx + 1] * k)
    tt = unit(t[idx] * (1 - k) + t[idx + 1] * k)
    a = ra[idx] * (1 - par) + ra[idx + 1] * par
    b = rb[idx] * (1 - par) + rb[idx + 1] * par
    w = p - c
    la, lb, lt = (w * s).sum(1), (w * u).sum(1), (w * tt).sum(1)
    q = np.sqrt((la / a) ** 2 + (lb / b) ** 2 + (lt / np.minimum(a, b)) ** 2)
    # first-order distance for an ellipse
    g = np.sqrt((la / a ** 2) ** 2 + (lb / b ** 2) ** 2 + (lt / np.minimum(a, b) ** 2) ** 2) / np.maximum(q, 1e-9)
    return np.where(q < 1e-6, -np.minimum(a, b), (q - 1) / np.maximum(g, 1e-9))


def sd_box(p, c, half, r=0.0, R=None):
    q = p - np.asarray(c, float)
    if R is not None:
        q = q @ np.asarray(R, float)
    d = np.abs(q) - (np.asarray(half, float) - r)
    return np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(1), 0) - r


def sd_cylinder(p, a, b, r):
    a, b = np.asarray(a, float), np.asarray(b, float)
    e = b - a
    L = np.linalg.norm(e)
    e = e / L
    w = p - a
    h = w @ e
    rad = np.linalg.norm(w - h[:, None] * e, axis=1) - r
    ax = np.maximum(-h, h - L)
    return np.minimum(np.maximum(rad, ax), 0) + np.sqrt(np.maximum(rad, 0) ** 2 + np.maximum(ax, 0) ** 2)
