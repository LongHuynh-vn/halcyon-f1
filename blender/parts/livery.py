"""Livery: paint boundaries are cut into the mesh, lettering is laid on as film.

The scheme takes its palette from the halcyon, the old name for the kingfisher:
deep teal back, bone-white flash, a thin copper line and bare carbon below.
"""
import numpy as np

from kit.curves import Fn, unit
from kit.lettering import Surface, dice, heavy, lay, mono, pill
from kit.mesh import Mesh, grid, merge, split

# side-view height of the line where paint gives way to bare carbon
waist = Fn([(-1.30, .150), (-1.00, .214), (-.70, .276), (-.35, .336), (0, .378), (.40, .410), (.80, .430),
            (1.20, .446), (1.55, .448), (1.95, .420), (2.35, .366), (2.75, .308), (3.05, .288), (3.35, .306),
            (3.75, .360)], sigma=.07, fair=True)

# width of the bone-white beak, measured around the nose from its centreline
beak = Fn([(-1.40, .70), (-1.16, .46), (-1.04, .305), (-.94, .205), (-.84, .140), (-.70, .096), (-.50, .070),
           (-.25, .048), (.00, .028), (.20, .010), (.30, -.004), (.60, -.05)], sigma=.035)

# lower edge of the flash that runs from the airbox to the tail, side view
flash = Fn([(1.90, .868), (2.10, .858), (2.35, .824), (2.65, .770), (3.00, .694), (3.35, .606), (3.75, .512)],
           sigma=.07, fair=True)

LINE = .0065                # copper pinstripe width


def surface_distance(m, value, grad):
    """Turn an implicit field into distance measured along the surface."""
    n = m.n
    g = grad - n * (grad * n).sum(1, keepdims=True)
    return value / np.maximum(np.linalg.norm(g, axis=1), .12)


def field_waist(m):
    y, z = m.v[:, 1], m.v[:, 2]
    e = 1e-3
    s = (waist(y + e) - waist(y - e)) / (2 * e)
    return surface_distance(m, z - waist(y), np.stack([0 * y, -s, 0 * y + 1], 1))


def field_flash(m):
    y, z = m.v[:, 1], m.v[:, 2]
    e = 1e-3
    s = (flash(y + e) - flash(y - e)) / (2 * e)
    return surface_distance(m, z - flash(y), np.stack([0 * y, -s, 0 * y + 1], 1))


def field_beak(m):
    # the second UV channel of the monocoque is arc length from the top centreline
    return np.abs(m.uv[:, 1]) - beak(m.v[:, 1])


def layered(m, field, below, line, above, width=LINE):
    """Split into below / pinstripe / above."""
    lo, rest = split(m, field(m), 0.0)
    mid, hi = split(rest, field(rest), width) if len(rest.f) else (rest, rest)
    return [(lo, below), (mid, line), (hi, above)]


def paint_chassis(m):
    out = []
    for piece, mat in layered(m, field_waist, "carbon_gloss", "paint_accent", "paint_primary"):
        if mat != "paint_primary":
            out.append((piece, mat))
            continue
        out += layered(piece, field_beak, "paint_secondary", "paint_accent", "paint_primary", .0050)
    # the white beak also replaces the carbon belly at the very tip
    fixed = []
    for piece, mat in out:
        if mat in ("carbon_gloss", "paint_accent") and len(piece.f):
            tip, back = split(piece, piece.v[:, 1], -1.045)
            fixed += [(tip, "paint_secondary"), (back, mat)]
        else:
            fixed.append((piece, mat))
    return fixed


def paint_skin(m, flashed=True):
    out = []
    for piece, mat in layered(m, field_waist, "carbon_gloss", "paint_accent", "paint_primary"):
        if mat != "paint_primary" or not flashed:
            out.append((piece, mat))
            continue
        for p2, m2 in layered(piece, field_flash, "paint_primary", "paint_accent", "paint_secondary", .0050):
            out.append((p2, m2))
    return out


# --------------------------------------------------------------------------- #
def wordmark_on_pod(skin, side):
    h = .086
    m, w = heavy("HALCYON", h)
    m = dice(m, .0065)
    s = Surface(skin)
    y0, L = 1.575, w

    def base(y):
        return waist(y) + .0215

    def origin(q):
        u, v = q[:, 0], q[:, 1]
        y = y0 + u if side > 0 else y0 + L + .01 - u
        e = 1e-3
        slope = (base(y + e) - base(y - e)) / (2 * e)
        return np.stack([np.full(len(u), side * 1.2), y - slope * v * (1 if side > 0 else 1), base(y) + v], 1)

    return lay(m, s, origin, (-side, 0, 0))


def number_on_fin(fin, side):
    m, w = heavy("71", .094, slant=.17)
    m = dice(m, .01)
    s = Surface(fin)
    y0 = 3.150

    def origin(q):
        u, v = q[:, 0], q[:, 1]
        y = y0 + (u if side > 0 else w - u)
        return np.stack([np.full(len(u), side * .5), y, .812 - .24 * (y - y0) + v], 1)

    return lay(m, s, origin, (-side, 0, 0))


def number_on_nose(ch):
    """Race number ahead of the cockpit, reading correctly from the front."""
    m, w = heavy("71", .150, slant=.0)
    m = dice(m, .0065)
    s = Surface(ch)

    def origin(q):
        return np.stack([q[:, 0] - w / 2 + .004, .365 + q[:, 1], np.full(len(q), 1.2)], 1)

    return lay(m, s, origin, (0, 0, -1))


def wing_marks(wing_mesh, flap_mesh):
    """Wordmarks on the front main plane and the rear flap."""
    out = []
    s = Surface(wing_mesh)
    m0, w = heavy("HALCYON", .050)
    m0 = dice(m0, .0065)
    sweep = .400
    for side in (1, -1):
        def origin(q, side=side):
            u, v = q[:, 0], q[:, 1]
            x = (.360 + u) if side > 0 else -(.360 + w) + u
            y = -1.158 + sweep * (np.abs(x) - .360) + v * .96
            return np.stack([x, y, np.full(len(u), .6)], 1)
        out.append(lay(m0, s, origin, (0, 0, -1)))
    r = Surface(flap_mesh)
    m1, w1 = heavy("HALCYON", .058)
    m1 = dice(m1, .0065)

    def rear(q):
        return np.stack([w1 / 2 + .005 - q[:, 0], np.full(len(q), 4.6), .868 + q[:, 1]], 1)

    # the forward face stays plain: the pylons would cut through a name there
    return merge(out), lay(m1, r, rear, (0, -1, 0))


def technical_marks(skin, ch, tips):
    """Small registration text: cockpit flank, endplates, sill."""
    out = []
    sc, sk, se = Surface(ch), Surface(skin), Surface(tips)
    for side in (1, -1):
        for text, h, y, z, srf in (("HC-01", .034, .640, .555, sc),):
            m, w = mono(text, h, .16)
            m = dice(m, .02)

            def origin(q, side=side, y=y, z=z, w=w):
                u, v = q[:, 0], q[:, 1]
                yy = y + (u if side > 0 else w - u)
                return np.stack([np.full(len(u), side * 1.0), yy, z + .055 * (yy - y) + v], 1)
            out.append(lay(m, srf, origin, (-side, 0, 0)))
        m, w = mono("HALCYON", .026, .17)
        m = dice(m, .02)

        def origin(q, side=side, w=w):
            u, v = q[:, 0], q[:, 1]
            yy = 3.990 + (u if side > 0 else w - u)
            # high enough to clear the rear tyre in a side view
            return np.stack([np.full(len(u), side * 1.2), yy, .690 + v], 1)
        out.append(lay(m, se, origin, (-side, 0, 0)))
    return merge(out)


# --------------------------------------------------------------------------- #
def tyre_marks(spec):
    """Sidewall lettering, wrapped round the tyre analytically."""
    from parts.wheels import settle, tyre_outline
    c = tyre_outline(spec["half"], spec["tread"], 400)
    t = np.gradient(c, axis=0)
    nrm = unit(np.stack([-t[:, 1], t[:, 0]], 1))
    nrm = nrm * np.sign((nrm[:, :1]).sum())
    r = c[:, 1]
    order = np.argsort(r)
    keep = order[c[order, 0] > spec["tread"] - .004]

    def wrap(m, r0, a0):
        """u runs along the circumference at radius r0, v is radial."""
        u, v = m.v[:, 0], m.v[:, 1]
        rr = r0 + v
        a = a0 + u / r0
        x = np.interp(rr, r[keep], c[keep, 0])
        nx = np.interp(rr, r[keep], nrm[keep, 0])
        ny = np.interp(rr, r[keep], nrm[keep, 1])
        N = np.stack([nx, ny * -np.cos(a), ny * np.sin(a)], 1)
        P = np.stack([x, -rr * np.cos(a), rr * np.sin(a)], 1)
        P = settle(P[:, None], spec)[:, 0]
        out = Mesh(P + N * .0005, m.f, unit(N), m.v[:, :2])
        return out if (out._fn_mixed()[:, 0]).sum() > 0 else out.flip_winding()

    light, accent = [], []
    rm = .2835
    for k in range(2):
        a = np.pi / 2 + np.pi * k
        m, w = mono("MERIDIAN", .030, .20, .34)
        light.append(wrap(dice(m, .007), rm, a - w / rm / 2))
        # paired arcs either side of the name
        for s in (-1, 1):
            w2 = .150
            bar = pill(w2, .0075)
            mid = a + s * (w / rm / 2 + .22 + w2 / rm / 2)
            light.append(wrap(bar, rm + .0155, mid - w2 / rm / 2))
            accent.append(wrap(bar, rm + .0045, mid - w2 / rm / 2))
    for k in range(2):
        a = np.pi * k
        txt = "305/720-18" if spec["tread"] < .18 else "405/720-18"
        m, w = mono(txt, .0125, .18, .36)
        light.append(wrap(dice(m, .007), rm + .004, a - w / rm / 2))
    return merge(light), merge(accent)


def safety_marks(skin):
    """Extinguisher and neutral-switch roundels by the roll hoop."""
    s = Surface(skin)
    ring_l, ring_a, glyphs = [], [], []
    a = np.linspace(0, 2 * np.pi, 49)
    for side in (1, -1):
        for ch, y, z, bag in (("E", 2.186, .946, ring_a), ("N", 2.082, .952, ring_l)):
            r1, r0 = .0155, .0130
            P = np.stack([np.stack([r * np.cos(a), r * np.sin(a), 0 * a], 1) for r in (r0, r1)], 0)
            ring = grid(P).facing((0, 0, 1))
            ring.n = np.tile([0, 0, 1.0], (len(ring.v), 1))
            m, w = mono(ch, .0135, .20)
            m = m.translate(-w / 2, -.0068, 0)

            def origin(q, side=side, y=y, z=z):
                return np.stack([np.full(len(q), side * .6), y + side * q[:, 0], z + q[:, 1]], 1)
            bag.append(lay(ring, s, origin, (-side, 0, 0)))
            bag.append(lay(dice(m, .006), s, origin, (-side, 0, 0)))
    return merge(ring_l), merge(ring_a)
