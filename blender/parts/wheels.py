"""Tyres, rims, covers, centre-lock nuts and brake discs.

Everything is built in a wheel frame: axle along X, +X outboard, origin at the
wheel centre. The right-hand wheels are mirrored copies.
"""
import numpy as np

from kit.curves import natural_spline, resample, unit, smoothstep
from kit.forms import revolve, turned, fillet_poly, prism, cylinder
from kit.mesh import Mesh, grid, merge, radial, split
from parts.spec import AXLE_Z, TYRE_R

RIM_R = 0.2453              # outer lip radius (490.6 mm)


# --------------------------------------------------------------------------- #
def tyre_outline(half, tread, n=60):
    """Half outline (lateral, radius) from crown to bead."""
    w = half
    pts = [(0, .3600), (.32 * tread, .35985), (.64 * tread, .3592), (.86 * tread, .3578),
           (tread - .004, .3545), (w - .0135, .3455), (w - .0052, .3300), (w - .0009, .3100),
           (w, .2900), (w - .0018, .2710), (w - .0052, .2560), (w - .0085, .2475),
           (w - .0130, .2420), (w - .0200, .2350)]
    c = natural_spline(np.array(pts), 400)
    # moulded ribs on the sidewall: rim protector and two fine witness lines
    t = np.gradient(c, axis=0)
    nrm = unit(np.stack([t[:, 1], -t[:, 0]], 1)) * -1
    r = c[:, 1]
    side = c[:, 0] > tread
    bump = 0.0011 * np.exp(-((r - .2605) / .0022) ** 2) + 0.0005 * np.exp(-((r - .3385) / .0009) ** 2) \
        + 0.0004 * np.exp(-((r - .3330) / .0008) ** 2)
    c = c + nrm * (bump * side)[:, None]
    dens = lambda u: np.interp(u, [0, .30, .42, .55, .70, .80, 1], [.35, .5, 2.2, 2.0, 1.4, 2.4, 2.0])
    return resample(c, n, density=dens)


def tyre(spec, n=144):
    h = tyre_outline(spec["half"], spec["tread"])
    full = np.vstack([h[::-1] * [-1, 1], h[1:]])
    a = np.linspace(0, 2 * np.pi, n, endpoint=False) - np.pi / 2
    # more segments through the contact patch
    a = a - 0.45 * np.sin(a + np.pi / 2) * 0.35
    P = np.zeros((len(full), n, 3))
    P[..., 0] = full[:, :1]
    P[..., 1] = full[:, 1:] * np.cos(a)
    P[..., 2] = full[:, 1:] * np.sin(a)
    P = settle(P, spec)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(full, axis=0), axis=1))])
    aa = np.concatenate([a, [a[0] + 2 * np.pi]])
    uv = np.stack([np.repeat((aa * TYRE_R)[None], len(full), 0), np.repeat(s[:, None], n + 1, 1),
                   np.repeat(np.abs(full[:, :1]), n + 1, 1)], -1)
    m = radial(grid(P, closed_v=True, uv=uv))
    tread, wall = split(m, m.uv[:, 2], spec["tread"] - 0.002)
    for k in (tread, wall):
        k.uv = k.uv[:, :2]
    return tread, wall


def settle(P, spec):
    """Flatten the contact patch and bulge the sidewall above it."""
    P = P.copy()
    z = P[..., 2] + AXLE_Z
    r = np.hypot(P[..., 1], P[..., 2])
    ang = np.arctan2(P[..., 1], -P[..., 2])
    near = np.exp(-(ang / 0.42) ** 2)
    wall = smoothstep(0.350, 0.300, r) * smoothstep(0.240, 0.275, r)
    P[..., 0] *= 1 + 0.020 * near * wall * (0.1775 / spec["half"])
    e = 0.0016
    z = 0.5 * (z + np.sqrt(z * z + e * e))
    P[..., 2] = z - AXLE_Z
    return P


# --------------------------------------------------------------------------- #
def rim(spec):
    """Forged rim: flanges, barrel and spokes behind the cover."""
    b = spec["half"] - 0.0075           # flange face
    R = RIM_R
    lip = fillet_poly([(b - .012, .2290), (b - .0075, .2375), (b - .0068, R), (b + .0005, R),
                       (b + .0005, .2360), (b - .0060, .2285), (b - .030, .2262)],
                      [0, .004, .0030, .0030, .004, .006, 0], seg=5)
    inner = fillet_poly([(-(b - .012), .2290), (-(b - .0075), .2375), (-(b - .0068), R), (-(b + .0005), R),
                         (-(b + .0005), .2365), (-(b - .004), .2300), (-(b - .030), .2262)],
                        [0, .004, .0030, .0030, .003, .004, 0], seg=5)
    barrel_o = np.array([(b - .030, .2262), (b - .06, .2240), (0, .2230), (-(b - .06), .2240), (-(b - .030), .2262)])
    parts = [orient_out(revolve(lip, 144)), orient_out(revolve(inner, 144))]
    parts.append(radial(revolve(natural_spline(barrel_o, 14), 96), -1))
    return merge(parts)


def centre(spec):
    """Dished wheel centre behind the cover: ties the hub flange to the barrel."""
    b = spec["half"] - 0.0075
    face = natural_spline(np.array([(b - .0415, .0300), (b - .0415, .0800), (b - .0440, .1150), (b - .0540, .1800),
                                    (b - .0700, .2250)]), 22)
    back = face - [.0085, 0]
    return turned([face, np.array([face[-1], back[-1]]), back[::-1], np.array([back[0], face[0]])], 96)


def orient_out(m):
    """Ring sections: face away from the ring's own core line."""
    r = np.hypot(m.v[:, 1], m.v[:, 2])
    core_x, core_r = 0.5 * (m.v[:, 0].min() + m.v[:, 0].max()), 0.5 * (r.min() + r.max())
    c = m.centroids()
    rc = np.hypot(c[:, 1], c[:, 2])
    d = np.stack([c[:, 0] - core_x, c[:, 1] * (1 - core_r / rc), c[:, 2] * (1 - core_r / rc)], 1)
    return m.flip() if np.einsum("ij,ij->", m._fn_mixed(), d) < 0 else m


def pocket(mesh, d, depth, tol=2e-5):
    """Press a pocket into a surface where d(p) < 0. Returns floor, walls, rest."""
    inside, rest = split(mesh, d)
    if not len(inside.f):
        return inside, inside, rest
    dv = np.abs(d(inside.v)) < tol
    f = inside.f
    edges = []
    for k in range(4):
        nxt = np.where(f[:, (k + 1) % 4] >= 0, f[:, (k + 1) % 4], f[:, 0])
        a, b = f[:, k], nxt
        ok = (a >= 0) & (b >= 0) & (a != b)
        edges.append(np.stack([a[ok], b[ok]], 1))
    e = np.vstack(edges)
    e = e[dv[e[:, 0]] & dv[e[:, 1]]]
    key = np.sort(e, axis=1)
    _, idx, cnt = np.unique(key, axis=0, return_index=True, return_counts=True)
    e = e[idx[cnt == 1]]
    floor = Mesh(inside.v - inside.n * depth, inside.f, inside.n, inside.uv)
    a, b = inside.v[e[:, 0]], inside.v[e[:, 1]]
    a2, b2 = floor.v[e[:, 0]], floor.v[e[:, 1]]
    V = np.stack([a, b, b2, a2], 1).reshape(-1, 3)
    F = np.arange(len(V)).reshape(-1, 4)
    wall = Mesh(V, F, uv=V[:, 1:3])
    return floor, wall, rest


def cover(spec, hand=1):
    """Carbon wheel cover: dished, with ten vents and a recessed hub well."""
    b = spec["half"] - 0.0075
    o = b - 0.0035
    prof = np.array([(o - .0040, .2322), (o - .0008, .2312), (o, .2285), (o - .0004, .2240), (o - .0030, .2050),
                     (o - .0072, .1800), (o - .0120, .1500), (o - .0165, .1200), (o - .0195, .0960),
                     (o - .0210, .0800), (o - .0214, .0735)])
    prof = resample(natural_spline(prof, 400), 48)
    m = revolve(prof, 234).facing((1, 0, 0))

    # nine shallow turbine scallops moulded into the dish
    def scallop(v):
        a = np.arctan2(v[:, 2], v[:, 1])
        r = np.hypot(v[:, 1], v[:, 2])
        u = np.clip((r - .0860) / (.2120 - .0860), 0, 1)
        env = np.sin(np.pi * u) ** 1.2
        ph = (9 * (a - hand * .62 * u) / (2 * np.pi)) % 1.0
        # steep leading flank, long trailing ramp
        w = np.where(ph < .20, smoothstep(0, .20, ph), smoothstep(1.0, .20, ph))
        out = v.copy()
        out[:, 0] -= .0075 * env * w
        return out

    m = m.deform(scallop)

    def vents(p):
        a = np.arctan2(p[:, 2], p[:, 1])
        r = np.hypot(p[:, 1], p[:, 2])
        d = np.full(len(p), 1.0)
        # tyre valve access and two balance-weight ports
        for ang, rr, hw, hh in ((.40, .2005, .0085, .0060), (2.50, .2005, .0052, .0052), (4.60, .2005, .0052, .0052)):
            da = (a - ang + np.pi) % (2 * np.pi) - np.pi
            d = np.minimum(d, np.hypot(np.maximum(np.abs(da * r) - (hw - hh), 0), r - rr) - hh)
        return d

    floor, wall, rest = pocket(m, vents, 0.0070)
    ring = lambda p: np.abs(np.hypot(p[:, 1], p[:, 2]) - 0.2235) - 0.0015
    stripe, rest = split(rest, ring)
    well = fillet_poly([(o - .0214, .0735), (o - .0216, .0700), (o - .040, .0672), (o - .0405, .0400)],
                       [0, .0012, .0030, 0], seg=4)
    w = revolve(well, 96).facing((1, 0, 0))
    return dict(face=rest, stripe=stripe, vent_floor=floor, vent_wall=wall, well=w)


def hub(spec, hand=1):
    """Axle end, drive pins and an anodised centre-lock nut with castellations."""
    o = spec["half"] - 0.0110 - 0.0405
    out = []
    nut = [fillet_poly([(o, .0470), (o + .0080, .0470), (o + .0105, .0445), (o + .0300, .0385), (o + .0345, .0360)],
                       [0, .001, .001, .002, 0], seg=3),
           fillet_poly([(o + .0345, .0360), (o + .0360, .0345), (o + .0360, .0262), (o + .0345, .0250)],
                       [0, .0008, .0008, 0], seg=3),
           np.array([(o + .0345, .0250), (o + .0080, .0236)])]
    parts = [radial(revolve(nut[0], 72)), revolve(nut[1], 72).facing((1, 0, 0)), radial(revolve(nut[2], 72), -1)]
    # castellations for the wheel gun socket
    for k in range(12):
        a = 2 * np.pi * k / 12
        tooth = prism(np.array([(-.0034, -.0015), (.0034, -.0015), (.0026, .0062), (-.0026, .0062)]), 0, .0200,
                      bevel=.0009, seg=2)
        R = np.stack([[0, -np.sin(a), np.cos(a)], [0, np.cos(a), np.sin(a)], [1, 0, 0]], 1)
        parts.append(tooth.transform(R, (o + .0095, .0405 * np.cos(a), .0405 * np.sin(a))))
    out.append((merge(parts), "metal_anodised"))
    flange = turned([fillet_poly([(o - .002, .0600), (o + .0035, .0600), (o + .0045, .0585), (o + .0045, .0470)],
                                 [0, .001, .001, 0], seg=3),
                     np.array([(o + .0045, .0470), (o - .002, .0470)]), np.array([(o - .002, .0470), (o - .002, .0600)])],
                    72)
    out.append((flange, "metal_machined"))
    axle = [fillet_poly([(o, .0230), (o + .0250, .0226), (o + .0285, .0200), (o + .0285, .0140)], [0, .002, .0015, 0], 3),
            np.array([(o + .0285, .0140), (o + .0060, .0130)]), np.array([(o + .0060, .0130), (o + .0060, .0001)])]
    ax = [radial(revolve(axle[0], 48)), radial(revolve(axle[1], 48), -1), revolve(axle[2], 48).facing((1, 0, 0))]
    out.append((merge(ax), "metal_titanium"))
    for k in range(6):
        a = 2 * np.pi * (k + .5) / 6
        c = np.array([0, .0535 * np.cos(a), .0535 * np.sin(a)])
        out.append((cylinder(c + [o + .004, 0, 0], c + [o + .0105, 0, 0], .0036, 18, .0008), "metal_titanium"))
    return out


def disc(spec):
    """Ventilated carbon brake disc with its titanium bell."""
    c = spec["disc"] - spec["x"]
    x0, x1 = c - .016, c + .016
    ring = [fillet_poly([(x0, .0980), (x0, .1640), (x1, .1640), (x1, .0980)], [0, .0012, .0012, 0], 3)]
    m = revolve(ring[0], 160)
    m = orient_out(m)

    def holes(p):
        a = np.arctan2(p[:, 2], p[:, 1])
        r = np.hypot(p[:, 1], p[:, 2])
        k = 2 * np.pi / 150
        best = np.full(len(p), 1.0)
        for row in range(5):
            aa = (a + (row % 2) * k / 2 + k / 2) % k - k / 2
            d = np.hypot(aa * r, p[:, 0] - (x0 + .0046 + row * .0057)) - .0019
            best = np.minimum(best, d)
        return np.where(r > .1630, best, 1.0)

    # the bell is bolted to the disc face and runs out to the spindle shoulder
    bell = revolve(fillet_poly([(x1 + .0004, .1120), (x1 + .0004, .0900), (.002, .0780), (.006, .0500)],
                               [0, .004, .006, 0], 4), 96)
    return m, bell


def build(which, hand=1):
    """All rotating parts of one corner as [(Mesh, material)]."""
    tread, wall = tyre(which)
    c = cover(which, hand)
    d, bell = disc(which)
    out = [(tread, "rubber_tread"), (wall, "rubber_wall"), (rim(which), "metal_dark"), (centre(which), "metal_dark"),
           (c["face"], "carbon_gloss"), (c["stripe"], "paint_accent"), (c["vent_floor"], "gap"),
           (c["vent_wall"], "carbon_gloss"), (c["well"], "metal_dark"),
           (d, "disc_carbon"), (bell, "metal_titanium")]
    return out + hub(which, hand)
