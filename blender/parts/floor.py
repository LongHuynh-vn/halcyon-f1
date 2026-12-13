"""Floor, edge wing, fences, bib, plank and diffuser."""
import numpy as np

from kit.curves import Fn, bspline_eval, even_params, natural_spline, resample, smoothstep, tangents
from kit.forms import wing, fillet_poly, rbox, prism
from kit.mesh import Mesh, both_sides, grid, merge
from parts.spec import REF

TH = 0.010

# plan-view outline of the half floor: leading edge, flank, rear cut-out
OUTLINE = fillet_poly(np.array([
    (0.020, 0.655), (0.160, 0.672), (0.300, 0.712), (0.440, 0.776), (0.560, 0.848), (0.672, 0.948),
    (0.730, 1.065), (0.768, 1.180), (0.792, 1.300), (0.798, 1.440), (0.794, 1.560),
    (0.742, 1.640), (0.738, 2.000), (0.722, 2.350), (0.694, 2.700), (0.655, 3.020),
    (0.638, 3.215), (0.610, 3.262), (0.020, 3.262)]),
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, .05, .05, 0, 0, 0, 0, .03, .035, 0], seg=6)

z_edge = Fn([(.60, .352), (.80, .356), (.95, .348), (1.10, .300), (1.30, .214), (1.50, .146), (1.70, .110),
             (2.00, .094), (2.60, .088), (3.30, .090)], sigma=.07)
z_in = Fn([(.60, .366), (.80, .368), (1.00, .336), (1.30, .258), (1.60, .182), (1.90, .136), (2.20, .116),
           (2.80, .108), (3.30, .112)], sigma=.07)
x_edge = Fn([(.60, .10), (.75, .40), (.95, .672), (1.10, .745), (1.30, .792), (2.0, .76), (3.3, .64)], sigma=.05)


def z_top(x, y):
    """Upper surface of the floor."""
    u = np.clip(np.abs(x) / np.maximum(x_edge(y), .05), 0, 1)
    k = smoothstep(.45, 1.0, u)
    return z_in(y) * (1 - k) + z_edge(y) * k


def main_floor():
    o = resample(OUTLINE, 300)
    t = tangents(o)
    inward = np.stack([-t[:, 1], t[:, 0]], 1)
    c = np.array([0.3, 2.0])
    if ((c - o) * inward).sum() < 0:
        inward = -inward
    # rows: rounded rim, then across to an inner line hidden under the body
    r = TH / 2
    inner = np.stack([np.full(len(o), .06), np.clip(o[:, 1], .70, 3.22)], 1)
    rim = [(-a, r * (1 - np.cos(a)) , r * np.sin(a)) for a in np.linspace(0, np.pi / 2, 5)]

    def sheet(sign):
        rows = []
        for _, ins, dz in rim:
            p = o + inward * ins
            rows.append(np.column_stack([p, z_top(p[:, 0], p[:, 1]) - r + sign * dz]))
        base = o + inward * r
        for k in np.linspace(0, 1, 22)[1:] ** 1.35:
            p = base * (1 - k) + inner * k
            rows.append(np.column_stack([p, z_top(p[:, 0], p[:, 1]) - r + sign * r]))
        return rows

    up, dn = sheet(1), sheet(-1)
    m = grid(np.array(dn[::-1] + up[1:])).clean()
    top = m.centroids()
    if (m._fn_mixed()[:, 2] * np.where(top[:, 2] > z_top(top[:, 0], top[:, 1]) - r, 1, -1)).sum() < 0:
        m = m.flip()
    m.uv = m.v[:, [1, 0]].copy()
    return both_sides(m)


def edge_wing():
    """Slotted edge wing that fills the scallop along the floor flank."""
    y = np.linspace(1.665, 3.135, 60)
    x_in = np.interp(y, [1.66, 2.0, 2.35, 2.7, 3.02, 3.14], [.752, .750, .733, .705, .666, .652])
    x_out = np.interp(y, [1.66, 2.0, 2.35, 2.7, 3.02, 3.14], [.797, .800, .790, .762, .722, .700])
    z0 = z_edge(y)
    LE = np.stack([x_in, y, z0 + .002], 1)
    TE = np.stack([x_out, y, z0 + .020 + .004 * np.sin((y - 1.66) * 3)], 1)
    w = wing(LE, TE, .0065, camber=.06, profile="plate", le_len=.10, n=24, up=(0, 0, 1), round_tips=(.003, .003))
    parts = [w]
    # second, lower strake
    LE2 = np.stack([x_in + .012, y, z0 - .016], 1)[8:-6]
    TE2 = np.stack([x_out + .000, y, z0 - .008], 1)[8:-6]
    parts.append(wing(LE2, TE2, .0045, camber=.05, profile="plate", le_len=.1, n=22, up=(0, 0, 1),
                      round_tips=(.002, .002)))
    stays = []
    for yy in (1.80, 2.12, 2.46, 2.80, 3.06):
        xi = np.interp(yy, y, x_in)
        z = z_edge(yy)
        stays.append(rbox((.060, .0032, .022), .0012, 2).translate(xi + .010, yy, z + .003))
    return both_sides(merge(parts)), both_sides(merge(stays))


def fence(path, zb, zt, th=.006, lean=0.0):
    """Curved vertical vane following a plan-view path."""
    p = np.asarray(path, float)
    t = tangents(p)
    n = np.stack([t[:, 1], -t[:, 0]], 1)
    M = len(p)
    r = th / 2
    a = np.linspace(0, np.pi, 7)
    lo = [(r * np.cos(k), -r * np.sin(k)) for k in a]
    z = np.linspace(0, 1, 9)[1:-1]
    prof = [(r * np.cos(np.pi + k), 1, -r * np.sin(np.pi + k)) for k in a]
    rows = []
    for (u, dz) in lo:
        rows.append((u, zb + r + dz))
    for k in z:
        rows.append((-r, zb + (zt - zb) * k))
    for (u, _, dz) in prof:
        rows.append((u, zt - r + dz))
    for k in z[::-1]:
        rows.append((r, zb + (zt - zb) * k))
    P = np.zeros((M, len(rows), 3))
    for j, (u, zz) in enumerate(rows):
        lz = (zz - zb) / np.maximum(zt - zb, 1e-4)
        off = u + lean * lz
        P[:, j, :2] = p + n * np.broadcast_to(off, (M,))[:, None]
        P[:, j, 2] = zz
    body = grid(P, closed_v=True).clean()
    if body.volume() < 0:
        body = body.flip()
    caps = []
    for e, s in ((0, -1), (-1, 1)):
        loop = P[e]
        cpt = loop.mean(0)
        idx = np.arange(len(loop))
        m = Mesh(np.vstack([loop, cpt]), np.stack([idx, np.roll(idx, -1), np.full(len(idx), len(idx))], 1),
                 uv=np.vstack([loop, cpt])[:, 1:])
        d = np.append(t[e] * s, 0)
        caps.append(m.flip() if (m._fn_mixed() @ d).sum() < 0 else m)
    return merge([body] + caps)


def fences():
    """Four turning vanes a side under the raised leading edge."""
    out = []
    #      plan-view path                                                              z at nose, rear sweep-up
    specs = [
        ([(.170, .640), (.205, .740), (.270, .880), (.370, 1.050), (.500, 1.230), (.640, 1.400)], .092, .070),
        ([(.285, .615), (.325, .730), (.400, .880), (.505, 1.050), (.625, 1.220), (.742, 1.360)], .090, .085),
        ([(.400, .588), (.440, .710), (.515, .860), (.610, 1.020), (.705, 1.170), (.782, 1.290)], .088, .104),
        ([(.516, .552), (.560, .670), (.625, .830), (.698, .990), (.755, 1.140), (.788, 1.330)], .086, .112),
    ]
    for i, (pts, zb, rise) in enumerate(specs):
        p = natural_spline(np.array(pts), 84)
        s = np.linspace(0, 1, len(p))
        # forefoot curls up, trailing corner sweeps up into the floor edge
        low = zb + .070 * np.clip(1 - s / .16, 0, 1) ** 2.2 + rise * smoothstep(.30, 1.0, s) ** 1.3
        roof = z_top(p[:, 0], np.maximum(p[:, 1], .66)) - .006
        zt = low + (roof - low) * (.46 + .54 * np.sin(np.clip(s / .30, 0, 1) * np.pi / 2) ** 1.1)
        zt = np.maximum(zt, low + .016)
        out.append(fence(p, low, zt, th=.0075, lean=.012))
    return both_sides(merge(out))


def bib():
    """T-tray splitter and the keel that ties it to the chassis."""
    y = np.concatenate([.430 + .05 * (1 - np.cos(np.linspace(0, np.pi / 2, 12))), np.linspace(.49, 1.35, 60)])
    w = np.interp(y, [.43, .50, .80, 1.10, 1.35], [.070, .088, .140, .160, .20])
    k = np.sqrt(np.clip(1 - np.clip(1 - (y - .430) / .05, 0, 1) ** 2, 0, 1))
    zt = np.interp(y, [.43, .60, 1.0, 1.35], [.074, .078, .092, .10])
    zb = np.full_like(y, REF + .001)
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    ca, sa = np.cos(a), np.sin(a)
    e = .28
    X = np.sign(ca) * np.abs(ca) ** e
    Z = np.sign(sa) * np.abs(sa) ** e
    P = np.zeros((len(y), 48, 3))
    P[..., 0] = (w * (.35 + .65 * k))[:, None] * X
    P[..., 1] = y[:, None]
    P[..., 2] = (.5 * (zt + zb))[:, None] + (.5 * (zt - zb) * np.maximum(k, .02))[:, None] * Z
    tray = grid(P, closed_v=True).clean().outward()
    # keel
    y = np.linspace(.470, 1.35, 60)
    from parts.chassis import bottom_z
    s = (y - .47) / .88
    w = .010 + .150 * smoothstep(0, 1, s)
    z0, z1 = np.full_like(y, .070), bottom_z(y) + .012
    nose = np.sqrt(np.clip(1 - np.clip(1 - s / .06, 0, 1) ** 2, 0, 1))
    P = np.zeros((len(y), 48, 3))
    flare = 1 + .35 * (np.clip(Z, 0, 1)[None] ** 3) * (1 - s[:, None])
    P[..., 0] = (w * np.maximum(nose, .05))[:, None] * X * flare
    P[..., 1] = y[:, None]
    P[..., 2] = (.5 * (z0 + z1))[:, None] + (.5 * (z1 - z0))[:, None] * Z
    keel = grid(P, closed_v=True).clean().outward()
    return tray, keel


def plank():
    poly = np.array([(-.075, .430), (.075, .430), (.125, .69), (.125, 3.0), (-.125, 3.0), (-.125, .69)])
    return prism(fillet_poly(poly, [.02, .02, .3, 0, 0, .3], 5, closed=True), REF - .010, REF + .002, bevel=.003)


# --------------------------------------------------------------------------- #
d_roof = Fn([(2.92, .1125), (3.05, .118), (3.25, .150), (3.45, .200), (3.65, .252), (3.85, .302), (4.05, .350)], sigma=.05)
d_wall = Fn([(2.92, .520), (3.10, .512), (3.25, .496), (3.45, .462), (3.65, .425), (3.85, .395), (4.05, .378)], sigma=.05)
d_foot = Fn([(2.92, .104), (3.20, .102), (3.35, .088), (3.60, .078), (4.05, .082)], sigma=.05)


def diffuser_section(y, off=0.0):
    zr, xw, zf = d_roof(y) - off, d_wall(y) - off, d_foot(y)
    zf = np.minimum(zf, zr - .004)
    h = zr - zf
    k = np.clip(h / .20, .03, 1)
    pts = [(0 * y + .045, zr + .012 * k), (.45 * xw, zr + .010 * k), (xw - .30 * h - .03, zr + .004 * k),
           (xw - .10 * h - .010, zr - .04 * h), (xw + .010 * k, zr - .22 * h), (xw + .022 * k, zr - .50 * h),
           (xw + .030 * k, zr - .78 * h), (xw + .040 * k, zf)]
    return np.stack([np.stack([x, y, z], -1) for x, z in pts], axis=1)


def diffuser():
    y = np.linspace(2.93, 4.052, 84)
    C = diffuser_section(y)
    t = even_params(C[40:], 38, "clamp", "clamp", .2)
    outer = bspline_eval(C, t)
    inner = bspline_eval(diffuser_section(y, .006), t)
    # sweep the trailing edge of the side wall forwards towards the ground
    for P in (outer, inner):
        s = np.clip((y - 3.75) / .30, 0, 1)[:, None] ** 2
        low = np.clip((.28 - P[..., 2]) / .20, 0, 1) ** 1.3
        P[..., 1] -= .085 * s * low
    loop = np.concatenate([outer, inner[:, ::-1]], axis=1)
    m = grid(loop, closed_v=True).clean()
    if m.volume() < 0:
        m = m.flip()
    n = outer.shape[1]
    te = np.stack([outer[-1], inner[-1]], 0)
    cap = grid(te).facing((0, 1, 0))
    le = grid(np.stack([outer[0], inner[0]], 0)).facing((0, -1, 0))
    shell = merge([m, cap, le])
    # internal strakes
    strakes = []
    for x0, x1 in ((.150, .135), (.265, .245)):
        yy = np.linspace(3.35, 3.99, 40)
        xx = np.interp(yy, [3.35, 3.99], [x0, x1])
        strakes.append(fence(np.stack([xx, yy], 1), np.interp(yy, [3.35, 3.6, 3.99], [.085, .075, .120]),
                             d_roof(yy) + .002, th=.005))
    return both_sides(merge([shell] + strakes))


def build():
    e, stays = edge_wing()
    tray, keel = bib()
    return [(main_floor(), "carbon_floor"), (e, "carbon_gloss"), (stays, "metal_machined"),
            (fences(), "carbon_gloss"), (tray, "carbon_satin"), (keel, "carbon_satin"),
            (plank(), "plank"), (diffuser(), "carbon_floor")]
