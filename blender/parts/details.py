"""Mirrors, cameras, sensors and shark fin."""
import numpy as np

from kit.curves import Fn
from kit.forms import cylinder, disc_fan, fillet_poly, prism, revolve, wing
from kit.lettering import dice
from kit.mesh import both_sides, grid, merge
from parts import chassis


def mirror():
    """One mirror: lofted shell with a recessed glass, on two stays."""
    c = np.array([.562, 1.262, .716])
    W, H, D = .0825, .0330, .094
    a = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    e = .40
    X = np.sign(np.cos(a)) * np.abs(np.cos(a)) ** e
    Z = np.sign(np.sin(a)) * np.abs(np.sin(a)) ** e
    u = np.linspace(0, np.pi / 2, 24)
    rows = []
    yaw = .30
    for q in u:
        # the plan reaches full width early and the height builds slowly, so the
        # housing reads as a thick aerofoil rather than an egg
        kw = np.maximum(np.sin(q) ** .36, 1e-3) * (.94 + .06 * np.sin(q))
        kh = np.maximum(np.sin(q) ** .82, 1e-3)
        y = -D * np.cos(q)
        rows.append(np.stack([W * kw * X, np.full(72, y) + 0 * X,
                              H * kh * (Z * (1 - .12 * X) + .10 * (1 - kh))], 1))
    rows.append(rows[-1] + [0, .006, 0])
    shell_rows = len(rows)
    rim = .0035
    for s in (1 - .3 * rim / H, 1 - rim / H):
        rows.append(np.stack([(W - (1 - s) * H) * X, np.full(72, .0078), H * s * Z * (1 - .12 * X)], 1))
    inner = rows[-1]
    rows.append(inner - [0, .0075, 0])
    R = np.array([[1, 0, 0], [yaw, 1, 0], [0, 0, 1.0]])     # rear face angled towards the driver
    P = np.array(rows) @ R.T + c
    body = grid(P[:shell_rows], closed_v=True).clean()
    ce = body.v.mean(0)
    if np.einsum("ij,ij->", body._fn_mixed(), body.centroids() - ce) < 0:
        body = body.flip()
    lip = grid(P[shell_rows - 1:], closed_v=True)
    lip = lip if lip._fn_mixed()[:, 1].sum() > 0 else lip.flip()
    glass = disc_fan(P[-1])
    glass = glass if glass._fn_mixed()[:, 1].sum() > 0 else glass.flip()
    # inboard stay to the cockpit side and a lower strut to the sidepod, both
    # flaring into feet that sit behind the panel they are bonded to
    z = chassis.shoulder_z(1.22) - .026
    LE = np.array([[.236, 1.154, z - .003], [.268, 1.163, z], [.340, 1.172, z + .004], [.430, 1.184, z + .020],
                   [.495, 1.196, z + .038]])
    TE = LE + np.array([[0, .104, .004], [0, .090, .004], [0, .074, .004], [0, .064, .004], [0, .058, .004]])
    stay = wing(LE, TE, np.array([.0180, .0138, .0105, .0105, .0105]), 0, n=20, te=.15, up=(0, 0, 1), spline=34)
    LE2 = np.array([[.6145, 1.386, .584], [.6110, 1.358, .606], [.608, 1.318, .634], [.600, 1.262, .672],
                    [.596, 1.232, .694]])
    TE2 = LE2 + np.array([[0, .064, .002], [0, .054, .005], [0, .046, .010], [0, .040, .012], [0, .038, .010]])
    strut = wing(LE2, TE2, np.array([.0130, .0090, .0070, .0070, .0070]), 0, n=18, te=.2, up=(1, 0, 0), spline=28)
    return merge([body, lip]), glass, merge([stay, strut])


def t_camera():
    """On-board camera bar above the airbox."""
    x = np.linspace(-.116, .116, 41)
    u = x / .116
    k = np.sqrt(np.clip(1 - np.abs(u) ** 7, .02, 1))
    c = np.stack([x, np.full(41, 2.048), np.full(41, 1.0865) - .004 * u ** 2], 1)
    ch = .082 * (.80 + .20 * k)
    LE, TE = c - np.array([0, 1, 0]) * (.48 * ch)[:, None], c + np.array([0, 1, 0]) * (.52 * ch)[:, None]
    bar = wing(LE, TE, .0300 * k, 0, n=26, te=.22, up=(0, 0, 1))
    LE = np.array([[0, 2.008, .992], [0, 2.014, 1.030], [0, 2.018, 1.082]])
    TE = np.array([[0, 2.104, .992], [0, 2.092, 1.030], [0, 2.084, 1.082]])
    mast = wing(LE, TE, np.array([.026, .020, .020]), 0, n=22, te=.15, up=(1, 0, 0), spline=14)
    lens, bez = [], []
    for s in (-1, 1):
        p = np.array([s * .084, 2.0120, 1.0845])
        bez.append(cylinder(p + [0, .010, 0], p - [0, .0020, 0], .0118, 32, .001))
        a = np.linspace(0, np.pi / 2, 7)
        d = revolve(np.stack([-.0034 * np.sin(a), .0090 * np.cos(a)], 1), 28, "y")
        d = d if d._fn_mixed()[:, 1].sum() < 0 else d.flip()
        lens.append(d.translate(p - [0, .0018, 0]))
    return merge([bar, mast]), merge(bez), merge(lens)


def pod(c, L, w, h, n=36):
    """Small streamlined housing with its nose at -Y."""
    s = np.linspace(0, 1, 26)
    k = np.sqrt(np.clip(s, 0, 1)) * np.clip(1 - s, 0, 1) ** .55
    k = np.maximum(k / k.max(), 1e-3)
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    P = np.zeros((26, n, 3))
    P[..., 0] = (w / 2 * k)[:, None] * np.cos(a)
    P[..., 1] = (L * (s - .4))[:, None]
    P[..., 2] = (h / 2 * k)[:, None] * np.sin(a)
    return grid(P + np.asarray(c, float), closed_v=True).clean().outward()


def nose_cameras():
    y = -.315
    hw = chassis.side_w(y)
    z = .432
    p = pod((hw + .040, y, z), .115, .042, .040)
    LE = np.array([[hw - .012, y - .034, z], [hw + .020, y - .032, z], [hw + .040, y - .030, z]])
    stay = wing(LE, LE + [0, .060, 0], .010, 0, n=16, te=.2, up=(0, 0, 1), spline=8)
    lens = cylinder((hw + .040, y - .044, z), (hw + .040, y - .0465, z), .0095, 28, .0008)
    return both_sides(merge([p, stay])), both_sides(lens)


def sensors():
    """Pitot mast, two telemetry aerials and the forward camera bump."""
    y = .060
    z = chassis.top_z([0.0], [y])[0]
    LE = np.array([[0, y - .028, z - .004], [0, y - .022, z + .045], [0, y - .018, z + .098]])
    TE = np.array([[0, y + .030, z - .004], [0, y + .020, z + .045], [0, y + .008, z + .098]])
    mast = wing(LE, TE, np.array([.0100, .0072, .0058]), 0, n=18, te=.15, up=(1, 0, 0), spline=14, round_tips=(0, .002))
    probe = cylinder((0, y - .006, z + .092), (0, y - .112, z + .094), .0026, 16, .0008)
    tip = cylinder((0, y - .112, z + .094), (0, y - .135, z + .0942), .0018, 14, .0006)
    aer = []
    for yy, h in ((.720, .115), (.800, .085)):
        zz = chassis.top_z([0.0], [yy])[0]
        aer.append(cylinder((0, yy, zz - .002), (0, yy, zz + .009), .0070, 20, .002))
        aer.append(cylinder((0, yy, zz + .008), (0, yy + .010, zz + h), .0012, 10))
    zc = chassis.top_z([0.0], [.660])[0]
    a = np.linspace(0, np.pi / 2, 9)
    dome = revolve(np.stack([zc - .003 + .020 * np.sin(a), .021 * np.cos(a) ** .8], 1), 40, "z")
    dome = dome if dome._fn_mixed()[:, 2].sum() > 0 else dome.flip()
    dome = dome.translate(0, .660, 0)
    return mast, merge([probe, tip]), merge(aer), dome


spine = Fn([(2.02, 1.0045), (2.25, 1.0035), (2.55, .973), (2.85, .902), (3.15, .797), (3.45, .688), (3.72, .604)], sigma=.05)


fin_top = Fn([(2.02, 1.002), (2.25, 1.0035), (2.45, 1.0045), (2.65, 1.000), (2.90, .970), (3.20, .912),
              (3.56, .838)], sigma=.06, fair=True)


def fin():
    """Shark fin that grows out of the engine-cover spine."""
    y = np.linspace(2.10, 3.515, 56)
    top = fin_top(y)
    base = spine(y) - .020
    up = np.column_stack([y, top])
    lo = np.column_stack([y, base])[::-1]
    poly = np.vstack([up, [(3.560, fin_top(3.56) - .004), (3.500, float(spine(3.50)) - .020)], lo[2:]])
    r = np.zeros(len(poly))
    r[len(up)] = .016
    m = prism(fillet_poly(poly, r, 6, closed=True), -.0033, .0033, bevel=.0029, seg=3)
    m = dice(m, .060)
    R = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)
    return m.transform(R)


def horn_cameras():
    p = pod((.1640, 2.105, .905), .150, .036, .034)
    LE = np.array([[.138, 2.075, .905], [.164, 2.078, .905]])
    stay = wing(LE, LE + [0, .070, 0], .010, 0, n=16, te=.2, up=(0, 0, 1), spline=6)
    lens = cylinder((.1640, 2.0470, .905), (.1640, 2.0440, .905), .0078, 24, .0006)
    return both_sides(merge([p, stay])), both_sides(lens)


def build():
    m, g, st = mirror()
    bar, bez, lens = t_camera()
    cam, cl = nose_cameras()
    horn, hl = horn_cameras()
    mast, probe, aer, dome = sensors()
    return [(both_sides(m), "paint_primary"), (both_sides(g), "mirror_glass"), (both_sides(st), "carbon_gloss"),
            (bar, "plastic_black"), (bez, "metal_dark"), (lens, "glass_dark"), (cam, "carbon_gloss"), (cl, "glass_dark"),
            (horn, "plastic_black"), (hl, "glass_dark"),
            (mast, "carbon_gloss"), (probe, "metal_machined"), (aer, "plastic_black"), (dome, "glass_dark")]
