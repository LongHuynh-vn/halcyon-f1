"""Rear wing, endplates, pylons, beam wing, crash structure, exhaust and lights."""
import numpy as np

from kit.curves import Fn, natural_spline, unit
from kit.forms import wing, prism, fillet_poly, revolve, rbox, tube, cylinder, _spline_by_param, bolt
from kit.mesh import both_sides, grid, merge

X_CUT = .484                # flap tip / fixed tip joint

main_fn = Fn([(0, 3.764, .796, 3.994, .836), (.12, 3.763, .798, 3.995, .837), (.26, 3.760, .812, 3.997, .839),
              (.38, 3.757, .828, 3.999, .841), (.47, 3.755, .838, 4.000, .843), (.52, 3.755, .840, 4.000, .843)],
             sigma=.03)


def main_plane(n=61):
    x = np.linspace(-X_CUT, X_CUT, n)
    q = main_fn(np.abs(x))
    LE = np.stack([x, q[:, 0], q[:, 1]], 1)
    TE = np.stack([x, q[:, 2], q[:, 3]], 1)
    a = np.abs(x) / X_CUT
    th = np.interp(a, [0, .5, .85, 1], [.036, .033, .025, .020])
    cam = np.interp(a, [0, .5, 1], [-.130, -.128, -.130])
    return wing(LE, TE, th, cam, n=34, te=.06, up=(0, 0, 1), camber_pos=.42)


def flap(n=41):
    x = np.linspace(-X_CUT + .003, X_CUT - .003, n)
    O = np.zeros_like(x)
    LE = np.stack([x, O + 3.988, O + .8545], 1)
    TE = np.stack([x, O + 4.148, O + .9480], 1)
    return wing(LE, TE, .0165, -.085, n=28, te=.10, up=(0, 0, 1), camber_pos=.45)


# fixed tips: the wing section turns through a large radius into the endplate
TIP_LE = np.array([(X_CUT + .0012, 3.755, .8400), (.515, 3.755, .8405), (.548, 3.756, .8370), (.578, 3.760, .8210),
                   (.5965, 3.768, .7920), (.5985, 3.780, .7550), (.5870, 3.797, .7050), (.5620, 3.817, .6450),
                   (.5280, 3.838, .5750), (.4960, 3.856, .5050), (.4730, 3.870, .4350), (.4620, 3.880, .3800)])
TIP_TE = np.array([(X_CUT + .0012, 4.148, .9480), (.515, 4.150, .9480), (.550, 4.158, .9420), (.583, 4.176, .9210),
                   (.6030, 4.200, .8850), (.6080, 4.226, .8380), (.5990, 4.250, .7750), (.5730, 4.267, .6980),
                   (.5370, 4.276, .6120), (.5030, 4.278, .5300), (.4790, 4.272, .4600), (.4690, 4.260, .4150)])
TIP_TH = np.array([.0215, .0200, .0170, .0145, .0125, .0115, .0108, .0104, .0100, .0100, .0098, .0092])
TIP_CAM = np.array([-.150, -.146, -.126, -.086, -.044, -.016, 0, .008, .010, .008, .004, 0])
# mean line of main plane and flap together, so the fixed tip continues both
_tc = Fn([(0, 0), (.06, .42), (.16, .86), (.27, 1.0), (.42, 1.03), (.58, 1.0), (.72, .76), (.86, .38), (1, 0)],
         sigma=.03, step=.004, fair=True)
tip_camber = lambda x: _tc(x) - (_tc(0.0) * (1 - x) + _tc(1.0) * x)


def tips():
    mid = .5 * (TIP_LE + TIP_TE)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(mid, axis=0), axis=1))])
    st = np.hstack([TIP_LE, TIP_TE, TIP_TH[:, None], TIP_CAM[:, None]])
    f = _spline_by_param(s, st, np.linspace(0, s[-1], 84))
    # the upper surface of the wing rolls over to become the outer face of the endplate
    k = np.linspace(0, 1, len(f))[:, None]
    up = unit(np.array([0, 0, 1.0]) * np.clip(1 - 2.6 * k, 0, 1) + np.array([1.0, 0, 0]) * np.clip(2.6 * k, 0, 1))
    w = wing(f[:, :3], f[:, 3:6], f[:, 6], f[:, 7], n=44, te=.16, up=up, round_tips=(0, .004), camber_fn=tip_camber)
    return both_sides(w)


def endplate_lights():
    """Vertical LED strips let into the trailing edge of each endplate."""
    mid = .5 * (TIP_LE + TIP_TE)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(mid, axis=0), axis=1))])
    f = _spline_by_param(s, TIP_TE, np.linspace(s[4] + .01, s[8], 40))
    f = f + [0, .0012, 0]
    return both_sides(tube(f, .0036, 10, up=(0, 1, 0), ry=.0022, caps="round"))


SIDE = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)     # side-view (y, z) outlines to car axes


def pylons():
    """Swan necks: up from the gearbox, over the leading edge and down on to the main plane."""
    front = [(3.560, .440), (3.612, .540), (3.648, .650), (3.672, .745), (3.692, .808), (3.724, .851), (3.770, .869),
             (3.818, .863), (3.860, .839), (3.890, .808), (3.902, .796)]
    back = [(3.806, .793), (3.801, .810), (3.788, .825), (3.769, .830), (3.752, .820), (3.742, .790), (3.736, .740),
            (3.732, .660), (3.732, .560), (3.748, .440)]
    poly = np.vstack([natural_spline(np.array(front), 52), natural_spline(np.array(back), 52)])
    return both_sides(prism(poly, -.0045, .0045, bevel=.0040, seg=4).transform(SIDE, (.052, 0, 0)))


def spigots():
    """Pins across the joints between the wing elements and the fixed tips."""
    return both_sides(merge([cylinder((.468, 3.870, .808), (.502, 3.870, .808), .0050, 20, .001),
                             cylinder((.468, 4.034, .8640), (.496, 4.034, .8640), .0035, 20, .001)]))


def drs():
    """Actuator fairing that stands on the main plane, push rod and flap bracket."""
    # the base line ends inside the main plane, which is thin and rising at the back
    body = wing(np.array([[0, 3.820, .786], [0, 3.826, .838], [0, 3.837, .884], [0, 3.856, .902]]),
                np.array([[0, 3.955, .8145], [0, 3.964, .845], [0, 3.960, .884], [0, 3.932, .900]]),
                np.array([.034, .036, .034, .018]), 0, n=24, te=.1, up=(1, 0, 0), round_tips=(0, .004), spline=14)
    rod = cylinder((0, 3.945, .886), (0, 4.030, .905), .0042, 20, .001)
    lug = prism(fillet_poly(np.array([(3.992, .872), (4.045, .902), (4.036, .918), (4.018, .914)]), .004, 4, closed=True),
                -.004, .004, bevel=.001).transform(SIDE)
    pin = cylinder((-.010, 4.029, .9055), (.010, 4.029, .9055), .0034, 16, .0008)
    return body, merge([rod, pin]), lug


# --------------------------------------------------------------------------- #
def beam():
    lo = Fn([(0, 3.900, .428, 4.022, .452), (.06, 3.900, .428, 4.022, .452), (.18, 3.898, .414, 4.024, .443),
             (.32, 3.892, .394, 4.024, .428), (.43, 3.888, .386, 4.022, .420), (.47, 3.888, .386, 4.022, .420)], sigma=.04)
    hi = Fn([(0, 4.008, .466, 4.118, .512), (.06, 4.008, .466, 4.118, .512), (.18, 4.010, .457, 4.126, .505),
             (.32, 4.010, .442, 4.132, .493), (.43, 4.008, .434, 4.132, .486), (.47, 4.008, .434, 4.132, .486)], sigma=.04)
    out = []
    # the outer ends run into the endplates
    for fn, th, x1 in ((lo, .014, .4675), (hi, .012, .4735)):
        x = np.linspace(.046, x1, 44)
        q = fn(x)
        out.append(wing(np.stack([x, q[:, 0], q[:, 1]], 1), np.stack([x, q[:, 2], q[:, 3]], 1), th, -.075,
                        n=26, te=.09, up=(0, 0, 1)))
    return both_sides(merge(out))


def beam_brackets():
    """Upright plates that carry both beam wings on the crash structure."""
    poly = np.array([(3.912, .398), (4.104, .378), (4.116, .500), (4.088, .502), (4.024, .470), (4.004, .443),
                     (3.930, .434)])
    m = prism(fillet_poly(poly, [0, 0, .006, .012, .02, .012, .010], 5, closed=True), -.0030, .0030, bevel=.0010, seg=2)
    return both_sides(m.transform(SIDE, (.0485, 0, 0)))


def superloop(y, hw, z0, z1, n=56, p=3.2):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    e = 2 / p
    X = np.sign(np.cos(a)) * np.abs(np.cos(a)) ** e
    Z = np.sign(np.sin(a)) * np.abs(np.sin(a)) ** e
    P = np.zeros((len(y), n, 3))
    P[..., 0] = np.asarray(hw)[:, None] * X
    P[..., 1] = np.asarray(y)[:, None]
    P[..., 2] = (.5 * (np.asarray(z0) + z1))[:, None] + (.5 * (np.asarray(z1) - z0))[:, None] * Z
    return P


t_w = Fn([(3.30, .150), (3.50, .132), (3.70, .100), (3.85, .074), (4.05, .058), (4.27, .052)], sigma=.04)
t_lo = Fn([(3.30, .150), (3.50, .165), (3.70, .200), (3.90, .238), (4.10, .258), (4.27, .266)], sigma=.04)
t_hi = Fn([(3.30, .470), (3.50, .466), (3.70, .450), (3.90, .428), (4.10, .416), (4.27, .414)], sigma=.04)


def tail():
    """Gearbox fairing tapering into the rear impact structure."""
    y = np.linspace(3.30, 4.268, 90)
    P = superloop(y, t_w(y), t_lo(y), t_hi(y))
    m = grid(P, closed_v=True).clean()
    c = m.centroids()
    s = np.einsum("ij,ij->", m._fn_mixed(), np.stack([c[:, 0], 0 * c[:, 0], c[:, 2] - .33], 1))
    return m if s > 0 else m.flip()


def rain_light():
    y0 = 4.262
    house = rbox((.104, .030, .150), .006, 3).translate(0, y0 + .015, .340)
    face = rbox((.092, .004, .138), .0015, 2).translate(0, y0 + .0305, .340)
    lens = []
    rings = []
    for i in range(3):
        for j in range(5):
            x, z = (i - 1) * .0288, .340 + (j - 2) * .0262
            a = np.linspace(0, np.pi / 2, 7)
            dome = np.stack([.0042 * np.sin(a), .0098 * np.cos(a)], 1)
            d = revolve(dome, 28, "y")
            d = d if d._fn_mixed()[:, 1].sum() > 0 else d.flip()
            lens.append(d.translate(x, y0 + .0325, z))
            ring = revolve(np.array([(0, .0119), (.0014, .0119), (.0014, .0099), (0, .0099)]), 28, "y")
            ring = ring if ring._fn_mixed()[:, 1].sum() > 0 else ring.flip()
            rings.append(ring.translate(x, y0 + .0325, z))
    return house, face, merge(lens), merge(rings)


def exhaust():
    path = natural_spline(np.array([(0, 3.42, .488), (0, 3.62, .500), (0, 3.80, .512), (0, 3.985, .527)]), 40)
    o = tube(path, .0560, 64, up=(0, 0, 1), caps=None)
    i = tube(path, .0545, 64, up=(0, 0, 1), caps=None).flip()
    t = unit(path[-1] - path[-2])
    a = np.linspace(0, 2 * np.pi, 65)
    side, upv = np.array([1.0, 0, 0]), np.cross([1.0, 0, 0], t) * -1
    ring = []
    for r, dy in ((.0560, 0), (.0563, .0012), (.0552, .0020), (.0545, .0012), (.0545, 0)):
        ring.append(path[-1] + t * dy + r * (np.cos(a)[:, None] * side + np.sin(a)[:, None] * upv))
    lip = grid(np.array(ring))
    lip = lip if (lip._fn_mixed() @ t).sum() > 0 else lip.flip()
    bead = tube(np.array([path[26], path[27]]), .0578, 64, caps="flat")
    back = cylinder(path[27], path[28], .054, 40)
    return merge([o, lip, bead]), i, back


def mount():
    """Machined cross-member that carries the pylons over the gearbox."""
    parts = [rbox((.150, .040, .020), .004, 3).translate(0, 3.665, .452)]
    for s in (-1, 1):
        parts.append(rbox((.026, .075, .030), .004, 3).translate(s * .052, 3.655, .452))
        for dy in (-.022, .022):
            parts.append(bolt((s * .0655, 3.655 + dy, .452), (s, 0, 0), .0055, .004))
    return merge(parts)


def build(links=()):
    from parts.chassis import collars
    body, rod, lug = drs()
    house, face, lens, rings = rain_light()
    ex_o, ex_i, ex_b = exhaust()
    box, seals = collars(tail(), links)
    return [(main_plane(), "carbon_gloss"), (flap(), "paint_secondary"), (tips(), "paint_primary"),
            (endplate_lights(), "light_red"), (pylons(), "carbon_gloss"),
            (spigots(), "metal_titanium"), (body, "carbon_gloss"), (rod, "metal_machined"), (lug, "metal_machined"),
            (beam(), "carbon_gloss"), (beam_brackets(), "carbon_satin"), (box, "carbon_satin"), (seals, "plastic_black"),
            (house, "carbon_satin"), (face, "plastic_gloss"), (lens, "light_red"), (rings, "metal_dark"),
            (ex_o, "metal_exhaust"), (ex_i, "metal_dark"), (ex_b, "gap"), (mount(), "metal_anodised")]
