"""Four-element front wing whose main plane rolls up into the endplates."""
import numpy as np

from kit.curves import Fn, natural_spline, unit
from kit.forms import wing, rbox, tube, bolt
from kit.mesh import both_sides, merge

# Each element: x -> (leading edge y, z, trailing edge y, z) -------------- #
E1 = Fn([(0.00, -1.302, .176, -1.052, .208), (0.10, -1.288, .175, -1.042, .208), (0.25, -1.240, .168, -1.004, .206),
         (0.45, -1.162, .158, -0.926, .203), (0.65, -1.080, .152, -0.846, .198), (0.80, -1.018, .151, -0.780, .188),
         (0.88, -0.984, .152, -0.718, .174)], sigma=.045)
E2 = Fn([(0.08, -1.058, .222, -0.934, .246), (0.25, -1.018, .219, -0.880, .255), (0.45, -0.940, .216, -0.798, .258),
         (0.65, -0.860, .211, -0.720, .250), (0.80, -0.794, .201, -0.662, .229), (0.90, -0.738, .187, -0.618, .201),
         (0.95, -0.712, .180, -0.602, .189)], sigma=.04)
E3 = Fn([(0.08, -0.946, .260, -0.834, .285), (0.25, -0.893, .268, -0.774, .300), (0.45, -0.811, .271, -0.692, .306),
         (0.65, -0.733, .263, -0.618, .295), (0.80, -0.674, .242, -0.570, .264), (0.90, -0.630, .214, -0.541, .224),
         (0.95, -0.614, .201, -0.532, .207)], sigma=.04)
E4 = Fn([(0.08, -0.846, .299, -0.752, .322), (0.25, -0.787, .313, -0.684, .344), (0.45, -0.705, .319, -0.602, .351),
         (0.65, -0.630, .308, -0.534, .338), (0.80, -0.581, .277, -0.500, .300), (0.90, -0.552, .237, -0.489, .247),
         (0.95, -0.543, .218, -0.486, .224)], sigma=.04)

# the path turns up through the corner and becomes the endplate
EP_LE = np.array([(.915, -.970, .1550), (.938, -.962, .1640), (.9515, -.950, .1840), (.9560, -.934, .2150),
                  (.9575, -.900, .2750), (.9560, -.850, .3500), (.9520, -.790, .4250), (.9470, -.728, .4820),
                  (.9455, -.700, .4985)])
EP_TE = np.array([(.915, -.640, .1560), (.940, -.552, .1500), (.9540, -.496, .1640), (.9590, -.480, .2000),
                  (.9605, -.477, .2700), (.9590, -.480, .3500), (.9545, -.484, .4250), (.9490, -.489, .4900),
                  (.9470, -.492, .5100)])


def flap(fn, x0=.085, x1=.947, n=74, thick=(.0125, .0105), camber=-.075):
    u = np.linspace(0, 1, n)
    x = x0 + (x1 - x0) * u
    q = fn(x)
    LE = np.stack([x, q[:, 0], q[:, 1]], 1)
    TE = np.stack([x, q[:, 2], q[:, 3]], 1)
    th = np.interp(x, [x0, .7, .9, x1], [thick[0], thick[0], thick[1], .006])
    cam = camber * np.interp(x, [x0, .75, x1], [1, 1, .35])
    return wing(LE, TE, th, cam, n=26, te=.10, up=(0, 0, 1), camber_pos=.50)


def main_plane():
    x = np.linspace(0, .88, 44)
    q = E1(x)
    LE = np.vstack([np.stack([x, q[:, 0], q[:, 1]], 1), EP_LE])
    TE = np.vstack([np.stack([x, q[:, 2], q[:, 3]], 1), EP_TE])
    th = np.concatenate([np.interp(x, [0, .25, .7, .88], [.027, .024, .018, .0135]),
                         [.0125, .0115, .0108, .0102, .0100, .0100, .0100, .0098, .0094]])
    cam = np.concatenate([np.interp(x, [0, .2, .75, .88], [-.050, -.060, -.052, -.034]),
                          [-.022, -.010, -.004, 0, .004, .006, .004, 0, 0]])
    # refine the corner with a spline before mirroring
    k = 30
    from kit.forms import _spline_by_param
    mid = .5 * (LE + TE)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(mid, axis=0), axis=1))])
    st = np.hstack([LE, TE, th[:, None], cam[:, None]])
    i = len(x) - 6
    sq = np.concatenate([s[:i], np.linspace(s[i], s[-1], 72)])
    f = _spline_by_param(s, st, sq)
    full = np.vstack([f[::-1] * [-1, 1, 1, -1, 1, 1, 1, 1], f[1:]])
    return wing(full[:, :3], full[:, 3:6], full[:, 6], full[:, 7], n=34, te=.07, up=None or _up(full),
                round_tips=(.0042, .0042), camber_pos=.42)


def _up(full):
    """Reference normals: up along the span, inboard on the endplates."""
    x = full[:, 0]
    z = full[:, 2]
    k = np.clip((z - .16) / .06, 0, 1) * (np.abs(x) > .9)
    v = np.stack([-np.sign(x) * k, np.zeros_like(x), 1 - k], 1)
    return unit(v)


def dive_plane():
    """Curved canard on the outer face of the endplate."""
    y = np.linspace(-.905, -.500, 40)
    s = (y - y[0]) / (y[-1] - y[0])
    z = .232 + .018 * s + .088 * s ** 2.1
    span = .038 * np.sqrt(np.clip(1 - (1 - np.clip(s / .42, 0, 1)) ** 2, 0, 1)) + .002
    LE = np.stack([np.full_like(y, .955), y, z], 1)
    TE = np.stack([.955 + span, y, z + .010 * s], 1)
    return wing(LE, TE, .0055, .10, profile="plate", le_len=.08, n=20, up=(0, 0, 1), round_tips=(.002, .002))


def separators(elements):
    """Machined slot-gap brackets: a strap bolted to the skins either side of each slot.

    Feet are found by casting on to the finished elements, so every bracket
    really touches both wings.
    """
    from kit.lettering import Surface
    srf = [Surface(m) for m in elements]
    straps, feet = [], []
    pairs = ((0, E1, 1, E2, (.27, .52, .77)), (1, E2, 2, E3, (.29, .54, .79)), (2, E3, 3, E4, (.31, .56, .80)))
    for ia, a, ib, b, xs in pairs:
        for x in xs:
            qa, qb = a(np.array([x]))[0], b(np.array([x]))[0]
            ya = qa[2] - .030
            yb = qb[0] + .046
            pa, na = srf[ia].cast((x, ya, qa[3] + .04), (0, 0, -1), .12)
            pb, nb = srf[ib].cast((x, yb, qb[3] + .04), (0, 0, -1), .14)
            if pa is None or pb is None:
                continue
            # low strap that just clears the leading edge of the rear element
            top = np.array([x, qb[0] + .002, max(qb[1] + .0092, pa[2] + .0060)])
            path = natural_spline(np.array([pa + na * .0022, pa + [0, .014, 0] + na * .0036, top,
                                            pb - [0, .020, 0] + nb * .0038, pb + nb * .0022]), 18)
            straps.append(tube(path, .0044, 12, up=(0, 0, 1), ry=.0016, caps="flat", power=3.5))
            for p, n, s in ((pa, na, -1), (pb, nb, 1)):
                R = np.stack([[1, 0, 0], unit(np.cross(n, [1, 0, 0])), n], 1)
                feet.append(rbox((.0120, .0190, .0026), .0011, 2).transform(R, p + n * .0009 + R[:, 1] * s * .0035))
                feet.append(bolt(p + n * .0020 + R[:, 1] * s * .0070, n, .0031, .0016))
    return merge(straps), merge(feet)


def build():
    els = [main_plane(), flap(E2), flap(E3), flap(E4, thick=(.011, .0095))]
    clips, pins = separators(els)
    return [(els[0], "carbon_gloss"),
            (both_sides(els[1]), "paint_primary"),
            (both_sides(els[2]), "paint_primary"),
            (both_sides(els[3]), "paint_secondary"),
            (both_sides(dive_plane()), "carbon_gloss"),
            (both_sides(clips), "metal_dark"), (both_sides(pins), "metal_machined")]
