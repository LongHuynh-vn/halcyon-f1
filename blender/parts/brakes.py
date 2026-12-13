"""Brake ducts: drum, backplate, cooling scoop, caliper and the wheel-wake deflector."""
import numpy as np

from kit.curves import Fn, smoothstep
from kit.forms import cylinder, fillet_poly, rbox, revolve, sd_box, sdf_mesh, shell, smax, tube, wing
from kit.mesh import Mesh, merge, split
from parts.spec import AXLE_Z, FRONT, REAR

DRUM_R = .2185


def backplate(axle):
    """Inboard face of the drum with a window around the upright."""
    x0 = .6560 if axle == "front" else .5570
    y0 = 0.0 if axle == "front" else REAR["y"]
    sgn = -1
    prof = fillet_poly([(.085, DRUM_R), (.004, DRUM_R), (.000, DRUM_R - .006), (-.004, .165), (-.003, .060)],
                       [0, .006, .010, .03, 0], 6)
    m = revolve(np.array(prof), 180)
    m = m.facing((-1, 0, 0))
    # orient the cylindrical part outwards as well
    th = []

    def window(p):
        y, z = p[:, 1], p[:, 2]
        dz = np.abs(z - .012) - .118
        return np.hypot(np.maximum(dz, 0), y * 1.0) - .056

    def arm(p):
        y, z = p[:, 1], p[:, 2]
        s = -1 if axle == "front" else 1
        # slot for the steering / toe link
        return np.hypot(np.maximum(np.abs(y - s * .085) - .035, 0), z + (.018 if axle == "front" else .025)) - .028

    f = lambda p: np.where(p[:, 0] < .02, np.minimum(window(p), arm(p)), 1.0)
    inside, rest = split(m, f)
    rim = _rim(inside, f)
    out = merge([rest, rim]).translate(x0, y0, AXLE_Z)
    return out


def _rim(inside, f, depth=.016):
    """Return edge around the window so the plate reads as a moulded part."""
    fv = np.abs(f(inside.v)) < 3e-5
    e = []
    for k in range(4):
        a = inside.f[:, k]
        b = np.where(inside.f[:, (k + 1) % 4] >= 0, inside.f[:, (k + 1) % 4], inside.f[:, 0])
        ok = (a >= 0) & (b >= 0) & (a != b)
        e.append(np.stack([a[ok], b[ok]], 1))
    e = np.vstack(e)
    e = e[fv[e[:, 0]] & fv[e[:, 1]]]
    _, idx, cnt = np.unique(np.sort(e, 1), axis=0, return_index=True, return_counts=True)
    e = e[idx[cnt == 1]]
    a, b = inside.v[e[:, 0]], inside.v[e[:, 1]]
    q = np.stack([a, b, b + [depth, 0, 0], a + [depth, 0, 0]], 1).reshape(-1, 3)
    return Mesh(q, np.arange(len(q)).reshape(-1, 4), uv=q[:, 1:])


def scoop(axle):
    """Forward-facing cooling scoop blended into the backplate."""
    front = axle == "front"
    x0 = .6560 if front else .5570
    y0 = 0.0 if front else REAR["y"]
    depth = .070 if front else .052
    c = np.array([x0 - depth * .36, y0 - .125, AXLE_Z + (.106 if front else .085)])
    half = np.array([depth * .62, .075, .078 if front else .080])

    def ang(p):
        # round the outer edge so the scoop stays inside the drum diameter
        r = np.hypot(p[:, 1] - y0, p[:, 2] - AXLE_Z)
        return r - (DRUM_R - .012)

    def f(p):
        q = p.copy()
        # taper the body towards the plate as it runs rearwards
        k = np.clip((q[:, 1] - (c[1] - half[1])) / (2 * half[1]), 0, 1.4)
        shift = depth * .95 * smoothstep(.25, 1.25, k)
        q[:, 0] -= shift
        d = sd_box(q, c, half, .026)
        d = smax(d, ang(p), .016)
        mouth = sd_box(q, c + [0, -half[1], 0], half * [.74, .62, .80] + [0, 0, 0], .018)
        d = smax(d, -mouth, .006)
        return d

    lo, hi = c - half - [.02, .03, .03], c + half + [depth, .07, .03]
    m = sdf_mesh(f, lo, hi, .0036)
    # keep only what stands proud of the plate, and line the throat in black
    _, keep = split(m, lambda p: (x0 + .010) - p[:, 0])

    def throat(p):
        q = p.copy()
        k = np.clip((q[:, 1] - (c[1] - half[1])) / (2 * half[1]), 0, 1.4)
        q[:, 0] -= depth * .95 * smoothstep(.25, 1.25, k)
        d = sd_box(q, c + [0, -half[1], 0], half * [.74, .62, .80], .018)
        return np.maximum(d - .0045, (c[1] - half[1] + .015) - p[:, 1])

    dark, keep = split(keep, throat)
    return keep, dark


def caliper(axle):
    """Six-piston caliper peeking out behind the upright."""
    x0 = .6560 if axle == "front" else .5570
    y0 = 0.0 if axle == "front" else REAR["y"]
    s = 1 if axle == "front" else -1
    c = np.array([(FRONT if axle == "front" else REAR)["disc"], y0 + s * .128, AXLE_Z - .005])

    def f(p):
        r = np.hypot(p[:, 1] - y0, p[:, 2] - AXLE_Z)
        a = np.arctan2(p[:, 2] - AXLE_Z, s * (p[:, 1] - y0))
        d = np.maximum(np.abs(r - .140) - .034, (np.abs(a) - .62) * r)
        d = smax(d, np.abs(p[:, 0] - c[0]) - .046, .008)
        slot = np.maximum(np.abs(p[:, 0] - c[0]) - .020, r - .170)
        return smax(d, -slot, .004) - .002

    m = sdf_mesh(f, c - [.07, .12, .13], c + [.07, .12, .13], .0050)
    pistons = []
    for k in (-.40, 0, .40):
        p = np.array([c[0] - .0485, y0 + s * .140 * np.cos(k), AXLE_Z + .140 * np.sin(k)])
        pistons.append(cylinder(p + [.004, 0, 0], p - [.0035, 0, 0], .0165, 32, .0015))
    return m, merge(pistons)


def bracket(axle):
    """Radial mounts between the upright and the inboard half of the caliper."""
    spec = FRONT if axle == "front" else REAR
    s = 1 if axle == "front" else -1
    return merge([rbox((.020, .072, .018), .0035, 3).translate(spec["disc"] - .033, spec["y"] + s * .070, AXLE_Z + dz)
                  for dz in (-.050, .050)])


def deflector():
    """Front wheel-wake deflector: a thin vane that climbs the inboard sidewall
    and rolls over the top of the tyre."""
    th = np.radians(np.linspace(-38, 112, 96))
    s = np.linspace(0, 1, 34)
    r_out = Fn([(-38, .318), (-20, .342), (0, .356), (30, .364), (60, .374), (90, .381), (112, .382)], sigma=9, step=.5)
    roll = Fn([(-38, 0), (5, .0), (35, .22), (60, .75), (85, 1.0), (112, 1.0)], sigma=9, step=.5)
    r_in = Fn([(-38, .245), (-15, .214), (20, .205), (80, .205), (112, .212)], sigma=9, step=.5)
    P = np.zeros((len(th), len(s), 3))
    deg = np.degrees(th)
    for j, u in enumerate(s):
        ro, ri, rl = r_out(deg), r_in(deg), roll(deg)
        # arc over the shoulder for the last third of the width
        k = np.clip((u - .58) / .42, 0, 1)
        flat = ri + (ro - .030 * rl - ri) * np.clip(u / .58, 0, 1)
        a = k * (np.pi / 2)
        rr = flat + rl * .030 * np.sin(a) + (1 - rl) * .0 * k
        xx = .628 + .004 * np.clip(u / .58, 0, 1) + rl * (.034 * (1 - np.cos(a)) + .060 * k ** 2)
        rr = rr + (1 - rl) * 0
        P[:, j, 0] = xx + (deg < 20) * 0
        P[:, j, 1] = -rr * np.cos(th)
        P[:, j, 2] = rr * np.sin(th) + AXLE_Z
    m = shell(P, .0046)
    # two slim stays to the drum
    stays = []
    for d in (8, 62):
        a = np.radians(d)
        p0 = np.array([.630, -.232 * np.cos(a), .232 * np.sin(a) + AXLE_Z])
        p1 = np.array([.662, -.205 * np.cos(a), .205 * np.sin(a) + AXLE_Z])
        stays.append(tube(np.array([p0, .5 * (p0 + p1), p1]), .006, 16, up=(0, -np.sin(a), np.cos(a)), ry=.012))
    return m, merge(stays)


def rear_lip():
    """Small winglet cascade on the inboard face of the rear drum."""
    parts = []
    for i, (z, r0) in enumerate(((.520, .050), (.470, .060), (.420, .064))):
        y = np.linspace(3.385, 3.545, 14)
        x = .552 - .050 * np.sin(np.linspace(.15, 1, 14) * np.pi / 2) ** .8
        LE = np.stack([np.linspace(.552, .500 - .006 * i, 12), np.linspace(3.400, 3.440, 12), np.full(12, z)], 1)
        TE = LE + np.stack([np.zeros(12), np.linspace(.130, .085, 12), np.full(12, .030)], 1)
        parts.append(wing(LE, TE, .0052, -.07, n=18, te=.2, up=(0, 0, 1), round_tips=(0, .003)))
    # swept end fence that ties the three elements together
    LE = np.array([[.496, 3.462, .408], [.494, 3.436, .428], [.493, 3.428, .470], [.494, 3.440, .520], [.497, 3.472, .548]])
    TE = np.array([[.496, 3.520, .412], [.494, 3.542, .440], [.493, 3.548, .488], [.494, 3.540, .532], [.497, 3.512, .552]])
    parts.append(wing(LE, TE, .0048, 0, profile="plate", le_len=.05, n=20, up=(1, 0, 0), round_tips=(.002, .002), spline=20))
    return merge(parts)


def build(axle):
    s, dark = scoop(axle)
    cal, pist = caliper(axle)
    out = [(backplate(axle), "carbon_satin"), (s, "carbon_gloss"), (dark, "gap"),
           (cal, "metal_dark"), (pist, "metal_anodised"), (bracket(axle), "metal_machined")]
    if axle == "front":
        d, st = deflector()
        out += [(d, "carbon_gloss"), (st, "carbon_gloss")]
    else:
        out += [(rear_lip(), "carbon_gloss")]
    return out
