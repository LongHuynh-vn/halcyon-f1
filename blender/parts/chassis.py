"""Nose and monocoque: one continuous surface from the nose tip to the fuel cell."""
import numpy as np

from kit.curves import Fn, bspline_eval, even_params, unit
from kit.forms import bolt
from kit.mesh import cut_groove, grid, merge, refine, split
from parts.spec import Y_COCKPIT, Y_NOSE

# Design lines, all as functions of Y -------------------------------------- #
shoulder_z = Fn([(-1.215, 0.222), (-1.15, 0.246), (-1.00, 0.298), (-0.80, 0.363), (-0.60, 0.423),
                 (-0.40, 0.479), (-0.20, 0.529), (0.00, 0.572), (0.20, 0.607), (0.40, 0.634),
                 (0.60, 0.653), (0.80, 0.666), (1.00, 0.673), (1.25, 0.679), (1.45, 0.688),
                 (1.60, 0.710), (1.74, 0.742), (1.86, 0.752), (1.96, 0.728), (2.06, 0.672), (2.15, 0.62)],
                sigma=0.05)
crown = Fn([(-1.2, 0.006), (-0.9, 0.013), (-0.2, 0.017), (0.5, 0.017), (0.95, 0.012), (1.3, 0.008),
            (1.80, 0.004), (1.95, 0.05), (2.10, 0.14)], sigma=0.05)
shoulder_w = Fn([(-1.215, 0.078), (-1.10, 0.092), (-1.00, 0.100), (-0.80, 0.110), (-0.50, 0.122),
                 (-0.10, 0.138), (0.20, 0.155), (0.50, 0.179), (0.80, 0.207), (1.00, 0.228),
                 (1.20, 0.251), (1.50, 0.279), (1.80, 0.291), (2.10, 0.270)], sigma=0.06)
side_w = Fn([(-1.215, 0.088), (-1.10, 0.104), (-1.00, 0.113), (-0.80, 0.124), (-0.50, 0.138),
             (-0.10, 0.156), (0.20, 0.174), (0.50, 0.202), (0.80, 0.237), (1.00, 0.262),
             (1.20, 0.285), (1.50, 0.307), (1.80, 0.314), (2.10, 0.300)], sigma=0.06)
bottom_w = Fn([(-1.215, 0.062), (-1.00, 0.088), (-0.60, 0.105), (-0.10, 0.118), (0.30, 0.122),
               (0.65, 0.120), (0.95, 0.142), (1.15, 0.185), (1.35, 0.240), (1.60, 0.262),
               (2.10, 0.255)], sigma=0.06)
bottom_z = Fn([(-1.215, 0.196), (-1.10, 0.186), (-1.00, 0.188), (-0.80, 0.202), (-0.50, 0.228),
               (-0.10, 0.258), (0.20, 0.263), (0.50, 0.254), (0.80, 0.236), (1.00, 0.222),
               (1.30, 0.200), (1.60, 0.180), (2.10, 0.160)], sigma=0.06)
shoulder_r = Fn([(-1.2, 0.030), (-0.9, 0.024), (-0.4, 0.018), (0.1, 0.014), (0.8, 0.013),
                 (1.3, 0.015), (1.7, 0.024), (2.1, 0.04)], sigma=0.08)
belly_r = Fn([(-1.2, 0.030), (-0.6, 0.034), (0.3, 0.036), (1.0, 0.045), (2.1, 0.05)], sigma=0.08)

TIP = 0.075                 # length of the rounded nose cap


def control(y):
    """Half-section control polygon at stations y: (M, 12, 3)."""
    y = np.asarray(y, float)
    zs, cr = shoulder_z(y), crown(y)
    ws, wm, wb = shoulder_w(y), side_w(y), bottom_w(y)
    zb, r, rb = bottom_z(y), shoulder_r(y), belly_r(y)
    h = zs - zb
    zm = zb + 0.50 * h
    O = np.zeros_like(y)
    pts = [(O, zs + cr), (0.34 * ws, zs + 0.97 * cr), (0.70 * ws, zs + 0.56 * cr),
           (ws - r, zs + 0.10 * cr), (ws, zs - 0.12 * r), (ws + 0.10 * (wm - ws) + 0.1 * r, zs - 1.15 * r),
           (wm - 0.18 * (wm - ws), zm + 0.20 * h), (wm, zm - 0.02 * h), (wm - 0.35 * (wm - wb), zb + 0.24 * h),
           (wb + 0.3 * rb, zb + 0.62 * rb), (wb - 0.55 * rb, zb + 0.02 * rb), (0.45 * wb, zb), (O, zb)]
    C = np.stack([np.stack([x, y, z], -1) for x, z in pts], axis=1)
    # close the nose with an elliptical cap
    t = np.clip((y - Y_NOSE) / TIP, 0, 1)
    k = np.sqrt(np.clip(1 - (1 - t) ** 2, 0, 1))
    k = np.where(t >= 1, 1, k)[:, None]
    zc = (zb + 0.47 * (zs + cr - zb))[:, None]
    C[..., 0] *= np.maximum(k, 1e-4) ** 0.92
    C[..., 2] = zc + (C[..., 2] - zc) * np.maximum(k, 1e-4)
    return C


def stations(y0=Y_NOSE, y1=2.12, step=0.0095):
    a = np.linspace(0, np.pi / 2, 17)
    cap = Y_NOSE + TIP * (1 - np.cos(a))
    body = np.arange(Y_NOSE + TIP, y1, step)[1:]
    return np.concatenate([cap, body, [y1]])


def surface(y, n=64):
    C = control(y)
    t = even_params(C[::6], n, "mirror", "mirror", curvature=0.45)
    half = bspline_eval(C, t, "mirror", "mirror")
    left = half[:, ::-1].copy()
    full = np.concatenate([half * [-1, 1, 1], left[:, 1:]], axis=1)     # -x top .. belly .. +x top
    # start at the belly so the top centreline stays inside the patch
    k = n - 1
    loop = np.concatenate([full[:, k:], full[:, 1:k + 1]], axis=1)
    return loop


def opening(p):
    """Implicit cockpit opening in plan: negative inside."""
    x, y = np.abs(p[:, 0]), p[:, 1]
    f, b = Y_COCKPIT
    w = hole_w(y)
    # rounded front and rear, parallel flanks
    t = np.clip((y - f) / 0.16, 0, 1)
    w = w * np.sqrt(np.clip(1 - (1 - t) ** 2.4, 0, 1)) ** 0.9
    q = np.clip((b - y) / 0.055, 0, 1)
    w = w * np.sqrt(np.clip(1 - (1 - q) ** 3, 0, 1)) ** 0.7
    d = x - w
    d = np.where((y < f) | (y > b), np.maximum(np.maximum(f - y, y - b), 1e-4) + x * 0.2 + 0.001, d)
    return np.where(p[:, 2] < 0.5, 1.0, d)


hole_w = Fn([(1.0, 0.185), (1.15, 0.196), (1.30, 0.216), (1.50, 0.234), (1.75, 0.240), (2.0, 0.236)], sigma=0.05)


def rim_curve(n=220):
    """Opening outline lifted on to the chassis surface, as an ordered loop."""
    f, b = Y_COCKPIT
    a = np.linspace(0, np.pi, n)
    y = f + (b - f) * 0.5 * (1 - np.cos(a))
    ww = []
    for yy in y:
        lo, hi = 0.0, 0.35
        for _ in range(40):
            m = 0.5 * (lo + hi)
            if opening(np.array([[m, yy, 0.7]]))[0] < 0:
                lo = m
            else:
                hi = m
        ww.append(lo)
    w = np.array(ww)
    right = np.stack([w, y], 1)
    loop = np.vstack([right, right[::-1][1:-1] * [-1, 1]])
    z = top_z(loop[:, 0], loop[:, 1])
    return np.column_stack([loop, z])


_top_cache = {}


def top_z(x, y):
    """Height of the upper chassis surface."""
    x, y = np.abs(np.asarray(x, float)), np.asarray(y, float)
    if "t" not in _top_cache:
        ys = np.linspace(Y_NOSE + 0.005, 2.12, 700)
        C = control(ys)
        t = np.linspace(0, 5.4, 200)
        _top_cache["t"] = (ys, bspline_eval(C, t, "mirror", "mirror"))
    ys, S = _top_cache["t"]
    i = np.clip(np.interp(y, ys, np.arange(len(ys))), 0, len(ys) - 1.001)
    i0 = i.astype(int)
    f = i - i0
    out = np.empty_like(x)
    for k in range(len(x)):
        a = np.interp(x[k], S[i0[k], :, 0], S[i0[k], :, 2])
        b = np.interp(x[k], S[i0[k] + 1, :, 0], S[i0[k] + 1, :, 2])
        out[k] = a * (1 - f[k]) + b * f[k]
    return out


def point(y, t, side=1):
    """Position and outward normal at station y and section parameter t (0 top, 12 belly)."""
    e = 2e-3
    C = control(np.array([y - e, y, y + e]))
    P = bspline_eval(C, np.array([max(t - .01, 0), t, t + .01]), "mirror", "mirror")
    n = unit(np.cross(P[2, 1] - P[0, 1], P[1, 2] - P[1, 0]))
    c = np.array([0, y, .5 * (shoulder_z(y) + bottom_z(y))])
    if n @ (P[1, 1] - c) < 0:
        n = -n
    return P[1, 1] * [side, 1, 1], n * [side, 1, 1]


NOSE_JOINT = -0.052


def hatch(p):
    """Rounded access panel over the front damper bay, in plan."""
    x, y = p[:, 0], p[:, 1]
    w = shoulder_w(y) - .036
    ref = .115
    qx = np.abs(x) * ref / w - (ref - .030)
    qy = np.abs(y - .345) - (.205 - .030)
    d = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - .030
    return np.where(p[:, 2] > shoulder_z(y) - .03, d, 1.0)


def link_field(a, b, chord, thick, margin):
    """Elliptical collar where a suspension link from a to its inboard pivot b enters a panel."""
    t = unit(b - a)
    y = np.array([0, 1.0, 0])
    c = unit(y - t * (y @ t))
    u = np.cross(c, t)
    ra, rb = chord * .61 + margin, thick * .665 + margin
    o = b + c * (.028 * chord)

    def f(p):
        w = p - o
        s = w @ t
        d = np.sqrt((w @ c / ra) ** 2 + (w @ u / rb) ** 2) - 1
        # only on the way in: past the pivot the line would meet the far side of the body
        return np.where((s > -.16) & (s < .04), d * min(ra, rb), 1.0)
    return f


def collars(skin, links, margin=.0065, lift=.0016):
    """Seal plates that follow the body surface around every link."""
    from parts.wheels import pocket
    seals = []
    for side in (1, -1):
        for a, b, ch, th in links:
            k = np.array([side, 1, 1])
            f = link_field(a, b, ch, th, margin)
            floor, wall, skin = pocket(skin, lambda p: f(p * k), -lift)
            if len(floor.f):
                seals += [floor, wall]
    return skin, merge(seals)


def build(links=()):
    P = surface(stations())
    m = grid(P).clean()
    c = m.v.mean(0)
    if np.einsum("ij,ij->", m._fn_mixed(), m.centroids() - c) < 0:
        m = m.flip()
    _, skin = split(m, opening)
    skin, seals = collars(skin, links)
    # driver cooling inlet in the nose tip
    from parts.wheels import pocket
    slot = lambda p: np.where(p[:, 1] < -1.12, np.hypot(
        np.maximum(np.abs(p[:, 0]) - .0130, 0), p[:, 2] - .2395) - .0068, 1.0)
    c = skin.centroids()
    near = (c[:, 1] < -1.12) & (np.abs(c[:, 0]) < .030) & (np.abs(c[:, 2] - .2395) < .018) & (skin._fn_mixed()[:, 2] > 0)
    skin = refine(skin, near, 6)
    hole, throat, skin = pocket(skin, slot, .030)
    g1, skin = cut_groove(skin, lambda p: p[:, 1] - NOSE_JOINT, .0024, .0016)
    g2, skin = cut_groove(skin, hatch, .0020, .0014)
    screws = []
    for side in (1, -1):
        for t in (2.6, 6.2, 7.8):
            p, n = point(NOSE_JOINT - .020, t, side)
            screws.append(bolt(p, n, .0062, .0014))
        for y in (.165, .285, .405, .525):
            w = shoulder_w(y) - .050
            z = top_z([w], [y])[0]
            e = .004
            n = unit(np.array([top_z([w - e], [y])[0] - top_z([w + e], [y])[0],
                               (top_z([w], [y - e])[0] - top_z([w], [y + e])[0]), 2 * e]))
            screws.append(bolt((side * w, y, z), n * [side, 1, 1], .0046, .0012))
    return dict(skin=skin, gaps=merge([g1, g2, hole, throat]), seals=seals, screws=merge(screws))
