"""Halo, airbox intake, cockpit surround, seat, harness and steering wheel."""
import numpy as np

from kit.curves import bspline_eval, even_params, natural_spline, resample, smoothstep, tangents, unit
from kit.forms import cylinder, disc_fan, fillet_poly, place, prism, rbox, sd_tube, sdf_mesh, shell, smin, tube, wing
from kit.mesh import grid, largest, merge, split
from parts import chassis


# --------------------------------------------------------------------------- #
#  Halo
# --------------------------------------------------------------------------- #
def halo():
    half = np.array([(.244, 1.930, .640), (.256, 1.895, .708), (.267, 1.838, .758), (.278, 1.755, .796),
                     (.286, 1.640, .828), (.288, 1.520, .853), (.281, 1.410, .873), (.256, 1.315, .887),
                     (.206, 1.238, .896), (.122, 1.184, .900), (0, 1.164, .901)])
    path = np.vstack([half, half[::-1][1:] * [-1, 1, 1]])
    ring = natural_spline(path, 90)
    s = np.linspace(-1, 1, 90)
    ra = .0262 + .0040 * np.exp(-(s / .22) ** 2)
    rb = .0205 + .0055 * np.exp(-(s / .16) ** 2) + .004 * smoothstep(.80, 1, np.abs(s))
    pill = natural_spline(np.array([(0, 1.176, .900), (0, 1.120, .866), (0, 1.045, .803), (0, .975, .738),
                                    (0, .915, .680), (0, .870, .636)]), 34)
    q = np.linspace(0, 1, 34)
    pa = .0125 + .020 * np.exp(-(q / .15) ** 2) + .0080 * smoothstep(.72, 1.0, q)
    pb = .0335 - .006 * np.exp(-(q / .2) ** 2) + .020 * smoothstep(.70, 1.0, q)
    side = np.array([1.0, 0, 0])

    def f(p):
        d = sd_tube(p, ring, ra, rb)
        e = sd_tube(p, pill, pa, pb, up=unit(np.cross(side, tangents(pill))))
        d = smin(d, e, .060)
        # fillet on to the chassis top
        plane = (p[:, 2] - (.6755 + .030 * (p[:, 1] - .93) - .45 * p[:, 0] ** 2))
        return smin(d, np.maximum(plane, e - .060), .030)

    m = sdf_mesh(f, (-.335, .80, .600), (.335, 1.975, .945), .0050, project=8)
    # keep the foot fillet but not the sheet that runs out along the chassis
    sheet = lambda p: np.where(p[:, 1] < 1.07, .0195 - sd_tube(p, pill, pa, pb, up=unit(np.cross(side, tangents(pill)))), 1.0)
    _, m = split(m, sheet)
    return largest(m)               # the cut can leave crumbs around the foot


# --------------------------------------------------------------------------- #
#  Airbox
# --------------------------------------------------------------------------- #
RING = np.array([(0, 1.0022), (.054, 1.0022), (.121, .9822), (.1452, .9180), (.1440, .8620), (.112, .8310),
                 (.055, .8200), (0, .8180)])


def ring_loop(scale=1.0, n=96, inset=0.0):
    C = np.stack([RING[:, 0], np.zeros(len(RING)), RING[:, 1]], 1)[None]
    t = even_params(C, n // 2 + 1, "mirror", "mirror", .2)
    h = bspline_eval(C, t, "mirror", "mirror")[0]
    full = np.vstack([h, (h[::-1] * [-1, 1, 1])[1:-1]])
    c = np.array([0, 0, .912])
    p = c + (full - c) * scale
    if inset:
        t = tangents(p, closed=True)
        n2 = np.stack([t[:, 2], 0 * t[:, 0], -t[:, 0]], 1)
        if ((p - c) * n2).sum() < 0:
            n2 = -n2
        p = p - n2 * inset
    return p


def airbox():
    y0, lean = 1.950, -.10
    tilt = lambda p, y: p + np.stack([0 * p[:, 0], y + lean * (p[:, 2] - .912), 0 * p[:, 0]], 1)
    # the sleeve tucks inside the engine cover behind the shut line at 2.03
    rows = [tilt(ring_loop(inset=.0015 + .009 * smoothstep(2.015, 2.12, y)), y)
            for y in np.linspace(2.12, y0 + .022, 14)]
    for a in np.linspace(0, np.pi, 15)[1:]:
        ins = .0085 * (1 - np.cos(a))
        rows.append(tilt(ring_loop(inset=ins), y0 + .022 - .022 * np.sin(a)))
    k = len(rows)
    for s in np.linspace(0, 1, 14)[1:]:
        rows.append(tilt(ring_loop(scale=1 - .16 * s, inset=.017), y0 + .022 + .30 * s))
    P = np.array(rows)
    outer = grid(P[:k], closed_v=True)
    c = outer.centroids()
    if np.einsum("ij,ij->", outer._fn_mixed()[: 9 * 96], (c - [0, 2.0, .912])[: 9 * 96] * [1, 0, 1]) < 0:
        outer = outer.flip()
    duct = grid(P[k - 1:], closed_v=True)
    if np.einsum("ij,ij->", duct._fn_mixed(), (duct.centroids() - [0, 2.0, .912]) * [1, 0, 1]) > 0:
        duct = duct.flip()
    back = disc_fan(P[-1])
    back = back if back._fn_mixed()[:, 1].sum() < 0 else back.flip()
    vanes = []
    for x in (-.046, .046):
        LE = np.array([[x, 1.995, .836], [x, 1.990, .912], [x, 1.985, .992]])
        TE = LE + [0, .22, 0]
        vanes.append(wing(LE, TE, .0075, 0, profile="plate", le_len=.05, n=18, up=(1, 0, 0), spline=8))
    return outer, merge([duct]), back, merge(vanes)


def hoop_fairing():
    """Closes the space between the headrest, the intake and the cover."""
    from parts.bodywork import point_rows
    y = np.concatenate([1.962 + .070 * (1 - np.cos(np.linspace(0, np.pi / 2, 18))), np.linspace(2.04, 2.14, 8)])
    s = np.clip((y - 1.962) / .070, 0, 1)
    k = np.sqrt(np.clip(1 - (1 - s) ** 2, 0, 1))
    # follow the inside of the engine cover, 4 mm clear of it
    tt = np.linspace(3.75, 6.3, 16)
    P = point_rows(np.repeat(np.maximum(y, 2.03)[:, None], 16, 1), tt)[..., [0, 2]]
    c = np.array([0, .70])
    rows = []
    for i, (yy, kk) in enumerate(zip(y, k)):
        q = P[i]
        t2 = np.gradient(q, axis=0)
        nn = unit(np.stack([-t2[:, 1], t2[:, 0]], 1))
        nn = nn * np.sign((nn * (q - [.10, .55])).sum())
        q = q - nn * .0045
        zt = .806 + .040 * smoothstep(1.975, 2.02, yy)
        loop = np.vstack([[(0, zt), (.05, zt), (.10, zt + .006)], q, [(.262, .600), (.12, .585), (0, .585)]])
        loop = c + (loop - c) * [.70 + .30 * kk, .94 + .06 * kk]
        # stay under the intake ring until the sleeve has passed
        loop[:, 1] = np.where(loop[:, 0] < .15, np.minimum(loop[:, 1], zt + .010), loop[:, 1])
        rows.append(np.column_stack([loop[:, 0], np.full(len(loop), yy), loop[:, 1]]))
    C = np.array(rows)
    t = even_params(C, 56, "mirror", "mirror", .2)
    h = bspline_eval(C, t, "mirror", "mirror")
    full = np.concatenate([h, (h[:, ::-1] * [-1, 1, 1])[:, 1:-1]], axis=1)
    m = grid(full, closed_v=True).clean()
    ctr = m.v.mean(0)
    if np.einsum("ij,ij->", m._fn_mixed(), (m.centroids() - ctr) * [1, 0, 1]) < 0:
        m = m.flip()
    f = disc_fan(full[0])
    return merge([m, f if f._fn_mixed()[:, 1].sum() < 0 else f.flip()])


# --------------------------------------------------------------------------- #
#  Cockpit tub
# --------------------------------------------------------------------------- #
def surround():
    """Rolled rim around the opening and the tub wall below it."""
    rim = chassis.rim_curve(170)
    rim = resample(np.vstack([rim, rim[:1]]), 260, closed=True)
    t = tangents(rim * [1, 1, 0], closed=True)
    inw = np.stack([-t[:, 1], t[:, 0], 0 * t[:, 0]], 1)
    c = np.array([0, 1.5, 0])
    if ((c - rim) * inw).sum() < 0:
        inw = -inw
    up = np.array([0, 0, 1.0])
    rows = [rim - up * .0012 - inw * .0012]
    r = .0085
    for a in np.linspace(0, np.pi / 2, 8):
        rows.append(rim + inw * (r * np.sin(a)) - up * (r * (1 - np.cos(a))))
    k = len(rows)
    for d in (.016, .03, .05, .075):
        rows.append(rim + inw * (r + .05 * (d - .0085)) - up * d)
    lip = grid(np.array(rows), closed_v=True)
    lip = lip if lip._fn_mixed()[:, 2].sum() > 0 else lip.flip()
    # tub: shrink towards the floor of the cockpit
    last = rows[-1]
    low = []
    ctr = np.array([0, 1.46, .27])
    for s in np.linspace(0, 1, 16):
        q = last.copy()
        q[:, 0] = last[:, 0] * (1 - .10 * s ** 2)
        q[:, 1] = 1.46 + (last[:, 1] - 1.46) * (1 + .18 * s * (last[:, 1] < 1.46))
        q[:, 2] = last[:, 2] * (1 - s) + .275 * s
        low.append(q)
    for s in np.linspace(0, 1, 8)[1:]:
        low.append(low[15] * (1 - s) + ctr * s)
    tub = grid(np.array(low), closed_v=True).clean()
    d = tub.centroids() - [0, 1.46, .55]
    if np.einsum("ij,ij->", tub._fn_mixed(), d) > 0:
        tub = tub.flip()
    return lip, tub, rim, inw


def padded(path, w, h, up=(0, 0, 1), n=28, r=.35, caps="round"):
    return tube(path, w / 2, n, up=up, ry=h / 2, caps=caps, power=2 / r if r < 1 else 2)


def headrest(rim, inw):
    """Three-piece padded surround behind and beside the helmet."""
    back = rim[:, 1] > 1.47
    idx = np.where(back)[0]
    # make the run contiguous across the array seam
    gap = np.where(np.diff(idx) > 1)[0]
    if len(gap):
        idx = np.concatenate([idx[gap[0] + 1:], idx[:gap[0] + 1]])
    p = rim[idx] + inw[idx] * .0105
    p = resample(p, 120)
    ny = np.clip((p[:, 1] - 1.47) / .07, 0, 1)
    t = tangents(p * [1, 1, 0])
    n = np.stack([-t[:, 1], t[:, 0], 0 * t[:, 0]], 1)
    if ((np.array([0, 1.6, 0]) - p) * n * [1, 1, 0]).sum() < 0:
        n = -n
    rear = smoothstep(1.80, 1.90, p[:, 1])
    w = .046 + .022 * rear
    h = .105 + .02 * rear
    ring = []
    a = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    e = .42
    ca = np.sign(np.cos(a)) * np.abs(np.cos(a)) ** e
    sa = np.sign(np.sin(a)) * np.abs(np.sin(a)) ** e
    end = np.minimum(np.linspace(0, 1, 120), np.linspace(1, 0, 120)) / .03
    k = np.sqrt(np.clip(1 - (1 - np.clip(end, 0, 1)) ** 2, .0004, 1))
    C = p + n * (w / 2)[:, None] + np.array([0, 0, 1]) * (-h / 2 - .006)[:, None]
    P = C[:, None] + (n * (w / 2 * k)[:, None])[:, None] * ca[None, :, None] \
        + np.array([0, 0, 1.0]) * ((h / 2 * k)[:, None] * sa[None])[..., None]
    m = grid(P, closed_v=True).clean().outward()
    # stitched seam line just inside the top edge
    sv = np.sin(np.radians(52)) ** e
    cv = np.cos(np.radians(52)) ** e
    seam = C + n * (w / 2 * cv)[:, None] + np.array([0, 0, 1]) * (h / 2 * sv)[:, None]
    stitch = tube(seam[6:-6] + [0, 0, .0004], .0011, 8, caps="round")
    return m, stitch


def seat():
    prof = natural_spline(np.array([(0, 1.872, .700), (0, 1.835, .640), (0, 1.780, .545), (0, 1.705, .440),
                                    (0, 1.600, .355), (0, 1.470, .312), (0, 1.330, .318), (0, 1.210, .345)]), 60)
    t = tangents(prof)
    n = np.cross(t, [1.0, 0, 0])
    n = n if n[:, 2].sum() > 0 else -n
    u = np.linspace(-1, 1, 41)
    s = np.linspace(0, 1, 60)
    w = np.interp(s, [0, .10, .25, .55, .9, 1], [.085, .150, .176, .188, .172, .120])
    b = np.interp(s, [0, .12, .25, .55, .8, 1], [.004, .030, .070, .115, .10, .05])
    P = prof[:, None] + np.array([1.0, 0, 0]) * (w[:, None] * u[None])[..., None] \
        + n[:, None] * (b[:, None] * np.abs(u[None]) ** 3.2)[..., None]
    m = shell(P, .006)
    # padding insert
    ui = np.linspace(-.62, .62, 25)
    Q = prof[4:-6, None] + np.array([1.0, 0, 0]) * (w[4:-6, None] * ui[None])[..., None] \
        + n[4:-6, None] * (b[4:-6, None] * np.abs(ui[None]) ** 3.2 + .0065
                           + .0015 * np.abs(np.sin(s[4:-6, None] * 60)))[..., None]
    pad = shell(Q, .006)
    return m, pad, prof, n, w, b


def harness(prof, n, w_seat, b_seat):
    straps, metal = [], []
    for sgn in (-1, 1):
        # shoulder belts
        s = np.linspace(0, 1, 40)
        i = np.interp(s, [0, 1], [2, 36])
        c = np.stack([np.interp(i, np.arange(60), prof[:, k]) for k in range(3)], 1)
        nn = np.stack([np.interp(i, np.arange(60), n[:, k]) for k in range(3)], 1)
        x = sgn * (.074 - .050 * smoothstep(.1, 1, s))
        c = c + nn * .0175
        c[:, 0] = x
        side = np.array([1.0, 0, 0])
        t = tangents(c)
        w = unit(np.cross(nn, t))
        P = c[:, None] + w[:, None] * (np.linspace(-.0245, .0245, 7)[None, :, None])
        straps.append(shell(P, .0024, rim=2))
        k = 15
        R = np.stack([w[k], t[k], np.cross(w[k], t[k])], 1)
        metal.append(rbox((.064, .036, .006), .0025, 2).transform(R, c[k] + nn[k] * .003))
        # lap belts follow the seat shell from its flank down to the buckle
        u = np.linspace(.74, 0.0, 24)
        si = np.interp(u, [0, .40, .74], [40.0, 38.6, 36.0])
        at = lambda A: np.stack([np.interp(si, np.arange(60), A[:, k]) for k in range(A.shape[1])], 1)
        cc, nn = at(prof), at(n)
        ww = np.interp(si, np.arange(60), w_seat)
        bb = np.interp(si, np.arange(60), b_seat)
        q = cc + np.array([1.0, 0, 0]) * (sgn * ww * u * .97)[:, None] \
            + nn * (bb * (u * .97) ** 3.2 + .0165 - .020 * smoothstep(.60, .74, u))[:, None]
        tt = tangents(q)
        w = unit(np.cross(nn, tt))
        P = q[:, None] + w[:, None] * (np.linspace(-.0245, .0245, 7)[None, :, None])
        straps.append(shell(P, .0024, rim=2))
    c = np.array([np.interp(40, np.arange(60), prof[:, k]) for k in range(3)])
    m = np.array([np.interp(40, np.arange(60), n[:, k]) for k in range(3)])
    buckle = cylinder(c + m * .010, c + m * .034, .030, 40, .004)
    return merge(straps), merge(metal + [buckle])


# --------------------------------------------------------------------------- #
#  Steering wheel (built flat in XY facing +Z, then tilted into place)
# --------------------------------------------------------------------------- #
def steering():
    parts = []
    half = [(0, .060), (.070, .060), (.108, .056), (.128, .040), (.134, .010), (.128, -.028), (.110, -.052),
            (.084, -.052), (.074, -.074), (.050, -.086), (0, -.086)]
    out = half + [(-x, y) for x, y in half[::-1][1:-1]]
    r = [0, 0, .02, .02, .03, .02, .012, .010, .012, .016, 0]
    r = r + r[::-1][1:-1]
    plate = prism(fillet_poly(np.array(out), r, 5, closed=True), -.007, .007, bevel=.0025)
    parts.append((plate, "carbon_satin"))
    # moulded grips
    for s in (-1, 1):
        g = natural_spline(np.array([(s * .108, .052, 0), (s * .131, .034, .003), (s * .138, .004, .005),
                                     (s * .134, -.030, .004), (s * .116, -.056, 0)]), 26)
        parts.append((tube(g, .0155, 22, up=(0, 0, 1), ry=.0185, caps="round"), "foam"))
        parts.append((rbox((.066, .046, .0035), .0016, 2).transform(np.eye(3), (s * .086, .002, -.030)), "carbon_gloss"))
        parts.append((rbox((.056, .030, .0035), .0016, 2).transform(np.eye(3), (s * .082, -.048, -.030)), "carbon_gloss"))
        # the paddles pivot on posts behind the wheel
        for yy in (.002, -.048):
            parts.append((cylinder((s * .062, yy, -.033), (s * .062, yy, -.005), .0045, 20, .0008), "metal_machined"))
    bezel = rbox((.112, .070, .008), .0035, 3).translate(0, .014, .0085)
    screen = rbox((.094, .055, .0030), .0012, 2).translate(0, .014, .0120)
    parts += [(bezel, "plastic_black"), (screen, "screen")]
    glow = []
    for k, (x, w, y, h) in enumerate(((0, .020, .014, .026), (-.032, .022, .030, .0035), (-.032, .022, .016, .0035),
                                      (-.032, .016, .002, .0035), (.032, .022, .030, .0035), (.032, .018, .016, .0035),
                                      (.032, .022, .002, .0035))):
        glow.append(rbox((w, h, .0008), .0003, 1).translate(x, y, .0138))
    for k in range(13):
        glow.append(cylinder((-.036 + k * .006, .0535, .0075), (-.036 + k * .006, .0535, .0098), .0019, 12, .0005))
    parts.append((merge(glow), "screen_glow"))
    cols = ["button_red", "button_yellow", "button_blue", "button_green"]
    pts = [(-.074, .044, 0), (-.094, .036, 1), (-.076, .022, 2), (-.094, .010, 3), (.074, .044, 2), (.094, .036, 0),
           (.076, .022, 1), (.094, .010, 3), (-.070, -.020, 1), (.070, -.020, 0), (-.052, -.072, 2), (.052, -.072, 3)]
    for x, y, c in pts:
        parts.append((cylinder((x, y, .006), (x, y, .0125), .0052, 20, .0012), cols[c]))
        parts.append((cylinder((x, y, .006), (x, y, .0090), .0075, 20, .0008), "plastic_black"))
    for x, y, rr in ((-.034, -.046, .0135), (0, -.052, .0150), (.034, -.046, .0135)):
        parts.append((cylinder((x, y, .006), (x, y, .0160), rr, 30, .0015), "plastic_black"))
        parts.append((rbox((.004, rr * 1.5, .006), .0012, 2).translate(x, y, .0185), "button_yellow"))
        parts.append((cylinder((x, y, .006), (x, y, .0078), rr + .0050, 36, .0006), "metal_dark"))
    # quick release and column
    parts.append((cylinder((0, .0, -.007), (0, .0, -.042), .031, 40, .003), "metal_anodised"))
    parts.append((cylinder((0, .0, -.042), (0, .0, -.30), .0165, 28, .002), "metal_dark"))
    a = np.radians(27)
    # wheel face looks rearwards (+Y) and up at the driver
    z = np.array([0, np.cos(a), np.sin(a)])
    y = np.array([0, -np.sin(a), np.cos(a)])
    x = np.cross(y, z)
    R = np.stack([x, y, z], 1)
    return [(m.transform(R, (0, 1.292, .628)), mat) for m, mat in parts]


def screen_visor():
    """Low polycarbonate deflector in front of the driver."""
    a = np.linspace(-1, 1, 41)
    x = .150 * a
    y = 1.032 + .030 * a ** 2
    z0 = chassis.top_z(x, y) - .001
    P = np.array([[np.array([x[i] * (1 - .05 * k), y[i] + .012 * k, z0[i] + .030 * k * (1 - .65 * a[i] ** 4)]) for i in range(41)]
                  for k in np.linspace(0, 1, 6)])
    return shell(P, .0022, rim=2)


def build():
    outer, duct, back, vanes = airbox()
    lip, tub, rim, inw = surround()
    pad, stitch = headrest(rim, inw)
    sh, ins, prof, n, w, b = seat()
    straps, metal = harness(prof, n, w, b)
    out = [(halo(), "halo_satin"),(outer, "paint_accent"), (duct, "carbon_satin"), (back, "gap"),
           (hoop_fairing(), "carbon_satin"), (screen_visor(), "polycarbonate"),
           (vanes, "carbon_satin"), (lip, "carbon_satin"), (tub, "plastic_black"), (pad, "foam"),
           (stitch, "strap"), (sh, "carbon_satin"), (ins, "fabric"), (straps, "strap"), (metal, "metal_machined")]
    return out + steering()
