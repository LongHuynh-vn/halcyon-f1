"""Sidepods, engine cover and coke bottle as a single continuous skin."""
import numpy as np

from kit.curves import Fn, bspline_weights, even_params, smoothstep, unit
from kit.forms import bolt, disc_fan
from kit.mesh import Mesh, grid, merge, rolled_edge, split
from parts.spec import Y_HOOP, Y_TAIL

# Control polygons of the half-section at key stations: (x, z) for lines 0..16
#   0 spine   3 cover flank   5 cockpit shoulder   6 gulley   8 pod deck
#   10 pod shoulder   12 lower edge   14 undercut   16 floor joint
S = {
    1.28: [(0, 1.005), (.055, 1.005), (.125, .985), (.150, .925), (.266, .640), (.288, .626), (.335, .613),
           (.440, .609), (.575, .605), (.685, .594), (.742, .565), (.757, .517), (.735, .464),
           (.632, .432), (.490, .410), (.352, .375), (.272, .100)],
    1.42: [(0, 1.005), (.055, 1.005), (.125, .985), (.150, .925), (.267, .652), (.290, .632), (.340, .616),
           (.445, .610), (.583, .606), (.702, .595), (.760, .565), (.776, .514), (.754, .449),
           (.648, .408), (.508, .377), (.375, .322), (.306, .100)],
    1.60: [(0, 1.005), (.055, 1.005), (.125, .985), (.150, .925), (.266, .675), (.296, .645), (.347, .622),
           (.450, .611), (.589, .605), (.717, .593), (.779, .560), (.793, .500), (.765, .420),
           (.667, .360), (.544, .305), (.440, .230), (.396, .100)],
    1.78: [(0, 1.005), (.055, 1.005), (.125, .985), (.150, .925), (.260, .735), (.298, .690), (.345, .648),
           (.442, .622), (.584, .606), (.717, .589), (.782, .554), (.797, .490), (.771, .404),
           (.690, .338), (.585, .278), (.503, .205), (.474, .100)],
    1.95: [(0, 1.005), (.055, 1.005), (.125, .985), (.148, .920), (.160, .842), (.220, .768), (.304, .700),
           (.415, .645), (.566, .606), (.709, .582), (.778, .546), (.795, .480), (.773, .394),
           (.708, .324), (.620, .262), (.552, .192), (.532, .100)],
    2.25: [(0, 1.005), (.050, 1.003), (.112, .985), (.140, .915), (.148, .826), (.184, .737), (.262, .660),
           (.366, .606), (.520, .573), (.680, .545), (.761, .506), (.782, .443), (.770, .366),
           (.730, .298), (.672, .237), (.632, .176), (.618, .090)],
    2.55: [(0, .975), (.038, .972), (.088, .950), (.120, .880), (.134, .790), (.164, .690), (.230, .600),
           (.332, .538), (.470, .498), (.613, .462), (.701, .417), (.734, .357), (.735, .293),
           (.720, .236), (.700, .190), (.688, .145), (.684, .080)],
    2.85: [(0, .905), (.024, .900), (.062, .870), (.095, .800), (.116, .712), (.146, .612), (.202, .516),
           (.286, .442), (.396, .390), (.505, .345), (.585, .299), (.622, .250), (.634, .207),
           (.636, .172), (.635, .143), (.634, .115), (.632, .070)],
    3.15: [(0, .800), (.016, .793), (.043, .760), (.074, .700), (.096, .622), (.124, .535), (.164, .448),
           (.217, .376), (.282, .320), (.349, .274), (.404, .236), (.438, .203), (.452, .176),
           (.456, .152), (.456, .132), (.456, .110), (.456, .070)],
    3.45: [(0, .690), (.014, .684), (.038, .655), (.064, .605), (.086, .542), (.108, .474), (.131, .407),
           (.156, .350), (.184, .302), (.212, .264), (.236, .232), (.252, .204), (.260, .180),
           (.263, .157), (.264, .136), (.264, .112), (.264, .075)],
    3.75: [(0, .595), (.018, .592), (.046, .575), (.068, .540), (.082, .494), (.094, .445), (.104, .396),
           (.114, .352), (.124, .312), (.133, .277), (.140, .246), (.145, .218), (.148, .192),
           (.149, .167), (.150, .143), (.150, .118), (.150, .085)],
}
K = 17
V_SPLIT = 4.55              # columns above this line start at the airbox, below it at the pod

LINES = [Fn([(y, *S[y][j]) for y in S], sigma=0.105, fair=True) for j in range(K)]

# fore-aft position of the pod lip along the section (line index -> Y)
lip_y = Fn([(4, 1.400), (6, 1.368), (7.5, 1.336), (9, 1.338), (10, 1.362), (11, 1.395), (12, 1.424),
            (13, 1.438), (14, 1.438), (16, 1.430)], sigma=0.5, step=0.02)

# raked rear edge of the cover: opens up over the gearbox and lower wishbones
tail_y = Fn([(.05, 3.300), (.16, 3.330), (.26, 3.395), (.36, 3.475), (.46, 3.560), (.54, 3.630), (.62, 3.690),
             (.72, 3.74)], sigma=.04)


def tail_cut(p):
    return p[:, 1] - tail_y(p[:, 2])


def control(y):
    return np.stack([np.stack([L(y)[..., 0], y, L(y)[..., 1]], -1) for L in LINES], axis=1)


def section_params(n):
    C = control(np.array([1.5, 1.95, 2.4, 2.9, 3.3]))
    return even_params(C, n, "mirror", "clamp", curvature=0.35)


def point_rows(yrow, t):
    """Skin positions for a full table of Y values (M, N) at section params t (N,)."""
    M, N = yrow.shape
    out = np.empty((M, N, 3))
    i, b = bspline_weights(np.asarray(t, float), K)
    for c in range(N):
        y = yrow[:, c]
        acc = np.zeros((M, 2))
        for k in range(4):
            j = i[c] + k - 1
            if j < 0:
                p = LINES[1](y) * [-1, 1]
            elif j > K - 1:
                p = 2 * LINES[K - 1](y) - LINES[K - 2](y)
            else:
                p = LINES[j](y)
            acc += b[c, k] * p
        out[:, c, 0], out[:, c, 1], out[:, c, 2] = acc[:, 0], y, acc[:, 1]
    return out


def point(y, t, side=1):
    """Position and outward normal of the skin at station y and section line t."""
    e = 1e-3
    yy = np.array([[y, y, y], [y + e, y + e, y + e]])
    P = point_rows(yy, np.array([t - 4 * e, t, t + 4 * e]))
    p = P[0, 1]
    n = unit(np.cross(P[1, 1] - P[0, 1], P[0, 2] - P[0, 0]))
    if n @ np.array([.35, 0, 1.0 if t < 11 else -.2]) < 0:
        n = -n
    return p * [side, 1, 1], n * [side, 1, 1]


def half_grid(n=122, step=0.0100):
    t = section_params(n)
    y0 = 1.335
    Y = np.concatenate([np.arange(y0, Y_TAIL + .05, step), [Y_TAIL + .05]])
    fade = 1 - smoothstep(0.0, 0.42, Y - y0)
    yrow = Y[:, None] + (lip_y(t) - y0)[None] * fade[:, None]
    return yrow, t


def lip(P, t, depth=0.40, rt=0.0105, rf=0.019):
    """Rolled inlet lip and internal duct for the columns that belong to the pod."""
    cols = np.where(t >= V_SPLIT)[0]
    p0 = P[0, cols]
    T = unit(P[0, cols] - P[2, cols])
    along = np.gradient(P[0, cols], axis=0)
    N = unit(np.cross(T, along))
    centre = p0.mean(0)
    if ((p0 - centre) * N).sum() < 0:
        N = -N
    rows = [p0]
    for a in np.linspace(0, np.pi, 15)[1:]:
        rows.append(p0 - N * rt + N * rt * np.cos(a) + T * rf * np.sin(a))
    inner = rows[-1]
    ic = inner.mean(0)
    for s in np.linspace(0, 1, 16)[1:]:
        k = 1 - 0.10 * smoothstep(0, 1, s)
        q = ic + (inner - ic) * [k, 1, k]
        rows.append(q + np.array([-0.02 * s, depth * s, -0.01 * s]))
    return np.array(rows), 15


def louvers(skin):
    """Cooling gills pressed into the shoulder between cover and pod deck."""
    t0, t1, y0, pitch, count, H = 4.75, 6.62, 2.335, .050, 9, .0098
    edge = lambda t, k: y0 + pitch * k - .030 * (t - t0)
    fade = lambda t: smoothstep(t0, t0 + .30, t) * smoothstep(t1, t1 - .34, t)
    rest, gills, walls = [], [], []
    for t_lim, keep in ((t0, "lo"), (t1, "hi")):
        a, b = split(skin, np.abs(skin.uv[:, 2]), t_lim)
        rest.append(a if keep == "lo" else b)
        skin = b if keep == "lo" else a
    f = lambda m, k: m.v[:, 1] - edge(np.abs(m.uv[:, 2]), k)
    before, band = split(skin, f(skin, 0))
    rest.append(before)
    for k in range(count):
        g, band = split(band, f(band, k + 1))
        frac = np.clip(f(g, k) / pitch, 0, 1)
        h = H * frac ** 1.25 * fade(np.abs(g.uv[:, 2])) * np.interp(k, [0, 1, count - 2, count - 1], [.7, 1, 1, .75])
        v = g.v + g.n * h[:, None]
        tail = np.abs(f(g, k + 1)) < 2e-5
        e = _border(g, tail)
        base = g.v
        q = np.stack([v[e[:, 0]], v[e[:, 1]], base[e[:, 1]] - g.n[e[:, 1]] * .004,
                      base[e[:, 0]] - g.n[e[:, 0]] * .004], 1).reshape(-1, 3)
        # visible lip of the gill, then the dark mouth underneath
        lipq = np.stack([v[e[:, 0]], v[e[:, 1]], v[e[:, 1]] - g.n[e[:, 1]] * .0016,
                         v[e[:, 0]] - g.n[e[:, 0]] * .0016], 1).reshape(-1, 3)
        F = np.arange(len(q)).reshape(-1, 4)
        walls.append(Mesh(q - [0, .0006, 0], F).facing((0, 1, 0)))
        gills.append(Mesh(lipq, F).facing((0, 1, 0)))
        gills.append(Mesh(v, g.f, uv=g.uv))
    rest.append(band)
    for m in gills:
        if m.uv.shape[1] == 2:
            m.uv = np.column_stack([m.uv, np.full(len(m.uv), 5.7)])
    w = merge(walls)
    return merge(rest), merge(gills), w


def _border(m, on):
    e = []
    for k in range(4):
        a = m.f[:, k]
        b = np.where(m.f[:, (k + 1) % 4] >= 0, m.f[:, (k + 1) % 4], m.f[:, 0])
        ok = (a >= 0) & (b >= 0) & (a != b)
        e.append(np.stack([a[ok], b[ok]], 1))
    e = np.vstack(e)
    e = e[on[e[:, 0]] & on[e[:, 1]]]
    _, idx, cnt = np.unique(np.sort(e, 1), axis=0, return_index=True, return_counts=True)
    return e[idx[cnt == 1]]


SEAM_T = 7.35               # longitudinal joint between cover and sidepod
SEAMS_Y = (2.135, 3.020)


def seams(skin):
    """Shut lines, cut as real 2.2 mm grooves."""
    gaps = []
    W = .0022
    T = lambda m: np.abs(m.uv[:, 2])

    def groove(m, field, where=None):
        rest = []
        if where is not None:
            w = where(m)
            m, out = split(m, w)
            rest.append(out)
        lo, mid = split(m, field(m), -W / 2)
        mid, hi = split(mid, field(mid), W / 2)
        if len(mid.f):
            gaps.append(Mesh(mid.v - mid.n * .0016, mid.f, mid.n, mid.uv))
        return merge(rest + [lo, hi])

    for y in SEAMS_Y:
        skin = groove(skin, lambda m, y=y: m.v[:, 1] - y, lambda m: T(m) - SEAM_T)
    # arc-length distance from the longitudinal joint
    def along(m):
        yy = m.v[:, 1]
        a = point_rows(yy[None], np.full(len(yy), SEAM_T))[0] if len(yy) else np.zeros((0, 3))
        return (T(m) - SEAM_T) * _dsdt(yy)
    skin = groove(skin, along, lambda m: np.maximum(SEAMS_Y[0] - m.v[:, 1], m.v[:, 1] - SEAMS_Y[1]))
    return skin, merge(gaps)


_ds = Fn([(y, float(np.linalg.norm(np.subtract(S[y][8], S[y][7])))) for y in S], sigma=.08)


def _dsdt(y):
    return _ds(y)


def fasteners():
    out = []
    for side in (1, -1):
        for y in SEAMS_Y:
            for t in (1.6, 3.0, 4.2, 6.75) if y < 2.5 else (2.0, 3.6, 5.0, 6.4):
                for dy in (.016,):
                    p, n = point(y + dy, t, side)
                    out.append(bolt(p, n, .0050, .0012, kind="hex"))
        for y in np.linspace(SEAMS_Y[0] + .09, SEAMS_Y[1] - .09, 7):
            p, n = point(y, SEAM_T + .13, side)
            out.append(bolt(p, n, .0050, .0012))
        for y, t in ((1.50, 9.0), (1.72, 9.05), (1.95, 9.05), (1.46, 11.6), (2.30, 12.3), (2.62, 12.2), (2.90, 11.9)):
            p, n = point(y, t, side)
            out.append(bolt(p, n, .0050, .0012))
    return merge(out)


def build():
    yrow, t = half_grid()
    P = point_rows(yrow, t)
    n = len(t)
    full = np.concatenate([P[:, ::-1] * [-1, 1, 1], P[:, 1:]], axis=1)
    line = np.concatenate([-t[::-1], t[1:]])
    dv = np.linalg.norm(np.diff(full, axis=1), axis=2)
    V = np.concatenate([np.zeros((len(full), 1)), np.cumsum(dv, axis=1)], axis=1)
    V -= V[:, n - 1:n]
    uv = np.stack([full[..., 1], V, np.broadcast_to(line, V.shape)], -1)
    skin = grid(full, uv=uv).facing((0, 0, 1))

    # remove the part of the grid that would sit in front of the roll hoop
    top, side = split(skin, np.abs(skin.uv[:, 2]), V_SPLIT)
    _, top = split(top, top.v[:, 1], Y_HOOP + 0.075)
    skin = merge([top, side])

    skin, _ = split(skin, tail_cut)
    edge = rolled_edge(skin, tail_cut, depth=.010, r=.0028)
    # inner face of the open tail, so the cover is never paper thin
    _, aft = split(skin, skin.v[:, 1], 2.95)
    liner = Mesh(aft.v - aft.n * .0075, aft.f, aft.n, aft.uv[:, :2]).flip()

    skin, gills, mouths = louvers(skin)
    skin, gaps = seams(skin)
    for m in (skin, gills, mouths, gaps):
        m.uv = m.uv[:, :2]

    L, lip_rows = lip(P, t)
    lips, ducts, cores = [], [], []
    for sgn in (1, -1):
        Q = L * [sgn, 1, 1]
        g = grid(Q[:lip_rows])
        d = grid(Q[lip_rows - 1:])
        mid = Q[0].mean(0)
        if np.einsum("ij,ij->", g._fn_mixed(), g.centroids() - (mid + [0, 0.02, 0])) < 0:
            g = g.flip()
        if np.einsum("ij,ij->", d._fn_mixed(), d.centroids() - d.v.mean(0)) > 0:
            d = d.flip()
        lips.append(g)
        ducts.append(d)
        c = disc_fan(Q[-1])
        cores.append(c.flip() if c._fn_mixed()[:, 1].sum() > 0 else c)
    return dict(skin=skin, gills=gills, mouths=mouths, gaps=gaps, edge=edge, liner=liner,
                lip=merge(lips), duct=merge(ducts), core=merge(cores), fasteners=fasteners())
