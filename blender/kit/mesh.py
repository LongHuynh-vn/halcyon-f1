"""Light mesh container with smooth normals, metric UVs and implicit-field cutting."""
import numpy as np

from .curves import unit


class Mesh:
    """Triangle/quad mesh. Faces are (F, 4) ints; triangles use -1 in the last slot."""

    __slots__ = ("v", "n", "uv", "f")

    def __init__(self, v, f, n=None, uv=None):
        self.v = np.asarray(v, float).reshape(-1, 3)
        f = np.asarray(f, int)
        if f.ndim == 2 and f.shape[1] == 3:
            f = np.hstack([f, np.full((len(f), 1), -1)])
        self.f = f.reshape(-1, 4)
        self.n = None if n is None else np.asarray(n, float)
        self.uv = np.zeros((len(self.v), 2)) if uv is None else np.asarray(uv, float)
        if self.n is None:
            self.compute_normals()

    # -- basics ------------------------------------------------------------- #
    def copy(self):
        return Mesh(self.v.copy(), self.f.copy(), self.n.copy(), self.uv.copy())

    def tris(self):
        f = self.f
        q = f[:, 3] >= 0
        return np.vstack([f[:, :3], f[q][:, [0, 2, 3]]])

    def _fn_mixed(self):
        """Area-weighted face normals for a mix of triangles and quads."""
        f, v = self.f, self.v
        a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        tri = 0.5 * np.cross(b - a, c - a)
        q = f[:, 3] >= 0
        d = v[np.where(q, f[:, 3], f[:, 2])]
        quad = 0.5 * np.cross(c - a, d - b)
        return np.where(q[:, None], quad, tri)

    def weld_ids(self, eps=2e-6):
        key = np.round(self.v / eps).astype(np.int64)
        _, inv = np.unique(key, axis=0, return_inverse=True)
        return inv.ravel()

    def compute_normals(self, weld=True):
        fn = self._fn_mixed()
        ids = self.weld_ids() if weld else np.arange(len(self.v))
        acc = np.zeros((ids.max() + 1 if len(ids) else 0, 3))
        for k in range(4):
            ok = self.f[:, k] >= 0
            np.add.at(acc, ids[self.f[ok, k]], fn[ok])
        self.n = unit(acc)[ids]
        return self

    def flip(self):
        f = self.f
        q = f[:, 3] >= 0
        g = f.copy()
        g[q] = f[q][:, ::-1]
        g[~q, :3] = f[~q][:, [0, 2, 1]]
        return Mesh(self.v, g, -self.n, self.uv)

    def volume(self):
        # measured about the middle of the part, so a hairline gap cannot flip the sign
        t = self.tris()
        o = self.v.mean(0) if len(self.v) else 0
        a, b, c = self.v[t[:, 0]] - o, self.v[t[:, 1]] - o, self.v[t[:, 2]] - o
        return np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6

    def outward(self):
        """Orient a closed body so normals point out."""
        return self.flip() if self.volume() < 0 else self

    def facing(self, direction, at=None):
        """Orient an open sheet so its mean normal follows a direction."""
        d = np.asarray(direction, float)
        s = (self._fn_mixed() @ d).sum()
        return self.flip() if s < 0 else self

    def translate(self, *t):
        t = np.asarray(t[0] if len(t) == 1 else t, float)
        return Mesh(self.v + t, self.f, self.n, self.uv)

    def scale(self, s, about=(0, 0, 0)):
        s = np.broadcast_to(np.asarray(s, float), (3,))
        o = np.asarray(about, float)
        m = Mesh((self.v - o) * s + o, self.f, unit(self.n / s), self.uv)
        return m.flip_winding() if np.prod(s) < 0 else m

    def flip_winding(self):
        m = self.flip()
        m.n = self.n
        return m

    def transform(self, R, t=(0, 0, 0)):
        R = np.asarray(R, float)
        m = Mesh(self.v @ R.T + np.asarray(t, float), self.f, unit(self.n @ np.linalg.inv(R)), self.uv)
        return m.flip_winding() if np.linalg.det(R) < 0 else m

    def mirror(self):
        """Mirror across the car's centre plane."""
        m = Mesh(self.v * [-1, 1, 1], self.f, self.n * [-1, 1, 1], self.uv.copy())
        return m.flip_winding()

    def deform(self, fn, renormal=True):
        m = Mesh(fn(self.v), self.f, self.n, self.uv)
        if renormal:
            m.compute_normals()
        return m

    def clean(self, area_eps=1e-14):
        """Drop degenerate faces and unused vertices."""
        f = self.f.copy()
        ids = self.weld_ids()
        g = np.where(f >= 0, ids[f], -1)
        # quads that collapse to triangles
        out = []
        q = f[:, 3] >= 0
        t = f[~q]
        gt = g[~q]
        ok = (gt[:, 0] != gt[:, 1]) & (gt[:, 1] != gt[:, 2]) & (gt[:, 0] != gt[:, 2])
        out.append(t[ok])
        fq, gq = f[q], g[q]
        dup = np.stack([gq[:, i] == gq[:, (i + 1) % 4] for i in range(4)], 1)
        c = dup.sum(1)
        out.append(fq[c == 0])
        one = np.where(c == 1)[0]
        if len(one):
            k = dup[one].argmax(1)
            rows = fq[one]
            keep = np.stack([rows[np.arange(len(one)), (k + 1 + j) % 4] for j in range(3)], 1)
            gk = np.stack([gq[one][np.arange(len(one)), (k + 1 + j) % 4] for j in range(3)], 1)
            good = (gk[:, 0] != gk[:, 1]) & (gk[:, 1] != gk[:, 2]) & (gk[:, 0] != gk[:, 2])
            out.append(np.hstack([keep, np.full((len(one), 1), -1)])[good])
        f = np.vstack(out) if out else f[:0]
        m = Mesh(self.v, f, self.n, self.uv)
        keep = np.linalg.norm(m._fn_mixed(), axis=1) > area_eps
        return Mesh(self.v, f[keep], self.n, self.uv).compact()

    def compact(self):
        used = np.zeros(len(self.v), bool)
        used[self.f[self.f >= 0]] = True
        remap = np.cumsum(used) - 1
        f = np.where(self.f >= 0, remap[self.f], -1)
        return Mesh(self.v[used], f, self.n[used], self.uv[used])

    def select(self, face_mask):
        return Mesh(self.v, self.f[face_mask], self.n, self.uv).compact()

    def centroids(self):
        f = self.f
        q = f[:, 3] >= 0
        s = self.v[f[:, 0]] + self.v[f[:, 1]] + self.v[f[:, 2]]
        s = s + np.where(q[:, None], self.v[np.where(q, f[:, 3], 0)], 0)
        return s / np.where(q, 4, 3)[:, None]

    def bounds(self):
        return self.v.min(0), self.v.max(0)


def merge(meshes):
    meshes = [m for m in meshes if m is not None and len(m.f)]
    if not meshes:
        return Mesh(np.zeros((0, 3)), np.zeros((0, 4), int), np.zeros((0, 3)), np.zeros((0, 2)))
    off = np.cumsum([0] + [len(m.v) for m in meshes[:-1]])
    f = np.vstack([np.where(m.f >= 0, m.f + o, -1) for m, o in zip(meshes, off)])
    return Mesh(np.vstack([m.v for m in meshes]), f,
                np.vstack([m.n for m in meshes]), np.vstack([m.uv for m in meshes]))


def both_sides(m):
    return merge([m, m.mirror()])


def pieces(m, eps=2e-5):
    """Connected-piece label of every face."""
    ids = m.weld_ids(eps)
    g = np.where(m.f >= 0, ids[m.f], ids[m.f[:, :1]])
    lab = np.arange(ids.max() + 1)
    e = np.vstack([g[:, [0, 1]], g[:, [1, 2]], g[:, [2, 3]]])
    while True:
        lo = np.minimum(lab[e[:, 0]], lab[e[:, 1]])
        new = lab.copy()
        np.minimum.at(new, e[:, 0], lo)
        np.minimum.at(new, e[:, 1], lo)
        new = new[new]
        if (new == lab).all():
            return np.unique(lab[g[:, 0]], return_inverse=True)[1].ravel()
        lab = new


def largest(m):
    """The connected piece with the most faces."""
    lab = pieces(m)
    return m.select(lab == np.bincount(lab).argmax())


def radial(m, sign=1, axis=0):
    """Orient a surface of revolution outwards (+1) or towards its axis (-1)."""
    k = np.ones(3)
    k[axis] = 0
    s = np.einsum("ij,ij->", m._fn_mixed(), m.centroids() * k)
    return m.flip() if s * sign < 0 else m


# --------------------------------------------------------------------------- #
#  Parametric grids
# --------------------------------------------------------------------------- #
def grid(P, closed_u=False, closed_v=False, flip=False, uv_origin="centre", uv=None):
    """Grid of points (M, N, 3) to a smooth quad patch with metric UVs (metres)."""
    P = np.asarray(P, float)
    if closed_v:
        P = np.concatenate([P, P[:, :1]], axis=1)
    if closed_u:
        P = np.concatenate([P, P[:1]], axis=0)
    M, N, _ = P.shape
    if uv is None:
        dv = np.linalg.norm(np.diff(P, axis=1), axis=2)
        V = np.concatenate([np.zeros((M, 1)), np.cumsum(dv, axis=1)], axis=1)
        if uv_origin == "centre":
            V = V - 0.5 * V[:, -1:]
        du = np.linalg.norm(np.diff(P, axis=0), axis=2).mean(axis=1)
        U = np.concatenate([[0], np.cumsum(du)])[:, None].repeat(N, 1)
        uv = np.stack([U, V], axis=-1)
    idx = np.arange(M * N).reshape(M, N)
    f = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], axis=-1).reshape(-1, 4)
    if flip:
        f = f[:, ::-1]
    return Mesh(P.reshape(-1, 3), f, uv=uv.reshape(M * N, -1))


# --------------------------------------------------------------------------- #
#  Cutting along implicit curves: crisp livery edges, shut lines, openings
# --------------------------------------------------------------------------- #
def split(mesh, d, level=0.0, refine=14):
    """Cut a mesh along d(p) = level. Returns (below, above)."""
    if len(mesh.f) == 0:
        return mesh, mesh
    val = (d(mesh.v) if callable(d) else np.asarray(d, float)) - level
    val = np.where(np.abs(val) < 1e-9, 1e-9, val)
    s = val > 0
    f = mesh.f
    q = f[:, 3] >= 0
    s4 = np.where(f >= 0, s[f], s[f[:, :1]])
    allpos, allneg = s4.all(1), (~s4).all(1)
    cross = ~(allpos | allneg)
    if not cross.any():
        return mesh.select(allneg), mesh.select(allpos)
    fc = f[cross]
    tri = np.vstack([fc[:, :3], fc[fc[:, 3] >= 0][:, [0, 2, 3]]])
    ts = s[tri]
    cnt = ts.sum(1)
    keep_pos = [f[allpos]]
    keep_neg = [f[allneg]]
    pad = lambda t: np.hstack([t, np.full((len(t), 1), -1)])
    keep_pos.append(pad(tri[cnt == 3]))
    keep_neg.append(pad(tri[cnt == 0]))
    mix = (cnt == 1) | (cnt == 2)
    tri, ts, cnt = tri[mix], ts[mix], cnt[mix]
    # rotate so the lone vertex is first
    lone = np.where(cnt == 1, ts.argmax(1), (~ts).argmax(1))
    r = np.arange(len(tri))
    a, b, c = tri[r, lone], tri[r, (lone + 1) % 3], tri[r, (lone + 2) % 3]
    edges = np.vstack([np.stack([a, b], 1), np.stack([a, c], 1)])
    key = np.sort(edges, axis=1)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    i0, i1 = uniq[:, 0], uniq[:, 1]
    v0, v1 = val[i0], val[i1]
    t = v0 / (v0 - v1)
    if callable(d):
        lo, hi = np.zeros_like(t), np.ones_like(t)
        flo = v0.copy()
        for _ in range(refine):
            p = mesh.v[i0] + t[:, None] * (mesh.v[i1] - mesh.v[i0])
            ft = d(p) - level
            same = np.sign(ft) == np.sign(flo)
            lo = np.where(same, t, lo)
            flo = np.where(same, ft, flo)
            hi = np.where(same, hi, t)
            t = 0.5 * (lo + hi)
    t = np.clip(t, 1e-5, 1 - 1e-5)[:, None]
    nv = mesh.v[i0] + t * (mesh.v[i1] - mesh.v[i0])
    nn = unit(mesh.n[i0] + t * (mesh.n[i1] - mesh.n[i0]))
    nuv = mesh.uv[i0] + t * (mesh.uv[i1] - mesh.uv[i0])
    base = len(mesh.v)
    k = len(tri)
    ab, ac = base + inv[:k], base + inv[k:]
    lone_tri = np.stack([a, ab, ac, np.full(k, -1)], 1)
    rest = np.stack([ab, b, c, ac], 1)
    lone_pos = cnt == 1
    keep_pos += [lone_tri[lone_pos], rest[~lone_pos]]
    keep_neg += [lone_tri[~lone_pos], rest[lone_pos]]
    V = np.vstack([mesh.v, nv])
    Nn = np.vstack([mesh.n, nn])
    U = np.vstack([mesh.uv, nuv])
    neg = Mesh(V, np.vstack(keep_neg), Nn, U).compact()
    pos = Mesh(V, np.vstack(keep_pos), Nn, U).compact()
    return neg, pos


def refine(mesh, mask, n=4):
    """Subdivide selected quads n x n so small cut-outs get smooth outlines."""
    pick = mask & (mesh.f[:, 3] >= 0)
    if not pick.any():
        return mesh
    f = mesh.f[pick]
    s = np.linspace(0, 1, n + 1)
    u, v = np.meshgrid(s, s, indexing="ij")
    W = np.stack([(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v], -1).reshape(-1, 4)
    blend = lambda A: np.einsum("kc,fcd->fkd", W, A[f]).reshape(-1, A.shape[1])
    V, Nn, U = blend(mesh.v), unit(blend(mesh.n)), blend(mesh.uv)
    idx = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
    q = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
    F = (q[None] + (np.arange(len(f)) * (n + 1) ** 2)[:, None, None]).reshape(-1, 4)
    return merge([mesh.select(~pick), Mesh(V, F, Nn, U)])


def cut_groove(mesh, d, width, depth=0.0, where=None):
    """Cut a strip of given width centred on d = 0. Returns (strip, remainder).

    `where` is an optional implicit mask: the strip only exists where where(p) < 0.
    """
    rest = []
    body = mesh
    if where is not None:
        body, out = split(mesh, where)
        rest.append(out)
    lo, mid = split(body, d, -0.5 * width)
    mid, hi = split(mid, d, 0.5 * width)
    rest += [lo, hi]
    if depth and len(mid.f):
        mid = Mesh(mid.v - mid.n * depth, mid.f, mid.n, mid.uv)
    return mid, merge(rest)


def cut_edges(mesh, f, tol=3e-5):
    """Boundary edges of a mesh that lie on the curve f(p) = 0."""
    on = np.abs(f(mesh.v)) < tol
    e = []
    for k in range(4):
        a = mesh.f[:, k]
        b = np.where(mesh.f[:, (k + 1) % 4] >= 0, mesh.f[:, (k + 1) % 4], mesh.f[:, 0])
        ok = (a >= 0) & (b >= 0) & (a != b)
        e.append(np.stack([a[ok], b[ok]], 1))
    e = np.vstack(e)
    e = e[on[e[:, 0]] & on[e[:, 1]]]
    if not len(e):
        return e
    _, idx, cnt = np.unique(np.sort(e, 1), axis=0, return_index=True, return_counts=True)
    return e[idx[cnt == 1]]


def rolled_edge(mesh, f, depth=.006, r=.0022, seg=3):
    """Return a cut edge inwards so a skin reads as having real thickness."""
    e = cut_edges(mesh, f)
    if not len(e):
        return None
    eps = 2e-4
    g = np.stack([(f(mesh.v + d) - f(mesh.v - d)) / (2 * eps) for d in np.eye(3) * eps], 1)
    # direction that points away from the kept material, tangent to the surface
    c = mesh.centroids().mean(0)
    n = mesh.n
    out = unit(g - n * (g * n).sum(1, keepdims=True))
    side = np.sign(np.median(f(mesh.centroids())))
    out = -out * side
    prof = [(0.0, 0.0)] + [(r * np.sin(a), -r * (1 - np.cos(a))) for a in np.linspace(0, np.pi / 2, seg + 1)[1:]] \
        + [(r, -depth)]
    parts = []
    rows = [mesh.v + out * o + n * h for o, h in prof]
    rn = [unit(n * np.cos(a) + out * np.sin(a)) for a in np.linspace(0, np.pi / 2, seg + 1)] + [out]
    for i in range(len(rows) - 1):
        q = np.stack([rows[i][e[:, 0]], rows[i + 1][e[:, 0]], rows[i + 1][e[:, 1]], rows[i][e[:, 1]]], 1).reshape(-1, 3)
        m = np.stack([rn[i][e[:, 0]], rn[i + 1][e[:, 0]], rn[i + 1][e[:, 1]], rn[i][e[:, 1]]], 1).reshape(-1, 3)
        w = Mesh(q, np.arange(len(q)).reshape(-1, 4), m, q[:, [1, 2]])
        if np.einsum("ij,ij->", w._fn_mixed(), m[::4]) < 0:
            w = w.flip_winding()
        parts.append(w)
    return merge(parts)

