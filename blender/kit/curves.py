"""Curve tools used to design every surface on the car (pure numpy).

Conventions used across the whole model (metres):
    X  lateral, +X is the driver's left
    Y  longitudinal, 0 = front axle, positive rearwards (nose is -Y)
    Z  up, 0 = ground
"""
import numpy as np


# --------------------------------------------------------------------------- #
#  1-D interpolation
# --------------------------------------------------------------------------- #
def _end_slope(h0, h1, d0, d1):
    s = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
    s = np.where(np.sign(s) != np.sign(d0), 0.0, s)
    s = np.where((np.sign(d0) != np.sign(d1)) & (np.abs(s) > 3 * np.abs(d0)), 3 * d0, s)
    return s


def pchip(xk, yk, xq):
    """Monotone cubic interpolation with linear extrapolation."""
    xk = np.asarray(xk, float)
    yk = np.asarray(yk, float)
    xq = np.asarray(xq, float)
    squeeze = yk.ndim == 1
    if squeeze:
        yk = yk[:, None]
    h = np.diff(xk)[:, None]
    d = np.diff(yk, axis=0) / h
    m = np.zeros_like(yk)
    if len(xk) == 2:
        m[:] = d[0]
    else:
        w1 = 2 * h[1:] + h[:-1]
        w2 = h[1:] + 2 * h[:-1]
        with np.errstate(divide="ignore", invalid="ignore"):
            hm = (w1 + w2) / (w1 / d[:-1] + w2 / d[1:])
        m[1:-1] = np.where(d[:-1] * d[1:] > 0, hm, 0.0)
        m[0] = _end_slope(h[0], h[1], d[0], d[1])
        m[-1] = _end_slope(h[-1], h[-2], d[-1], d[-2])
    shape = xq.shape
    q = xq.ravel()
    i = np.clip(np.searchsorted(xk, q, side="right") - 1, 0, len(xk) - 2)
    hh = h[i]
    t = ((q - xk[i]) / hh[:, 0])[:, None]
    tc = np.clip(t, 0.0, 1.0)
    t2, t3 = tc * tc, tc * tc * tc
    out = ((2 * t3 - 3 * t2 + 1) * yk[i] + (t3 - 2 * t2 + tc) * hh * m[i]
           + (-2 * t3 + 3 * t2) * yk[i + 1] + (t3 - t2) * hh * m[i + 1])
    out = np.where(t < 0, yk[0] + (q[:, None] - xk[0]) * m[0], out)
    out = np.where(t > 1, yk[-1] + (q[:, None] - xk[-1]) * m[-1], out)
    out = out.reshape(shape + (yk.shape[1],))
    return out[..., 0] if squeeze else out


def cubic(xk, yk, xq):
    """Natural C2 cubic through knots with linear extrapolation. yk (K, D)."""
    m = len(xk)
    h = np.diff(xk)
    A = np.zeros((m, m))
    b = np.zeros_like(yk)
    A[0, 0] = A[-1, -1] = 1
    for i in range(1, m - 1):
        A[i, i - 1], A[i, i], A[i, i + 1] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
        b[i] = 6 * ((yk[i + 1] - yk[i]) / h[i] - (yk[i] - yk[i - 1]) / h[i - 1])
    M = np.linalg.solve(A, b)
    q = np.clip(xq, xk[0], xk[-1])
    i = np.clip(np.searchsorted(xk, q, side="right") - 1, 0, m - 2)
    a, c, hh = (xk[i + 1] - q)[:, None], (q - xk[i])[:, None], h[i][:, None]
    out = (M[i] * a ** 3 + M[i + 1] * c ** 3) / (6 * hh) \
        + (yk[i] / hh - M[i] * hh / 6) * a + (yk[i + 1] / hh - M[i + 1] * hh / 6) * c
    s0 = (yk[1] - yk[0]) / h[0] - h[0] * (2 * M[0] + M[1]) / 6
    s1 = (yk[-1] - yk[-2]) / h[-1] + h[-1] * (M[-2] + 2 * M[-1]) / 6
    out = out + np.where(xq < xk[0], xq - xk[0], 0)[:, None] * s0
    return out + np.where(xq > xk[-1], xq - xk[-1], 0)[:, None] * s1


def gaussian_filter(y, sigma_samples):
    """Gaussian filter along axis 0, preserving straight lines at both ends."""
    if sigma_samples <= 0.3:
        return y
    r = int(np.ceil(3.5 * sigma_samples))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma_samples) ** 2)
    k /= k.sum()
    y = np.asarray(y, float)
    flat = y.reshape(len(y), -1)
    n = len(flat)
    r_idx = np.arange(r, 0, -1)
    lo = 2 * flat[0] - flat[np.clip(r_idx, 0, n - 1)]
    hi = 2 * flat[-1] - flat[np.clip(n - 1 - np.arange(1, r + 1), 0, n - 1)]
    pad = np.vstack([lo, flat, hi])
    out = np.empty_like(flat)
    for c in range(flat.shape[1]):
        out[:, c] = np.convolve(pad[:, c], k, mode="valid")
    return out.reshape(y.shape)


class Fn:
    """Smooth function of one variable defined by hand-placed knots.

    The knots are joined by a monotone cubic, then relaxed with a Gaussian so
    curvature is continuous: highlights run along the car without kinks.
    """

    def __init__(self, knots, sigma=0.035, step=0.002, fair=False):
        """fair=True joins the knots with a C2 cubic instead of a monotone one:
        slightly less literal, but free of the flat spots that show up in gloss."""
        knots = sorted(knots, key=lambda k: k[0])
        xk = np.array([k[0] for k in knots], float)
        yk = np.array([np.atleast_1d(k[1:]) for k in knots], float)
        self.scalar = yk.shape[1] == 1
        pad = 4 * sigma + 4 * step
        n = int(np.ceil((xk[-1] - xk[0] + 2 * pad) / step)) + 1
        self.x0 = xk[0] - pad
        self.step = step
        self.x = self.x0 + step * np.arange(n)
        if len(xk) == 1:
            self.tab = np.repeat(yk, n, axis=0)
        else:
            raw = cubic(xk, yk, self.x) if fair else pchip(xk, yk, self.x)
            self.tab = gaussian_filter(raw, sigma / step)

    def __call__(self, x):
        x = np.asarray(x, float)
        u = (x - self.x0) / self.step
        n = len(self.tab)
        i = np.clip(np.floor(u).astype(int), 1, n - 3)
        f = (u - i)[..., None]
        p0, p1, p2, p3 = self.tab[i - 1], self.tab[i], self.tab[i + 1], self.tab[i + 2]
        fc = np.clip(f, -1.0, 2.0)
        mid = 0.5 * (2 * p1 + (p2 - p0) * fc + (2 * p0 - 5 * p1 + 4 * p2 - p3) * fc ** 2
                     + (3 * p1 - p0 - 3 * p2 + p3) * fc ** 3)
        lo = self.tab[1] + (x[..., None] - self.x[1]) * (self.tab[2] - self.tab[0]) / (2 * self.step)
        hi = self.tab[-2] + (x[..., None] - self.x[-2]) * (self.tab[-1] - self.tab[-3]) / (2 * self.step)
        out = np.where(u[..., None] < 1, lo, np.where(u[..., None] > n - 2, hi, mid))
        return out[..., 0] if self.scalar else out


# --------------------------------------------------------------------------- #
#  Space curves
# --------------------------------------------------------------------------- #
def natural_spline(pts, n=200, closed=False):
    """C2 cubic through points, chord-length parametrised, resampled evenly."""
    p = np.asarray(pts, float)
    if closed:
        p = np.vstack([p, p[:1]])
    d = np.linalg.norm(np.diff(p, axis=0), axis=1) ** 0.75
    t = np.concatenate([[0], np.cumsum(d)])
    m = len(p)
    h = np.diff(t)
    if closed:
        k = m - 1
        A = np.zeros((k, k))
        b = np.zeros((k, p.shape[1]))
        for i in range(k):
            hm, hp = h[(i - 1) % k], h[i]
            A[i, (i - 1) % k] += hm
            A[i, i] += 2 * (hm + hp)
            A[i, (i + 1) % k] += hp
            b[i] = 6 * ((p[(i + 1) % k] - p[i]) / hp - (p[i] - p[(i - 1) % k]) / hm)
        M = np.linalg.solve(A, b)
        M = np.vstack([M, M[:1]])
    else:
        A = np.zeros((m, m))
        b = np.zeros((m, p.shape[1]))
        A[0, 0] = A[-1, -1] = 1
        for i in range(1, m - 1):
            A[i, i - 1], A[i, i], A[i, i + 1] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
            b[i] = 6 * ((p[i + 1] - p[i]) / h[i] - (p[i] - p[i - 1]) / h[i - 1])
        M = np.linalg.solve(A, b)
    tq = np.linspace(0, t[-1], max(n * 4, 400))
    i = np.clip(np.searchsorted(t, tq, side="right") - 1, 0, m - 2)
    a = (t[i + 1] - tq)[:, None]
    bb = (tq - t[i])[:, None]
    hh = h[i][:, None]
    c = (M[i] * a ** 3 + M[i + 1] * bb ** 3) / (6 * hh) \
        + (p[i] / hh - M[i] * hh / 6) * a + (p[i + 1] / hh - M[i + 1] * hh / 6) * bb
    return resample(c, n, closed=closed)


def arclen(p):
    d = np.linalg.norm(np.diff(p, axis=0), axis=1)
    return np.concatenate([[0], np.cumsum(d)])


def resample(p, n, closed=False, density=None):
    """Even arc-length resampling (or weighted by a density function of 0..1)."""
    s = arclen(p)
    if density is None:
        q = np.linspace(0, s[-1], n)
    else:
        u = np.linspace(0, 1, 2001)
        w = np.cumsum(density(u))
        w = (w - w[0]) / (w[-1] - w[0])
        q = np.interp(np.linspace(0, 1, n), w, u) * s[-1]
    out = np.stack([np.interp(q, s, p[:, k]) for k in range(p.shape[1])], axis=1)
    if closed:
        out = out[:-1]
    return out


def unit(v, axis=-1):
    n = np.linalg.norm(v, axis=axis, keepdims=True)
    return v / np.where(n < 1e-12, 1.0, n)


def tangents(p, closed=False):
    if closed:
        t = np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)
    else:
        t = np.gradient(p, axis=0)
    return unit(t)


def cosine_space(n, lo=0.0, hi=1.0, both=True):
    u = np.linspace(0, 1, n)
    w = 0.5 * (1 - np.cos(np.pi * u)) if both else 1 - np.cos(0.5 * np.pi * u)
    return lo + (hi - lo) * w


def smoothstep(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * t * (t * (6 * t - 15) + 10)


# --------------------------------------------------------------------------- #
#  Cubic B-spline sections
# --------------------------------------------------------------------------- #
def bspline_weights(t, K):
    """Uniform cubic B-spline basis evaluated at t in [0, K-1]."""
    i = np.clip(np.floor(t).astype(int), 0, K - 2)
    f = t - i
    b = np.stack([(1 - f) ** 3 / 6, (3 * f ** 3 - 6 * f ** 2 + 4) / 6,
                  (-3 * f ** 3 + 3 * f ** 2 + 3 * f + 1) / 6, f ** 3 / 6], axis=-1)
    return i, b


def bspline_eval(ctrl, t, start="clamp", end="clamp"):
    """Evaluate sections. ctrl (M, K, D), t (N,) or (M, N) -> (M, N, D).

    start/end: 'clamp' interpolates the end control point, 'mirror' reflects the
    neighbour across x = 0 so left and right halves join with no crease.
    """
    ctrl = np.asarray(ctrl, float)
    M, K, D = ctrl.shape

    def ghost(p_end, p_next, mode):
        if mode == "mirror":
            g = p_next.copy()
            g[:, 0] = 2 * p_end[:, 0] - g[:, 0]
            return g
        return 2 * p_end - p_next

    ext = np.concatenate([ghost(ctrl[:, 0], ctrl[:, 1], start)[:, None], ctrl,
                          ghost(ctrl[:, -1], ctrl[:, -2], end)[:, None]], axis=1)
    t = np.asarray(t, float)
    if t.ndim == 1:
        i, b = bspline_weights(t, K)
        out = np.zeros((M, len(t), D))
        for k in range(4):
            out += ext[:, i + k] * b[:, k][None, :, None]
        return out
    i, b = bspline_weights(t, K)
    rows = np.arange(M)[:, None]
    out = np.zeros((M, t.shape[1], D))
    for k in range(4):
        out += ext[rows, i + k] * b[..., k][..., None]
    return out


def even_params(ctrl, n, start="clamp", end="clamp", curvature=0.0):
    """Parameters giving roughly even spacing on the average section."""
    K = ctrl.shape[1]
    tt = np.linspace(0, K - 1, 40 * K)
    c = bspline_eval(ctrl, tt, start, end)
    seg = np.linalg.norm(np.diff(c, axis=1), axis=2)
    w = seg.mean(axis=0)
    if curvature > 0:
        d = unit(np.diff(c, axis=1))
        ang = np.arccos(np.clip((d[:, 1:] * d[:, :-1]).sum(-1), -1, 1)).mean(axis=0)
        ang = np.concatenate([ang, ang[-1:]])
        w = w / w.sum() + curvature * ang / max(ang.sum(), 1e-9)
    s = np.concatenate([[0], np.cumsum(w)])
    return np.interp(np.linspace(0, s[-1], n), s, tt)
