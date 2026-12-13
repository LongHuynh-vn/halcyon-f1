"""Authors the studio lighting as an equirectangular Radiance HDR.

Every light is a real rectangle placed around the car (car axes, metres) and
projected from the middle of the car, so its reflection has believable shape.

    Blender -b --python blender/studio_hdr.py -- public/assets/studio.hdr
"""
import sys

import numpy as np

EYE = np.array([0.0, 1.35, 0.50])

# `ends` is the share of a bank's length over which it dims out, so long
# highlights fade along the bodywork instead of stopping at a hard corner.
#   name        centre               normal          u axis        half sizes   level  feather  falloff  ends
LIGHTS = [
    ("overhead", (0.00, 1.70, 4.60), (0, 0, -1), (1, 0, 0), (1.15, 5.60), 11.0, .20, .30, .55),
    ("left",     (6.20, 2.40, 2.15), (-1, 0, -.10), (0, 1, 0), (6.40, .58), 10.0, .30, .20, .55),
    ("right",    (-6.20, 2.00, 2.35), (1, 0, -.10), (0, 1, 0), (6.40, .55), 8.0, .30, .20, .55),
    ("front",    (1.60, -8.60, 3.10), (0, 1, -.15), (1, 0, 0), (3.60, .60), 3.2, .45, .15, .50),
    ("back",     (0.00, 10.4, 3.30), (0, -1, -.12), (1, 0, 0), (5.60, .75), 4.2, .55, .20, .50),
    ("low_l",    (5.20, -.60, .34), (-1, 0, .05), (0, 1, 0), (2.90, .085), 2.2, .45, .10, .50),
    ("low_r",    (-5.20, -.60, .34), (1, 0, .05), (0, 1, 0), (2.90, .085), 2.0, .45, .10, .50),
    # draws the edges of the diffuser and the crash structure
    ("low_b",    (0.00, 8.60, .62), (0, -1, 0), (1, 0, 0), (3.40, .22), 2.6, .45, .10, .50),
]

AMBIENT_TOP = 0.014
AMBIENT_HORIZON = 0.042
FLOOR = 0.055               # the lit studio floor, as the bodywork sees it


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def directions(w, h):
    """Unit vectors in car axes for every pixel of an equirect image."""
    u = (np.arange(w) + .5) / w
    v = 1 - (np.arange(h) + .5) / h
    az = (u - .5) * 2 * np.pi                  # atan2(-Y, X)
    el = (v - .5) * np.pi
    ce = np.cos(el)[:, None]
    return np.stack([ce * np.cos(az)[None], -ce * np.sin(az)[None], np.repeat(np.sin(el)[:, None], w, 1)], -1)


def render(w=2048, h=1024, lights=LIGHTS):
    d = directions(w, h)
    up = d[..., 2]
    # walls fade from a soft horizon glow into a dark ceiling; the floor is a dim, even card
    sky = AMBIENT_TOP + (AMBIENT_HORIZON - AMBIENT_TOP) * np.exp(-np.clip(up, 0, 1) / .16)
    ground = FLOOR * (.55 + .45 * np.exp(np.clip(up, -1, 0) / .25))
    L = np.where(up > 0, sky, ground + (sky - ground) * np.exp(np.clip(up, -1, 0) / .012))
    for name, c, n, ua, half, level, feather, fall, ends in lights:
        c, n, ua = np.array(c, float), np.array(n, float), np.array(ua, float)
        n /= np.linalg.norm(n)
        ua = ua - n * (ua @ n)
        ua /= np.linalg.norm(ua)
        va = np.cross(n, ua)
        den = d @ n
        t = ((c - EYE) @ n) / np.where(den > -1e-4, -1e-4, den)
        ok = (den < -1e-4) & (t > 0)
        p = EYE + d * t[..., None] - c
        a, b = np.abs(p @ ua) / half[0], np.abs(p @ va) / half[1]
        # rounded-rectangle distance in light space
        ra, rb = half[0], half[1]
        rr = min(ra, rb) * .35
        qx, qy = a * ra - (ra - rr), b * rb - (rb - rr)
        sd = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - rr
        edge = 1 - smooth(-feather * min(ra, rb), 0, sd)
        along = a if ra > rb else b
        body = (1 - fall * np.clip(along, 0, 1) ** 2) * (1 - smooth(1 - ends, 1, along))
        L = L + np.where(ok, level * edge * body, 0)
    # a hint of colour temperature: cool overhead, slightly warm returns from the floor
    warm = np.clip(-up, 0, 1)[..., None]
    tint = np.array([.985, 1.0, 1.022]) * (1 - warm) + np.array([1.03, 1.0, .965]) * warm
    return (L[..., None] * tint).astype(np.float32)


def write_hdr(path, img):
    """Radiance RGBE with run-length encoded scanlines."""
    h, w, _ = img.shape
    m = img.max(2)
    mant, ex = np.frexp(np.maximum(m, 1e-32))
    k = np.where(m > 1e-32, mant * 256.0 / np.maximum(m, 1e-32), 0)
    rgbe = np.zeros((h, w, 4), np.uint8)
    rgbe[..., :3] = np.clip(img * k[..., None], 0, 255).astype(np.uint8)
    rgbe[..., 3] = np.where(m > 1e-32, ex + 128, 0).astype(np.uint8)
    out = bytearray(f"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {h} +X {w}\n".encode())
    for y in range(h):
        out += bytes([2, 2, w >> 8, w & 255])
        for c in range(4):
            row = rgbe[y, :, c]
            cuts = np.flatnonzero(np.diff(row)) + 1
            starts = np.concatenate([[0], cuts])
            ends = np.concatenate([cuts, [w]])
            lit = bytearray()

            def flush():
                nonlocal lit
                for i in range(0, len(lit), 128):
                    part = lit[i:i + 128]
                    out.append(len(part))
                    out.extend(part)
                lit = bytearray()

            for s, e in zip(starts, ends):
                n, v = int(e - s), int(row[s])
                if n >= 4:
                    flush()
                    while n > 0:
                        r = min(n, 127)
                        out.append(128 + r)
                        out.append(v)
                        n -= r
                else:
                    lit.extend([v] * n)
            flush()
    with open(path, "wb") as f:
        f.write(out)


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    write_hdr(argv[0], render())
    print("wrote", argv[0])
