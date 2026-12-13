"""Double-wishbone suspension at all four corners.

Every corner has two separate A-arms. Each arm has a front and a rear leg with
its own inboard pivot, and both legs run to one outboard ball joint held in a
clevis on the upright. A push rod runs from the lower arm to the rocker inside
the body and a sixth link sets steer (front) or toe (rear).

HARD holds the kinematic points for the left-hand side; the right is a mirror.
"""
import numpy as np

from kit.curves import smoothstep, unit
from kit.forms import (bolt, cylinder, fillet_poly, hexnut, place, rbox, revolve, sd_box, sd_capsule, sd_cylinder,
                       sdf_mesh, smax, smin, turned, wing)
from kit.mesh import merge, radial
from parts.spec import FRONT, REAR

V = lambda *a: np.array(a, float)

HARD = {
    "front": dict(
        hub=V(.655, .000, .3555),
        upper_ball=V(.632, .012, .508), upper_fore=V(.126, -.181, .506), upper_aft=V(.162, .333, .564),
        lower_ball=V(.640, -.004, .288), lower_fore=V(.116, -.170, .292), lower_aft=V(.129, .365, .3005),
        push_out=V(.606, .014, .316), push_in=V(.142, .084, .548),
        link_out=V(.632, -.108, .338), link_in=V(.132, -.100, .352)),
    "rear": dict(
        hub=V(.556, 3.600, .3555),
        upper_ball=V(.534, 3.608, .512), upper_fore=V(.108, 3.322, .485), upper_aft=V(.071, 3.744, .400),
        lower_ball=V(.542, 3.592, .282), lower_fore=V(.200, 3.235, .236), lower_aft=V(.068, 3.780, .261),
        push_out=V(.508, 3.578, .310), push_in=V(.068, 3.442, .571),
        link_out=V(.538, 3.716, .332), link_in=V(.067, 3.8085, .338),
        shaft_in=V(.100, 3.612, .322)),
}

#             chord  thick
SECTION = {
    "front": dict(upper=(.070, .0205), lower=(.076, .0220), push=(.042, .0190), link=(.036, .0160)),
    "rear": dict(upper=(.066, .0200), lower=(.074, .0220), push=(.042, .0190), link=(.038, .0160)),
}


def faired(a, b, chord, thick, pitch=-4.0, start=.075, flare=1.0, n=26, root=1.22):
    """Aerofoil-section link from outboard point a to inboard point b.

    The carbon fairing starts `start` metres from a, where the machined end
    fitting takes over, and swells slightly where it enters the body.
    """
    L = np.linalg.norm(b - a)
    t = (b - a) / L
    y = np.array([0, 1.0, 0])
    c = unit(y - t * (y @ t))
    up = unit(np.cross(c, t))
    if up[2] < 0:
        up = -up
    p = np.radians(pitch)
    c = c * np.cos(p) + up * np.sin(p) * -1
    # run past the pivot so the root is buried in the body at any sweep angle
    s = np.concatenate([np.linspace(start, start + .05, 8), np.linspace(start + .05, L + .045, n)[1:]])
    k = smoothstep(start - .004, start + .045, s)
    r = smoothstep(L - .085, L - .01, s)
    ch = chord * (.62 + .38 * k) * (1 + (root - 1) * r)
    th = thick * (.86 + .14 * k) * (1 + (root - 1) * 1.5 * r)
    P = a + t * s[:, None]
    # the section's centroid rides on the pivot axis
    LE, TE = P - c * (.485 * ch)[:, None], P + c * (.515 * ch)[:, None]
    return wing(LE, TE, th, 0, n=18, profile="strut", up=up, round_tips=(.004, 0))


def knuckle(ball, legs, r=.0150, reach=.088):
    """Machined outboard fitting where the two legs of an arm converge."""
    dirs = [unit(p - ball) for p in legs]
    ends = [ball + d * reach for d in dirs]
    lo = np.min([ball] + ends, axis=0) - .035
    hi = np.max([ball] + ends, axis=0) + .035

    def f(p):
        d = sd_cylinder(p, ball - [0, 0, .0135], ball + [0, 0, .0135], .0205) - .0015
        for e in ends:
            d = smin(d, sd_capsule(p, ball, e, r, r * .74), .020)
        d = smax(d, sd_box(p, (ball + sum(ends)) / (1 + len(ends)), (.2, .2, .0118), .002), .004)
        return d

    return sdf_mesh(f, lo, hi, .0034)


def joint(ball, hub_side, axis=V(0, 0, 1), span=.0215, depth=.052):
    """Clevis lugs reaching from the upright, with the through-bolt and nut."""
    steel, alu = [], []
    for s in (-1, 1):
        c = ball + axis * s * span
        lug = rbox((depth, .034, .0085), .0035, 3).translate(c + [depth * .5 - .014, 0, 0])
        alu.append(lug)
        alu.append(cylinder(c - axis * .0046, c + axis * .0046, .0192, 32, .0012))
    steel.append(cylinder(ball - axis * (span + .0120), ball + axis * (span + .0075), .0070, 24, .001))
    steel.append(hexnut(ball + axis * (span + .0044), axis, .0122, .0078))
    steel.append(cylinder(ball - axis * (span + .0100), ball - axis * (span + .0044), .0118, 24, .0012))
    steel.append(cylinder(ball - axis * (span - .0020), ball + axis * (span - .0020), .0118, 24, .0006))
    return merge(steel), merge(alu)


def rod_end(p, toward, r=.0125, L=.060, axis=V(0, 0, 1)):
    """Spherical bearing housing with its threaded shank."""
    d = unit(toward - p)
    a = unit(axis - d * (axis @ d))
    eye = turned([fillet_poly([(-.0075, .0082), (-.0075, r), (.0075, r), (.0075, .0082)], [0, .002, .002, 0], 3)], 30, "z")
    eye = place(eye, p, a, d)
    shank = cylinder(p + d * (r * .7), p + d * L, r * .56, 20, .0008)
    lock = hexnut(p + d * (r + .012), d, r * .88, .0070)
    pin = cylinder(p - a * .0140, p + a * .0140, .0060, 20, .0008)
    ball = turned([np.array([(.0078 * np.cos(q), .0095 * np.sin(q)) for q in np.linspace(.35, np.pi - .35, 9)])], 24, "z")
    return merge([eye.outward(), shank, lock, pin, place(ball, p, a, d)])


def upright(h, axle="front"):
    """Machined upright: bearing housing with arms up to each ball joint."""
    hub, ub, lb, lk = h["hub"], h["upper_ball"], h["lower_ball"], h["link_out"]
    x0 = hub[0]
    c0, c1 = V(x0 + .004, hub[1], hub[2]), V(x0 + .070, hub[1], hub[2])
    u = V(x0 + .020, ub[1], ub[2])
    l = V(x0 + .020, lb[1], lb[2])
    k = V(x0 + .020, lk[1], lk[2])

    def f(p):
        d = sd_cylinder(p, c0, c1, .0660) - .002
        d = smin(d, sd_box(p, .5 * (u + c0) + [.014, 0, 0], (.0165, .030, .5 * abs(u[2] - hub[2]) + .018), .008), .022)
        d = smin(d, sd_box(p, .5 * (l + c0) + [.014, 0, 0], (.0165, .034, .5 * abs(l[2] - hub[2]) + .016), .008), .022)
        d = smin(d, sd_capsule(p, c0 + [.016, np.sign(lk[1] - hub[1]) * .04, .02], k, .019, .015), .020)
        # lightening pockets and bearing bore
        for z in (.5 * (u[2] + hub[2]) + .022,):
            d = smax(d, -sd_box(p, (x0 + .002, .5 * (ub[1] + hub[1]), z), (.012, .0135, .026), .006), .005)
        d = smax(d, -sd_cylinder(p, c0 - [.01, 0, 0], c0 + [.030, 0, 0], .0470), .004)
        return d

    lo = np.min([c0, u, l, k], axis=0) - [.02, .085, .085]
    hi = np.max([c1, u, l, k], axis=0) + [.02, .085, .085]
    body = sdf_mesh(f, lo, hi, .0048)
    parts = []
    for i in range(8):
        a = 2 * np.pi * (i + .5) / 8
        parts.append(bolt(hub + [.0035, .0568 * np.cos(a), .0568 * np.sin(a)], (-1, 0, 0), .0052, .0042))
    ring = [fillet_poly([(x0 + .008, .0455), (x0 - .002, .0455), (x0 - .002, .0330), (x0 + .012, .0300)],
                        [0, .0015, .0015, 0], 3)]
    r = revolve(ring[0], 60).translate(0, hub[1], hub[2])
    r = r if r._fn_mixed()[:, 0].sum() < 0 else r.flip()
    cup = cylinder(hub + [.010, 0, 0], hub + [.014, 0, 0], .0305, 40)
    return body, merge(parts + [r, cup])


MATERIAL_ORDER = ("carbon_arm", "metal_titanium", "metal_machined", "metal_dark", "plastic_black")


def pieces(axle):
    """Every part of a left-hand corner as (label, mesh, material).

    The labels let blender/check_suspension.py examine each joint on its own.
    """
    h, sec = HARD[axle], SECTION[axle]
    out = []
    put = lambda label, mesh, mat: out.append((label, mesh, mat))
    for arm in ("upper", "lower"):
        ball = h[arm + "_ball"]
        ch, th = sec[arm]
        for leg in ("fore", "aft"):
            put(f"{arm}_{leg}", faired(ball, h[f"{arm}_{leg}"], ch, th, pitch=-5 if axle == "front" else -2),
                "carbon_arm")
        put(f"{arm}_knuckle", knuckle(ball, [h[arm + "_fore"], h[arm + "_aft"]]), "metal_titanium")
        pin, clevis = joint(ball, h["hub"])
        put(f"{arm}_pin", pin, "metal_dark")
        put(f"{arm}_clevis", clevis, "metal_machined")
    # push rod on its own bracket just inboard of the lower ball joint
    ch, th = sec["push"]
    put("push_rod", faired(h["push_out"], h["push_in"], ch, th, pitch=0, start=.060, root=1.15), "carbon_arm")
    put("push_end", rod_end(h["push_out"], h["push_in"], .0135, .075, axis=V(0, 1, 0)), "metal_titanium")
    put("push_bracket", merge([rbox((.030, .0065, .040), .003, 3).translate(h["push_out"] + [.004, s * .0125, -.012])
                               for s in (-1, 1)]), "metal_titanium")
    put("push_pin", merge([cylinder(h["push_out"] + [0, s * .0155, 0], h["push_out"] + [0, s * .0215, 0],
                                    .0095, 18, .001) for s in (-1, 1)]), "metal_dark")
    # steering / toe link
    ch, th = sec["link"]
    put("link_rod", faired(h["link_out"], h["link_in"], ch, th, pitch=0, start=.058, root=1.12), "carbon_arm")
    put("link_end", rod_end(h["link_out"], h["link_in"], .0120, .072), "metal_titanium")
    put("link_bracket", merge([rbox((.048, .026, .0060), .0028, 3).translate(h["link_out"] + [.016, 0, s * .0112])
                               for s in (-1, 1)]), "metal_machined")
    put("link_pin", merge([cylinder(h["link_out"] + [0, 0, s * .0142], h["link_out"] + [0, 0, s * .0190],
                                    .0085, 18, .001) for s in (-1, 1)]), "metal_dark")
    if axle == "rear":
        a, b = h["shaft_in"], h["hub"] + [.012, 0, 0]
        d = unit(b - a)
        put("drive_shaft", cylinder(a + d * .05, b - d * .04, .0155, 32), "metal_dark")
        for label, p, s in (("boot_in", a + d * .015, 1), ("boot_out", b - d * .018, -1)):
            prof = fillet_poly([(0, .046), (.018, .046), (.026, .040), (.034, .041), (.042, .034), (.050, .035),
                                (.058, .027), (.066, .027), (.074, .0150)], .003, 3)
            boot = radial(revolve(prof, 40, "z"), 1, axis=2)
            put(label, merge([place(boot, p, d * s), cylinder(p - d * s * .004, p, .046, 40, .001)]), "plastic_black")
    body, detail = upright(h, axle)
    put("upright", body, "metal_machined")
    put("bearing", detail, "metal_dark")
    # the spindle runs from the bearing through the disc bell to the wheel flange
    spec = FRONT if axle == "front" else REAR
    hub, bell, flange = h["hub"], spec["x"], spec["x"] + spec["half"] - .0490
    at = lambda x: V(x, hub[1], hub[2])
    put("spindle", merge([cylinder(at(hub[0] + .012), at(flange), .0330, 48, .001),
                          cylinder(at(bell), at(bell + .012), .0530, 64, .0015)]), "metal_dark")
    return out


def corner(axle):
    """One corner merged by material."""
    parts = pieces(axle)
    by = [(merge([m for _, m, mat in parts if mat == k]), k) for k in MATERIAL_ORDER]
    return [(m, k) for m, k in by if len(m.f)]
