"""Turns the part meshes into named Blender objects."""
from kit import scene
from kit.mesh import merge
from parts.spec import AXLE_Z, FRONT, REAR


def sided(name, pieces, side):
    scene.add(name, [(m if side > 0 else m.mirror(), mat) for m, mat in pieces])


def link_list(axle, keys):
    """(outboard, inboard, chord, thickness) for the links that pierce a panel."""
    from parts.suspension import HARD, SECTION
    h, sec = HARD[axle], SECTION[axle]
    table = dict(upper_fore=("upper_ball", "upper"), upper_aft=("upper_ball", "upper"),
                 lower_fore=("lower_ball", "lower"), lower_aft=("lower_ball", "lower"),
                 push_in=("push_out", "push"), link_in=("link_out", "link"))
    return [(h[table[k][0]], h[k], *sec[table[k][1]]) for k in keys]


def run(only):
    want = lambda n: not only or n in only
    if want("body"):
        from parts import bodywork, chassis, details, livery
        ch = chassis.build(link_list("front", ("upper_fore", "upper_aft", "lower_fore", "lower_aft", "push_in",
                                               "link_in")))
        bw = bodywork.build()
        skin, seals = chassis.collars(bw["skin"], link_list("rear", ("upper_fore", "lower_fore", "push_in")))
        scene.add("monocoque", livery.paint_chassis(ch["skin"]) + [
            (ch["gaps"], "gap"), (ch["seals"], "plastic_black"), (ch["screws"], "metal_dark")])
        scene.add("bodywork", livery.paint_skin(skin) + livery.paint_skin(bw["gills"]) + livery.paint_skin(bw["edge"])
                  + livery.paint_skin(bw["lip"], False)
                  + [(bw["mouths"], "gap"), (bw["gaps"], "gap"), (bw["duct"], "carbon_satin"), (bw["core"], "gap"),
                     (bw["liner"], "carbon_satin"), (bw["fasteners"], "metal_dark"), (seals, "plastic_black")])
        fin = details.fin()
        scene.add("fin", [(fin, "paint_secondary")])
        if want("livery"):
            from parts import front_wing, rear_wing
            body = merge([bw["skin"], bw["gills"]])
            marks = [(livery.wordmark_on_pod(body, s), "decal_light") for s in (1, -1)]
            marks += [(livery.number_on_fin(merge([fin, body]), s), "decal_dark") for s in (1, -1)]
            marks.append((livery.number_on_nose(ch["skin"]), "decal_light"))
            fw, back = livery.wing_marks(front_wing.main_plane(), rear_wing.flap())
            marks += [(fw, "decal_light"), (back, "decal_dark")]
            marks.append((livery.technical_marks(body, ch["skin"], rear_wing.tips()), "decal_light"))
            neutral, extinguisher = livery.safety_marks(body)
            marks += [(neutral, "decal_dark"), (extinguisher, "decal_accent")]
            scene.add("lettering", marks)
    if want("floor"):
        from parts import floor
        scene.add("floor", floor.build())
    if want("front_wing"):
        from parts import front_wing
        scene.add("front_wing", front_wing.build())
    if want("rear_wing"):
        from parts import rear_wing
        scene.add("rear_wing", rear_wing.build(link_list("rear", ("upper_aft", "lower_aft", "link_in"))))
    if want("wheels"):
        from parts import livery, wheels
        for tag, spec in (("F", FRONT), ("R", REAR)):
            light, accent = livery.tyre_marks(spec)
            pieces = wheels.build(spec)
            at = lambda m: m.translate(spec["x"], spec["y"], AXLE_Z)
            pieces = [(at(m), mat) for m, mat in pieces]
            sided(f"wheel_{tag}L", pieces, 1)
            sided(f"wheel_{tag}R", pieces, -1)
            # lettering has to be rebuilt, not mirrored, to stay readable
            scene.add(f"lettering_{tag}", [
                (at(light), "tyre_mark"), (at(accent), "tyre_accent"),
                (unmirror(light, spec), "tyre_mark"), (unmirror(accent, spec), "tyre_accent")])
    if want("suspension"):
        from parts import brakes, suspension
        for axle, tag in (("front", "F"), ("rear", "R")):
            s = suspension.corner(axle)
            b = brakes.build(axle)
            for side, t in ((1, "L"), (-1, "R")):
                sided(f"suspension_{tag}{t}", s, side)
                sided(f"brake_{tag}{t}", b, side)
    if want("cockpit"):
        from parts import cockpit
        scene.add("cockpit", cockpit.build())
    if want("details"):
        from parts import details
        scene.add("details", details.build())


def unmirror(m, spec):
    """Rotate a left-hand wheel decal half a turn about Z for the right side."""
    import numpy as np
    R = np.diag([-1.0, -1.0, 1.0])
    return m.transform(R, (-spec["x"], spec["y"], AXLE_Z))
