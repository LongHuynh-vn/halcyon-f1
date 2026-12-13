"""Build the car.

    Blender -b --python blender/build.py -- [--only a,b] [--views hero,side] [--clay]
                                            [--out DIR] [--samples N] [--export] [--save]
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True

import bpy  # noqa: E402
from kit import scene  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
ap = argparse.ArgumentParser()
ap.add_argument("--only", default="")
ap.add_argument("--views", default="")
ap.add_argument("--clay", action="store_true")
ap.add_argument("--out", default="/tmp/halcyon")
ap.add_argument("--samples", type=int, default=48)
ap.add_argument("--res", default="1400x788")
ap.add_argument("--export", action="store_true")
ap.add_argument("--save", action="store_true")
ap.add_argument("--hdr", default="")
ap.add_argument("--stats", action="store_true")
ap.add_argument("--bake-samples", type=int, default=192)
ap.add_argument("--reuse-bake", action="store_true")
args = ap.parse_args(argv)

def load_bake(path):
    """Earlier bake, if it still matches the geometry vertex for vertex."""
    import numpy as np
    if not os.path.exists(path):
        return None
    baked, floor = {}, {}
    with np.load(path) as z:
        for key in z.files:
            o, k = key.rsplit("|", 1)
            if o == "floor" and k in ("light", "open", "reference"):
                floor[k] = z[key] if k != "reference" else float(z[key])
            else:
                baked.setdefault(o, {})[k] = z[key]
    for ob in bpy.data.objects:
        if ob.type == "MESH" and (ob.name not in baked or len(baked[ob.name]["ao"]) != len(ob.data.vertices)):
            print("bake cache does not match", ob.name)
            return None
    return baked, floor


def write_floor(path, floor):
    """Ground light as an 8-bit image, square-root encoded. Row 0 is the front of the car."""
    import numpy as np
    a = np.sqrt(np.clip(floor["light"], 0, 1))
    h, w = a.shape
    img = bpy.data.images.new("floor_light", w, h, alpha=False, float_buffer=False)
    img.colorspace_settings.name = "Non-Color"
    px = np.ones((h, w, 4), np.float32)
    px[..., :3] = a[::-1, :, None]          # Blender images start at the bottom
    img.pixels.foreach_set(px.ravel())
    img.filepath_raw = path
    img.file_format = "PNG"
    img.save()
    print("wrote", path, (w, h))


def main():
    t0 = time.time()
    scene.reset()
    only = [s for s in args.only.split(",") if s]
    from parts import assemble
    stats = assemble.run(only)
    print(f"built in {time.time() - t0:.1f}s")
    tot = 0
    rows = []
    for ob in bpy.data.objects:
        if ob.type == "MESH":
            ob.data.calc_loop_triangles()
            k = len(ob.data.loop_triangles)
            tot += k
            mats = {}
            for t in ob.data.loop_triangles:
                mats[t.material_index] = mats.get(t.material_index, 0) + 1
            names = [m.name for m in ob.data.materials]
            rows.append((k, ob.name, ", ".join(f"{names[i]} {c // 1000}k" for i, c in
                                              sorted(mats.items(), key=lambda kv: -kv[1])[:5])))
    print(f"triangles: {tot}")
    if args.stats:
        for k, n, d in sorted(rows, reverse=True):
            print(f"  {k:8d} {n:16s} {d}")
    if args.export:
        import numpy as np
        from kit import bake, glb
        t = time.time()
        os.makedirs(os.path.join(ROOT, "build"), exist_ok=True)
        cache = os.path.join(ROOT, "build", "bake.npz")
        baked = load_bake(cache) if args.reuse_bake else None
        if baked:
            baked, floor = baked
            print("reusing", cache)
        else:
            baked, floor = bake.run(args.hdr or os.path.join(ROOT, "public/assets/studio.hdr"), args.bake_samples)
            flat = {f"{o}|{k}": v for o, b in baked.items() for k, v in b.items()}
            np.savez(cache, **flat, **{f"floor|{k}": v for k, v in floor.items()})
            print(f"baked in {time.time() - t:.1f}s")
        raw = os.path.join(ROOT, "build", "halcyon-raw.glb")
        # the viewer scales its floor by the light an unshadowed floor receives
        tri, size = glb.write(raw, scene.REGISTRY, baked, dict(openFloor=round(floor["reference"], 4)))
        print(f"wrote {raw}: {tri} triangles, {size / 1e6:.1f} MB")
        write_floor(os.path.join(ROOT, "public/assets/floor.png"), floor)
        irr = np.concatenate([b["irr"] for b in baked.values()])
        print("irradiance percentiles", np.percentile(irr, [1, 25, 50, 75, 99]).round(3),
              "floor reference", round(floor["reference"], 4))
    if args.save:
        # leave the file ready to render: studio light, floor and the hero camera in place
        scene.use_gpu(args.samples)
        scene.studio(hdr=args.hdr or os.path.join(ROOT, "public/assets/studio.hdr"))
        scene.aim("hero", (1920, 1080))
        path = os.path.join(ROOT, "blender", "halcyon.blend")
        scene.save_portable(path)
        print("saved", path)
    if args.views:
        scene.use_gpu(args.samples)
        if not args.save:
            scene.studio(hdr=args.hdr)
        if args.clay:
            clay = scene.material("clay")
            for ob in bpy.data.objects:
                if ob.type == "MESH" and ob.name != "studio_floor":
                    for s in ob.material_slots:
                        if s.material.name.startswith(("paint", "carbon")):
                            s.material = clay
        os.makedirs(args.out, exist_ok=True)
        res = tuple(int(x) for x in args.res.split("x"))
        for v in args.views.split(","):
            t = time.time()
            scene.shoot(v, os.path.join(args.out, v + ".png"), res, args.samples)
            print(f"view {v} {time.time() - t:.1f}s")


main()
