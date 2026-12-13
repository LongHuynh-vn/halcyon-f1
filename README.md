# Halcyon HC-01

An original late ground-effect era Formula 1 car, presented as an interactive studio piece in three.js. Every surface is modelled by the scripts in `blender/`; nothing is downloaded or taken from a kit.

**[Open the live car](https://longhuynh-vn.github.io/halcyon-f1/)** (about 20 MB to load) · [Read the prompt it was built from](PROMPT.md)

[![Halcyon HC-01, front three-quarter view](screenshots/01-front-three-quarter.jpg)](https://longhuynh-vn.github.io/halcyon-f1/)

## Run it

Needs Node 20.19 or newer. All model, texture and lighting files are included, so Blender is not needed to view the car.

```bash
npm install
```

```bash
npm run dev
```

Open http://localhost:5183. For a static build, `npm run build` writes `dist/`, and `npm run preview` serves it on port 5184. The page has to come from a web server; opening `index.html` from disk does not work.

The car is drawn with WebGPU where the browser has it and with WebGL 2 otherwise, with the same live view but no path-traced still. Both were tested in Chrome on an M4 Pro. Safari, Firefox and other GPUs have not been tested.

## Controls

| Action | Input |
| --- | --- |
| Orbit | Drag, or arrow keys |
| Zoom | Scroll or pinch |
| Pan | Right-drag, or two fingers |
| Move in on a part | Double-click |
| Opening view | Reset button, or R |
| Eight preset views | 1 to 8, or the ? panel |
| Path-traced still | Dot button, or S |

The still starts when the camera rests. The first clean image replaces the live view after 40 samples, then sharpens at 160 and 400. Moving the camera returns to the live view at once.

Address options: `?view=rearSuspension` opens on a view, `?dpr=1` caps the pixel ratio, `?webgl` forces the fallback.

## Project

| Path | Contents |
| --- | --- |
| `src/` | Viewer: materials (`look.js`), lighting (`light.js`), studio and floor (`studio.js`), frame graph (`frame.js`), camera (`rig.js`), path-traced still (`still.js`) |
| `blender/parts/` | The car, one file per area: chassis, bodywork, floor, wings, wheels, suspension, brakes, cockpit, livery |
| `blender/kit/` | Modelling tools: curves, lofts, mesh cutting, lettering, light baking, glTF export |
| `blender/halcyon.blend` | The built car with studio and camera, ready to open and edit |
| `blender/studio_hdr.py` | Source of the studio lighting |
| `textures/make.mjs` | Source of every tiling texture |
| `tools/` | Packing, visibility baking, captures, checks |
| `docs/` | [Design notes and references](docs/design.md), results of the [suspension](docs/suspension-check.txt) and [attachment](docs/attachment-check.txt) checks |
| `screenshots/` | Final captures at 3840 x 2160: 01 to 08 are the path-traced still at 400 samples, 09 is the live view |

## Rebuild the model

Written for Blender 5.2. Set `BLENDER` if it is not in `/Applications`.

```bash
npm run model
```

```bash
npm run pack
```

`model` builds the geometry, bakes the light with Cycles on the GPU and saves the `.blend`. It takes a few minutes on an M4 Pro. `pack` casts the visibility rays, then compresses the result into `public/assets/halcyon.glb`. After a change to `blender/studio_hdr.py`, regenerate the HDR first:

```bash
/Applications/Blender.app/Contents/MacOS/Blender -b --python blender/studio_hdr.py -- public/assets/studio.hdr
```

Other scripts:

| Command | Does |
| --- | --- |
| `npm run check` | Tests loading, both renderers, framing, controls, error states and orbit speed against the dev server |
| `npm run shots -- --out DIR --views hero,side --still 400` | Captures views |
| `npm run textures` | Rebuilds the tiling textures |
| `Blender -b --python blender/check_suspension.py` | Checks every suspension joint in 3D |
| `Blender -b --python blender/check_attachments.py` | Looks for floating parts over the whole car |

`check` and `shots` use an installed Chrome. Set `CHROME` to use another build.

## Third-party

three.js, three-gpu-pathtracer, three-mesh-bvh and oidn-webgpu are MIT licensed. `vite.config.js` patches one line of the path tracer at build time so that dark, glossy surfaces converge faster; the version is pinned for that reason. `public/assets/denoise/rt_hdr_alb_nrm.tza` holds the Open Image Denoise weights by Intel, under the Apache 2.0 licence beside it.
