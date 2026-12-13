# Design notes

The HC-01 is an original car drawn to the 2022 to 2025 Formula 1 rules, the late ground-effect era: venturi floor, 18-inch wheels with covers, over-wheel deflectors, rolled rear wing tips and a beam wing. It is not a copy of any team's car. Team, driver number, tyre brand and lettering are invented.

## References

Photographs were used for proportion and construction only. None are included in the project.

| Source | Used for |
| --- | --- |
| [2022 F1 Technical Regulations, issue 4](https://www.fia.com/sites/default/files/2022_formula_1_technical_regulations_-_iss_4_-_2021-04-30.pdf) | Reference plane, wheelbase limit, width, wing and floor volumes, wheel size |
| [Red Bull RB19, Wikimedia Commons](https://commons.wikimedia.org/wiki/Category:Red_Bull_RB19) | Undercut, floor edge, front three-quarter stance |
| [Mercedes W14, Wikimedia Commons](https://commons.wikimedia.org/wiki/Category:Mercedes-AMG_F1_W14_E_Performance) | Nose and front wing junction, brake duct deflectors |
| [Ferrari F1-75, Wikimedia Commons](https://commons.wikimedia.org/wiki/Category:Ferrari_F1-75) | Sidepod top surface, cooling louvres |
| [McLaren MCL38, Wikimedia Commons](https://commons.wikimedia.org/wiki/Category:McLaren_MCL38_of_Oscar_Piastri) and [side view](https://commons.wikimedia.org/wiki/File:2024_McLaren_MCL38.jpg) | Side-view measurements, rear wing, suspension layout |

## Dimensions

| | Metres |
| --- | --- |
| Wheelbase | 3.600 |
| Overall length | 5.60 |
| Overall width | 2.01 |
| Tyre diameter | 0.720 |
| Tread width, front / rear | 0.305 / 0.405 |
| Halo front, behind the front axle | 0.93 |
| Airbox lip, behind the front axle / above ground | 1.95 / 1.00 |
| Top of rear wing flap | 0.95 |

## Livery

The name is the old one for the kingfisher, and the palette follows the bird: metallic deep teal on the back, bone white on the beak and the flash behind the airbox, a thin copper line between paint and bare carbon. Paint boundaries are cut into the mesh, so they stay sharp at any distance. Lettering is drawn from polygons and laid on the surface as film, half a millimetre proud.

## Suspension

Each corner has separate upper and lower A-arms. Each arm has a fore and an aft leg with its own inboard pivot, and both legs run into one machined knuckle on an outboard ball joint held by a clevis on the upright. A push rod runs from a bracket on the lower arm to the rocker inside the body, and a sixth link sets steer at the front and toe at the rear. The rear also has drive shafts with boots.

`blender/check_suspension.py` examines every joint on the finished meshes: leg axes must cross at the ball joint, parts that should touch must touch, inboard pivots must sit behind the panel their leg passes through, and links must clear each other and the wheel. The last result is in [suspension-check.txt](suspension-check.txt).

`blender/check_attachments.py` looks for floating parts over the whole car. It splits the meshes into connected pieces and checks that each one is joined, directly or through others, to the survival cell. The last result is in [attachment-check.txt](attachment-check.txt).

## Light

The studio is eight rectangular light banks, placed around the car in metres by `blender/studio_hdr.py` and projected into one HDR. Long banks fade towards their ends so highlights run out along the bodywork.

| | Live view | Path-traced still |
| --- | --- | --- |
| Diffuse light | Path traced in Cycles and stored per vertex | Path traced in the browser |
| Reflections of the studio | Prefiltered HDR, dimmed by visibility ray cast in 19 directions per vertex | Traced |
| Reflections of the floor | Analytic floor with baked shadow | Traced |
| Reflections of the car in itself | Not shown, blocked directions go dark | Traced |
| Reflection of the car in the floor | Planar mirror, blurred with distance | Traced |
| Edges and noise | 4x MSAA, then 40 jittered frames averaged at rest | 400 samples, Open Image Denoise |

The still is an unbiased estimate apart from three settings that trade a little accuracy for less noise: eight bounces, a clamp on bright indirect samples, and slight widening of reflections seen through rough ones. The denoiser is also an approximation. Lacquer, carbon and rubber are standard microfacet models, not measured materials.
