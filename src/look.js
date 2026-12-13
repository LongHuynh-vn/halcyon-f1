// Surface definitions shared by the real-time view and the path tracer.
//
//   c   base colour, linear sRGB        m   metalness        r   roughness
//   cc  clearcoat weight                cr  clearcoat roughness
//   si  specular weight of the base layer
//   n   tiling normal map               ns  its strength
//   map tiling colour map               t   tile size in metres (or [u, v])
//   e   emission, linear

export const PALETTE = {
	teal: [ .0050, .0580, .0800 ],
	bone: [ .5600, .5280, .4620 ],
	copper: [ .6900, .1250, .0250 ],
	ink: [ .0060, .0110, .0140 ]
};

export const LOOK = {

	// paint: metallic teal, solid bone and solid copper under the same clear lacquer
	paint_primary: { c: PALETTE.teal, m: .62, r: .40, cc: 1, cr: .025, n: 'flake_n', ns: .22, t: .075 },
	paint_secondary: { c: PALETTE.bone, m: 0, r: .46, cc: 1, cr: .025 },
	paint_accent: { c: PALETTE.copper, m: .25, r: .40, cc: 1, cr: .03, n: 'flake_n', ns: .18, t: .075 },
	decal_light: { c: PALETTE.bone, m: 0, r: .46, cc: 1, cr: .03 },
	decal_dark: { c: PALETTE.ink, m: 0, r: .45, cc: 1, cr: .03 },
	decal_accent: { c: PALETTE.copper, m: 0, r: .42, cc: 1, cr: .03 },

	// carbon fibre: the weave sits in the normal map, lacquer keeps its own smooth normal
	carbon_gloss: { c: [ .0150, .0154, .0164 ], m: 0, r: .38, si: .62, cc: 1, cr: .040, n: 'carbon_n', ns: .55, map: 'carbon_c', t: .0120 },
	carbon_satin: { c: [ .0150, .0153, .0161 ], m: 0, r: .44, si: .70, cc: .50, cr: .32, n: 'carbon_n', ns: .45, map: 'carbon_c', t: .0120 },
	carbon_floor: { c: [ .0150, .0153, .0161 ], m: 0, r: .42, si: .65, cc: .70, cr: .22, n: 'carbon_n', ns: .45, map: 'carbon_c', t: .0120 },
	// suspension fairings: fibres run along the link, under smooth lacquer
	carbon_arm: { c: [ .0125, .0129, .0138 ], m: 0, r: .36, si: .70, cc: 1, cr: .055, n: 'metal_n', ns: .14, t: .040 },
	// the halo is a titanium tube in satin black
	halo_satin: { c: [ .0110, .0114, .0124 ], m: 0, r: .42, si: .70, cc: .80, cr: .13 },
	disc_carbon: { c: [ .0420, .0400, .0390 ], m: .1, r: .52, n: 'metal_n', ns: .4, t: .05 },
	gap: { c: [ .0016, .0016, .0017 ], m: 0, r: .95, si: 0 },

	// tyres
	rubber_tread: { c: [ .0130, .0129, .0131 ], m: 0, r: .70, si: .62, n: 'rubber_n', ns: .42, t: .052 },
	rubber_wall: { c: [ .0090, .0090, .0093 ], m: 0, r: .47, si: .62, n: 'rubber_n', ns: .12, t: .052 },
	tyre_mark: { c: [ .5600, .5400, .4900 ], m: 0, r: .62 },
	tyre_accent: { c: [ .7400, .1400, .0300 ], m: 0, r: .60 },

	// metals
	metal_machined: { c: [ .6300, .6350, .6500 ], m: 1, r: .27, n: 'metal_n', ns: .55, t: .040 },
	metal_titanium: { c: [ .3700, .3350, .3000 ], m: 1, r: .33, n: 'metal_n', ns: .45, t: .050 },
	metal_dark: { c: [ .0560, .0570, .0620 ], m: 1, r: .34, n: 'metal_n', ns: .25, t: .060 },
	metal_anodised: { c: [ .8200, .2700, .0700 ], m: 1, r: .28, n: 'metal_n', ns: .35, t: .040 },
	metal_exhaust: { c: [ .3300, .2500, .1850 ], m: 1, r: .40, n: 'metal_n', ns: .9, t: [ .16, .05 ] },

	// cockpit and fittings
	plastic_black: { c: [ .0130, .0130, .0140 ], m: 0, r: .48, n: 'foam_n', ns: .15, t: .05 },
	plastic_gloss: { c: [ .0070, .0070, .0080 ], m: 0, r: .24, cc: .6, cr: .05 },
	foam: { c: [ .0210, .0215, .0235 ], m: 0, r: .92, n: 'foam_n', ns: .75, t: .060 },
	fabric: { c: [ .0300, .0315, .0350 ], m: 0, r: .88, n: 'cloth_n', ns: .8, t: .050 },
	strap: { c: [ .6400, .1200, .0280 ], m: 0, r: .78, n: 'cloth_n', ns: .8, t: .028 },
	plank: { c: [ .0950, .0620, .0380 ], m: 0, r: .80 },

	// glass and lights
	mirror_glass: { c: [ .8200, .8400, .8600 ], m: 1, r: .03 },
	glass_dark: { c: [ .0040, .0040, .0050 ], m: 0, r: .07, cc: 1, cr: .02 },
	polycarbonate: { c: [ .55, .60, .62 ], m: 0, r: .05, clear: .16 },
	light_red: { c: [ .4200, .0070, .0045 ], m: 0, r: .22, cc: 1, cr: .03, e: [ 1.35, .030, .016 ] },
	screen: { c: [ .0040, .0055, .0070 ], m: 0, r: .18, cc: 1, cr: .03 },
	screen_glow: { c: [ .02, .10, .09 ], m: 0, r: .4, e: [ .16, .95, .84 ] },
	button_green: { c: [ .0300, .3400, .1200 ], m: 0, r: .42 },
	button_red: { c: [ .5600, .0200, .0150 ], m: 0, r: .42 },
	button_blue: { c: [ .0200, .1300, .5500 ], m: 0, r: .42 },
	button_yellow: { c: [ .7500, .4500, .0300 ], m: 0, r: .42 }

};

// UV 0..1 in the model file spans eight metres of surface
export const UV_SPAN = 8;

// the studio around the car
export const STUDIO = {
	exposure: .62,
	centre: [ 0, - 1.48 ],          // x, z of the middle of the car
	floorAlbedo: .046,
	floorRoughness: .30,
	floorSpecular: .40,
	fadeStart: 4.0,
	fadeEnd: 12.5,
	horizon: [ .0200, .0209, .0222 ],
	zenith: [ .0036, .0039, .0045 ],
	pool: { near: 1.6, far: 8.5, edge: .24 },      // how the floor dims away from the car
	gloss: { near: 3.0, far: 8.0, edge: .12 },     // and how its polish fades
	lightMap: { x: [ - 3.2, 3.2 ], z: [ - 6.4, 3.4 ] }
};
