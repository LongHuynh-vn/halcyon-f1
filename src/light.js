// Image-based light for the real-time view.
//
// The car never moves relative to its studio, so the expensive part of the
// light transport is path traced ahead of time in Blender and stored on the
// vertices: diffuse irradiance, ambient visibility and the mean open direction.
// Reflections stay live. Each reflected ray is
//   - sent to the prefiltered studio HDR when it leaves upwards,
//   - intersected with the floor when it leaves downwards, picking up the baked
//     ground shadow, so sills and wings reflect the dark under the car,
//   - dimmed where the car itself is in the way, from visibility ray cast in
//     nineteen directions per vertex, so a light bank cannot shine through a wheel.
import { LightingNode, MeshPhysicalNodeMaterial } from 'three/webgpu';
import {
	Fn, abs, acos, attribute, cameraWorldMatrix, clearcoatNormalView, clearcoatRoughness, dot, exp2, float, length,
	max, min, mix, normalView, normalize, pmremTexture, positionViewDirection, positionWorld, pow4, roughness, saturate,
	sign, smoothstep, specularF90, sqrt, texture, uniform, varying, vec2, vec3, vec4
} from 'three/tsl';
import { STUDIO } from './look.js';

export const studioUniforms = {
	exposure: uniform( 1 ),
	envLevel: uniform( 1 ),
	floorLevel: uniform( .36 )       // radiance of the open floor, set from the bake
};

const lm = STUDIO.lightMap, POOL = STUDIO.pool;

// baked ground light, 0 (contact) to 1 (open floor); `spread` in metres picks a blur
export const groundLight = ( map, xz, spread = float( 0 ) ) => {

	const uv = vec2(
		xz.x.sub( lm.x[ 0 ] ).div( lm.x[ 1 ] - lm.x[ 0 ] ),
		xz.y.sub( lm.z[ 0 ] ).div( lm.z[ 1 ] - lm.z[ 0 ] ) );
	const lod = spread.div( .0125 ).max( 1 ).log2();
	const s = texture( map ).sample( uv.clamp( .002, .998 ) ).level( lod ).r;
	return s.mul( s );

};

// light pool: the floor dims away from the car
export const floorFalloff = ( xz ) => {

	const d = length( xz.sub( vec2( ...STUDIO.centre ) ).mul( vec2( 1, .86 ) ) );
	return mix( float( 1 ), float( POOL.edge ), smoothstep( POOL.near, POOL.far, d ) );

};

// The floor is polished around the car and turns matt towards the backdrop, so the
// light banks do not mirror as glare along the horizon.
const GLOSS = STUDIO.gloss;
export const floorGloss = ( xz ) => mix( float( 1 ), float( GLOSS.edge ), smoothstep( GLOSS.near, GLOSS.far, length( xz.sub( vec2( ...STUDIO.centre ) ) ) ) )
	.mul( STUDIO.floorSpecular );

// split-sum specular of the dielectric floor
export const floorSheen = ( nv, rough ) => {

	const r0 = vec4( - 1, - .0275, - .572, .022 ).mul( rough ).add( vec4( 1, .0425, 1.04, - .04 ) );
	const a004 = min( r0.x.mul( r0.x ), exp2( nv.mul( - 9.28 ) ) ).mul( r0.x ).add( r0.y );
	return a004.mul( - 1.04 ).add( r0.z ).mul( .04 ).add( a004.mul( 1.04 ).add( r0.w ) ).max( 0 );

};

const octDecode = Fn( ( [ e ] ) => {

	const y = float( 1 ).sub( abs( e.x ) ).sub( abs( e.y ) );
	const t = max( y.negate(), 0 );
	const s = vec2( sign( e.x.add( 1e-6 ) ), sign( e.y.add( 1e-6 ) ) );
	return normalize( vec3( e.x.sub( s.x.mul( t ) ), y, e.y.sub( s.y.mul( t ) ) ) );

} );

// Overlap of the visibility cone with the reflection lobe (after Jimenez 2016).
const coneOcclusion = Fn( ( [ ao, bent, dir, rough ] ) => {

	const r1 = acos( sqrt( saturate( float( 1 ).sub( ao ) ) ) );
	const a = max( rough, .16 );
	const r2 = acos( exp2( a.mul( a ).mul( - 3.32193 ) ) ).add( .16 );
	const rd = acos( dot( bent, dir ).clamp( - 1, 1 ) );
	const diff = abs( r1.sub( r2 ) );
	const x = float( 1 ).sub( saturate( rd.sub( diff ).div( max( r1.add( r2 ).sub( diff ), 1e-3 ) ) ) );
	const inside = min( r1, r2 );
	const cap = float( 1 ).sub( inside.cos() ).div( max( float( 1 ).sub( r2.cos() ), 1e-4 ) );
	return saturate( x.mul( x ).mul( float( 3 ).sub( x.mul( 2 ) ) ).mul( min( cap, 1 ) ) );

} );

// Open sky around a direction, blended from the nineteen directions stored on the
// vertices by tools/visibility.mjs. `k` sets how sharply it picks.
const EL = 15 * Math.PI / 180, CE = Math.cos( EL ), SE = Math.sin( EL ), Q = Math.SQRT1_2;
const C1 = Math.cos( Math.PI / 8 ), S1 = Math.sin( Math.PI / 8 );
const openSky = Fn( ( [ a0, a1, b0, b1, dome, dir, k ] ) => {

	// compass points every 45 degrees from +Z through +X, then the same turned by 22.5
	const x = dir.x.mul( CE ), z = dir.z.mul( CE ), up = dir.y.mul( SE ).sub( 1 );
	const a = vec4( z, x.add( z ).mul( Q ), x, x.sub( z ).mul( Q ) );
	const b = vec4( x.mul( S1 ).add( z.mul( C1 ) ), x.mul( C1 ).add( z.mul( S1 ) ), x.mul( C1 ).sub( z.mul( S1 ) ), x.mul( S1 ).sub( z.mul( C1 ) ) );
	const wa0 = exp2( a.add( up ).mul( k ) ).toVar(), wa1 = exp2( a.negate().add( up ).mul( k ) ).toVar();
	const wb0 = exp2( b.add( up ).mul( k ) ).toVar(), wb1 = exp2( b.negate().add( up ).mul( k ) ).toVar();
	// the dome has only three directions, so they reach wider
	const wd = exp2( vec3( dir.y, dir.y.add( dir.z ).mul( Q ), dir.y.sub( dir.z ).mul( Q ) ).sub( 1 ).mul( k.mul( .45 ) ) ).toVar();
	const one = vec4( 1 );
	const total = dot( wa0.add( wa1 ).add( wb0 ).add( wb1 ), one ).add( dot( wd, one.xyz ) );
	const mean = dot( wa0, a0 ).add( dot( wa1, a1 ) ).add( dot( wb0, b0 ) ).add( dot( wb1, b1 ) ).add( dot( wd, dome.xyz ) ).div( total ).toVar();
	const square = dot( wa0, a0.mul( a0 ) ).add( dot( wa1, a1.mul( a1 ) ) ).add( dot( wb0, b0.mul( b0 ) ) ).add( dot( wb1, b1.mul( b1 ) ) )
		.add( dot( wd, dome.xyz.mul( dome.xyz ) ) ).div( total );
	// Where neighbouring directions disagree, the edge of an obstacle runs between them.
	// The banks are so much brighter than the bodywork that a leak reads worse than a gap.
	return mean.sub( sqrt( square.sub( mean.mul( mean ) ).max( 0 ) ).mul( .55 ) ).max( 0 );

} );

class StudioLight extends LightingNode {

	static get type() {

		return 'StudioLight';

	}

	constructor( env, ground ) {

		super();
		this.env = env;
		this.ground = ground;

	}

	setup( builder ) {

		const l = attribute( 'light', 'vec4' );
		const irr = varying( l.x.mul( l.x ).mul( 4 ) );
		const ao = varying( l.y.mul( l.y ) );
		const bent = normalize( varying( octDecode( l.zw.mul( 2 ).sub( 1 ) ) ) );
		const nibbles = ( name ) => {

			const q = attribute( name, 'vec4' ).mul( 255 ).round(), high = q.div( 16 ).floor();
			return [ varying( high.div( 15 ) ), varying( q.sub( high.mul( 16 ) ).div( 15 ) ) ];

		};

		const [ a0, b0 ] = nibbles( 'ring0' ), [ a1, b1 ] = nibbles( 'ring1' ), dome = varying( attribute( 'dome', 'vec4' ) );
		// above the horizon trust the stored directions, below it the average opening
		const visible = ( dir, r, k ) => mix( openSky( a0, a1, b0, b1, dome, dir, float( k ) ), coneOcclusion( ao, bent, dir, r ), smoothstep( .06, - .10, dir.y ) );

		const reflected = ( n, r ) => pow4( r ).mix( positionViewDirection.negate().reflect( n ), n )
			.normalize().transformDirection( cameraWorldMatrix );

		const studio = ( dir, r ) => {

			const below = smoothstep( r.mul( .35 ).add( .02 ), r.mul( - .35 ).sub( .02 ), dir.y );
			// rays that head down see the studio a second time, mirrored in the floor
			const up = normalize( vec3( dir.x, abs( dir.y ), dir.z ) );
			const seen = mix( r, max( r, STUDIO.floorRoughness ), below );
			const sky = pmremTexture( this.env ).context( { getUV: () => up, getTextureLevel: () => seen } )
				.mul( studioUniforms.envLevel ).toVar();
			// where a downward ray lands on the floor
			const t = positionWorld.y.max( 0 ).div( max( dir.y.negate(), .02 ) );
			const hit = positionWorld.xz.add( dir.xz.mul( t ) );
			const shade = groundLight( this.ground, hit, t.mul( r.mul( r ).mul( 1.6 ).add( .02 ) ) );
			const sheen = floorSheen( max( dir.y.negate(), .02 ), float( STUDIO.floorRoughness ) ).mul( floorGloss( hit ) );
			const floor = sky.mul( sheen ).add( floorFalloff( hit ).mul( studioUniforms.floorLevel ) ).mul( shade );
			return mix( sky, floor, below );

		};

		const context = builder.context;
		// what a blocked reflection sees instead: other dark, dimly lit parts of the car
		const occluder = irr.mul( .045 );

		const dir = reflected( normalView, roughness ).toVar();
		const seen = visible( dir, roughness, 14 );
		context.radiance.addAssign( mix( vec3( occluder ), studio( dir, roughness ), seen ) );
		context.iblIrradiance.addAssign( vec3( irr.mul( Math.PI ).mul( studioUniforms.envLevel ) ) );

		const coat = context.lightingModel.clearcoatRadiance;
		if ( coat ) {

			const cdir = reflected( clearcoatNormalView, clearcoatRoughness ).toVar();
			const cseen = smoothstep( .42, .95, visible( cdir, clearcoatRoughness, 46 ) );
			coat.addAssign( mix( vec3( occluder ), studio( cdir, clearcoatRoughness ), cseen ) );

		}

	}

}

export class StudioMaterial extends MeshPhysicalNodeMaterial {

	static get type() {

		return 'StudioMaterial';

	}

	constructor( params, env, ground ) {

		super( params );
		this.studioEnv = env;
		this.studioGround = ground;

	}

	setupSpecular() {

		super.setupSpecular();
		// Light bends towards the normal inside lacquer, so the layer underneath never
		// meets it at a glancing angle. Without this the split-sum lookup greys the paint.
		if ( this.clearcoat > .6 ) specularF90.mulAssign( .4 );

	}

	setupEnvironment() {

		return new StudioLight( this.studioEnv, this.studioGround );

	}

}
