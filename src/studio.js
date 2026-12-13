// Floor, backdrop and floor reflection for the live view, with matching
// counterparts for the path tracer.
import {
	BackSide, CircleGeometry, DataTexture, DataUtils, DepthTexture, EquirectangularReflectionMapping, HalfFloatType,
	LinearFilter, LinearMipmapLinearFilter, LinearSRGBColorSpace, Mesh, MeshBasicNodeMaterial, MeshPhysicalMaterial,
	PerspectiveCamera, RenderTarget, RGBAFormat, SphereGeometry, Vector2, Vector3
} from 'three/webgpu';
import {
	Fn, If, Loop, cameraPosition, cos, float, fract, interleavedGradientNoise, length, mix, normalize, perspectiveDepthToViewZ,
	pmremTexture, positionView, positionWorld, reflect, saturate, screenCoordinate, screenUV, select, sin, smoothstep, sqrt,
	texture, uniform, vec2, vec3, vec4
} from 'three/tsl';
import { STUDIO } from './look.js';
import { floorFalloff, floorGloss, floorSheen, groundLight, studioUniforms } from './light.js';

// --------------------------------------------------------------- backdrop --

const HORIZON = vec3( ...STUDIO.horizon ), ZENITH = vec3( ...STUDIO.zenith );

// seamless paper: light where it meets the floor, falling off overhead
const backdropNode = ( y ) => mix( HORIZON, ZENITH, smoothstep( - .02, .62, y ).pow( .72 ) );

function backdropValue( y ) {

	let t = Math.min( 1, Math.max( 0, ( y + .02 ) / .64 ) );
	t = Math.pow( t * t * ( 3 - 2 * t ), .72 );
	return STUDIO.horizon.map( ( h, i ) => h + ( STUDIO.zenith[ i ] - h ) * t );

}

export function makeBackdrop() {

	const m = new MeshBasicNodeMaterial( { side: BackSide, depthWrite: false } );
	m.colorNode = backdropNode( normalize( positionWorld.sub( cameraPosition ) ).y );
	const mesh = new Mesh( new SphereGeometry( 60, 48, 32 ), m );
	mesh.renderOrder = - 10;
	mesh.frustumCulled = false;
	return mesh;

}

export function backdropTexture() {

	const w = 8, h = 512, d = new Uint16Array( w * h * 4 );
	for ( let j = 0; j < h; j ++ ) {

		const c = backdropValue( Math.sin( ( ( j + .5 ) / h - .5 ) * Math.PI ) );
		for ( let i = 0; i < w; i ++ ) {

			for ( let k = 0; k < 3; k ++ ) d[ ( j * w + i ) * 4 + k ] = DataUtils.toHalfFloat( c[ k ] );
			d[ ( j * w + i ) * 4 + 3 ] = DataUtils.toHalfFloat( 1 );

		}

	}

	const t = new DataTexture( d, w, h, RGBAFormat, HalfFloatType );
	t.mapping = EquirectangularReflectionMapping;
	t.colorSpace = LinearSRGBColorSpace;
	t.minFilter = t.magFilter = LinearFilter;
	t.needsUpdate = true;
	return t;

}

// ----------------------------------------------------------------- mirror --

// Renders the car upside down through the floor. Colour carries coverage in
// alpha; depth gives the height of whatever is being reflected.
export class FloorMirror {

	constructor( scale = .5 ) {

		this.scale = scale;
		this.camera = new PerspectiveCamera();
		this.camera.layers.set( 1 );
		this.target = new RenderTarget( 4, 4, { type: HalfFloatType, generateMipmaps: true, minFilter: LinearMipmapLinearFilter, samples: 0 } );
		this.target.depthTexture = new DepthTexture( 4, 4 );
		this.size = new Vector2();

	}

	resize( w, h ) {

		const a = Math.max( 4, Math.round( w * this.scale ) ), b = Math.max( 4, Math.round( h * this.scale ) );
		if ( a !== this.size.x || b !== this.size.y ) {

			this.size.set( a, b );
			this.target.setSize( a, b );

		}

	}

	render( renderer, scene, camera ) {

		const c = this.camera;
		const pos = new Vector3().setFromMatrixPosition( camera.matrixWorld );
		const ahead = new Vector3( 0, 0, - 1 ).transformDirection( camera.matrixWorld );
		const up = new Vector3( 0, 1, 0 ).transformDirection( camera.matrixWorld );
		c.coordinateSystem = camera.coordinateSystem;
		c.position.set( pos.x, - pos.y, pos.z );
		c.up.set( up.x, - up.y, up.z );
		c.lookAt( pos.x + ahead.x, - pos.y - ahead.y, pos.z + ahead.z );
		c.near = camera.near;
		c.far = camera.far;
		c.updateMatrixWorld();
		// a reflected view is mirrored left to right, so flip the sub-pixel jitter too
		c.projectionMatrix.copy( camera.projectionMatrix );
		c.projectionMatrix.elements[ 8 ] *= - 1;
		c.projectionMatrixInverse.copy( c.projectionMatrix ).invert();
		renderer.setRenderTarget( this.target );
		renderer.render( scene, c );
		renderer.setRenderTarget( null );

	}

}

// ------------------------------------------------------------------ floor --

export const floorUniforms = { seed: uniform( 0 ), mirrorSize: uniform( new Vector2( 1, 1 ) ), near: uniform( .1 ), far: uniform( 100 ), tanHalf: uniform( .2 ) };

export function makeFloor( env, ground, tiles, mirror ) {

	const m = new MeshBasicNodeMaterial();
	m.colorNode = Fn( () => {

		const xz = positionWorld.xz;
		const toEye = cameraPosition.sub( positionWorld );
		const dist = length( toEye );
		const v = toEye.div( dist );
		const nv = v.y.max( .02 );

		// grain, smudges and hairline scratches
		const d = texture( tiles.floor_d, xz.mul( .62 ) );
		const d2 = texture( tiles.floor_d, xz.mul( .173 ).add( .37 ) );
		const smudge = d.g.mul( .55 ).add( d2.g.mul( .45 ) );
		const rough = float( STUDIO.floorRoughness ).add( smudge.sub( .5 ).mul( .05 ) ).sub( d.b.mul( .04 ) );

		const light = groundLight( ground, xz );
		const pool = floorFalloff( xz );
		const base = studioUniforms.floorLevel.mul( light ).mul( pool ).mul( d.r.sub( .5 ).mul( .08 ).add( 1 ) )
			.mul( smudge.sub( .5 ).mul( .035 ).add( 1 ) );

		const spec = floorSheen( nv, rough ).mul( floorGloss( xz ) );

		const dir = reflect( v.negate(), vec3( 0, 1, 0 ) );
		const sky = pmremTexture( env ).context( { getUV: () => dir, getTextureLevel: () => rough } ).mul( studioUniforms.envLevel );

		// blurred reflection of the car: estimate how far above the floor the
		// reflected part is, then gather over a disc that grows with it
		const uv = vec2( screenUV.x.oneMinus(), screenUV.y );
		const viewDepth = positionView.z.negate();
		const aspect = floorUniforms.mirrorSize.x.div( floorUniforms.mirrorSize.y );
		// a GGX lobe tilts the reflection by twice the facet slope; half the light stays within 2a
		const spread = rough.mul( rough ).mul( 2 );
		const toUv = float( .5 ).div( floorUniforms.tanHalf );
		const phi = fract( interleavedGradientNoise( screenCoordinate.xy ).add( floorUniforms.seed.mul( .61803 ) ) ).mul( Math.PI * 2 );
		const polar = ( i, r ) => {

			const t = float( i ).mul( 2.39996 ).add( phi );
			return vec2( cos( t ), sin( t ) ).mul( r );

		};

		// Angular blur as seen from the eye: the lobe fans out over the stretch
		// from floor to car and is viewed across the whole path.
		const blurAt = ( p ) => {

			const z = perspectiveDepthToViewZ( texture( mirror.target.depthTexture, p ).r, floorUniforms.near, floorUniforms.far ).negate();
			const t = z.sub( viewDepth ).max( 0 );
			return t.div( z.max( .1 ) );

		};

		// towards grazing, a rough mirror smears along the line of sight
		const squash = vec2( nv.mul( .9 ).add( .10 ).div( aspect ), 1 );
		const reach = toUv.mul( spread ).mul( .22 );
		const acc = vec4( 0 ).toVar();
		const SEARCH = 5, TAPS = 10;
		// a coarse mip tells whether the car's reflection is anywhere near this pixel
		If( texture( mirror.target.texture, uv ).level( 7 ).a.greaterThan( 1e-4 ), () => {

			const sum = float( 0 ).toVar(), hits = float( 0 ).toVar();
			Loop( SEARCH, ( { i } ) => {

				const p = uv.add( polar( i, sqrt( float( i ).add( .35 ).div( SEARCH ) ) ).mul( reach ).mul( squash ) );
				const c = texture( mirror.target.texture, p ).level( 1 ).a;
				sum.addAssign( blurAt( p ).mul( c ) );
				hits.addAssign( c );

			} );
			const spreadSeen = select( hits.greaterThan( .01 ), sum.div( hits.max( .01 ) ), float( .12 ) );
			const radius = toUv.mul( spread ).mul( spreadSeen ).clamp( 0, .16 );
			const texels = radius.mul( floorUniforms.mirrorSize.y ).mul( .56 );
			Loop( TAPS, ( { i } ) => {

				// GGX slopes: dense in the middle with a long tail, each tap filtered to its spacing
				const u = float( i ).add( .5 ).div( TAPS );
				const r = sqrt( u.div( float( 1.07 ).sub( u ) ) );
				const p = uv.add( polar( i, r ).mul( radius ).mul( squash ) );
				acc.addAssign( texture( mirror.target.texture, p ).level( texels.mul( r.add( .35 ) ).max( 1 ).log2().clamp( 0, 7 ) ) );

			} );
			acc.divAssign( TAPS );

		} );

		const glow = mix( sky, vec3( 0 ), saturate( acc.a ) ).add( acc.rgb );
		const lit = vec3( base ).mul( float( 1 ).sub( spec ) ).add( glow.mul( spec ) );
		const far = length( xz.sub( vec2( ...STUDIO.centre ) ) );
		return mix( lit, backdropNode( v.y.negate() ), smoothstep( STUDIO.fadeStart, STUDIO.fadeEnd, far ) );

	} )();

	const mesh = new Mesh( new CircleGeometry( 40, 96 ), m );
	mesh.rotation.x = - Math.PI / 2;
	mesh.position.set( STUDIO.centre[ 0 ], 0, STUDIO.centre[ 1 ] );
	mesh.name = 'floor';
	return mesh;

}

// Path-traced floor: the same card with real reflections. Colour falls off with
// radius and the rim dissolves into the backdrop through an alpha map.
export function makeTracedFloor() {

	const n = 512, R = 16;
	const rgb = new Uint16Array( n * n * 4 ), a = new Uint8Array( n * n * 4 ), gloss = new Uint8Array( n * n * 4 );
	const smooth = ( x, p, q ) => {

		const t = Math.min( 1, Math.max( 0, ( x - p ) / ( q - p ) ) );
		return t * t * ( 3 - 2 * t );

	};

	for ( let j = 0; j < n; j ++ ) for ( let i = 0; i < n; i ++ ) {

		const x = ( ( i + .5 ) / n - .5 ) * 2 * R, z = ( ( j + .5 ) / n - .5 ) * 2 * R, o = ( j * n + i ) * 4;
		const pool = 1 + ( STUDIO.pool.edge - 1 ) * smooth( Math.hypot( x, z * .86 ), STUDIO.pool.near, STUDIO.pool.far );
		for ( let k = 0; k < 3; k ++ ) rgb[ o + k ] = DataUtils.toHalfFloat( pool );
		rgb[ o + 3 ] = DataUtils.toHalfFloat( 1 );
		const keep = 1 - smooth( Math.hypot( x, z ), STUDIO.fadeStart, STUDIO.fadeEnd );
		a[ o ] = a[ o + 1 ] = a[ o + 2 ] = Math.round( 255 * keep );
		a[ o + 3 ] = 255;
		gloss[ o + 3 ] = Math.round( 255 * ( 1 + ( STUDIO.gloss.edge - 1 ) * smooth( Math.hypot( x, z ), STUDIO.gloss.near, STUDIO.gloss.far ) ) );

	}

	const tex = ( data, type ) => {

		const t = new DataTexture( data, n, n, RGBAFormat, type );
		t.minFilter = t.magFilter = LinearFilter;
		t.needsUpdate = true;
		return t;

	};

	const f = STUDIO.floorAlbedo;
	const m = new MeshPhysicalMaterial( {
		roughness: STUDIO.floorRoughness, metalness: 0, specularIntensity: STUDIO.floorSpecular, specularIntensityMap: tex( gloss ),
		map: tex( rgb, HalfFloatType ), alphaMap: tex( a ), transparent: true
	} );
	m.color.setRGB( f, f, f * 1.01, LinearSRGBColorSpace );
	const g = new CircleGeometry( R, 96 );
	const mesh = new Mesh( g, m );
	mesh.rotation.x = - Math.PI / 2;
	mesh.position.set( STUDIO.centre[ 0 ], 0, STUDIO.centre[ 1 ] );
	return mesh;

}
