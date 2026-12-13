// Frame graph.
//
//   live      mirror -> scene (4x MSAA) -> running average -> bloom + grade
//   still     path-traced accumulation, cross-faded over the live image
//
// While the camera rests, the live view keeps adding sub-pixel jittered frames
// to the average, which supersamples edges and settles the floor blur. After
// SETTLE frames nothing is drawn until something changes.
import { HalfFloatType, NodeMaterial, QuadMesh, RenderTarget, Vector2 } from 'three/webgpu';
import {
	Fn, acesFilmicToneMapping, dot, float, fract, length, mix, screenCoordinate, screenUV, smoothstep, sRGBTransferOETF, texture,
	uniform, vec2, vec3, vec4
} from 'three/tsl';
import { bloom } from 'three/addons/tsl/display/BloomNode.js';
import { STUDIO } from './look.js';
import { floorUniforms } from './studio.js';

export const SETTLE = 40;

const halton = ( i, b ) => {

	let f = 1, r = 0;
	for ( ; i > 0; i = Math.floor( i / b ) ) f /= b, r += f * ( i % b );
	return r;

};

const target = ( opt = {} ) => new RenderTarget( 4, 4, { type: HalfFloatType, depthBuffer: false, ...opt } );

export class Frame {

	constructor( renderer, mirror ) {

		this.renderer = renderer;
		this.mirror = mirror;
		this.size = new Vector2();
		this.scene = target( { depthBuffer: true, samples: 4 } );
		this.avg = [ target(), target() ];
		this.trace = target();
		this.k = 0;
		this.count = 0;
		this.quad = new QuadMesh();

		// running average
		this.newest = texture( this.scene.texture );
		this.history = texture( this.avg[ 0 ].texture );
		this.weight = uniform( 1 );
		this.mixer = new NodeMaterial();
		this.mixer.fragmentNode = vec4( mix( this.history.sample( screenUV ), this.newest.sample( screenUV ), this.weight ).rgb, 1 );

		// live / still composite
		this.out = target();
		this.live = texture( this.avg[ 0 ].texture );
		this.still = texture( this.trace.texture );
		this.fade = uniform( 0 );
		this.blend = new NodeMaterial();
		this.blend.fragmentNode = vec4( mix( this.live.sample( screenUV ).rgb, this.still.sample( screenUV ).rgb, this.fade ), 1 );

		// grade
		this.exposure = uniform( STUDIO.exposure );
		this.bloom = bloom( texture( this.out.texture ), .05, .5, 1.7 );
		this.grade = new NodeMaterial();
		this.grade.fragmentNode = Fn( () => {

			const c = texture( this.out.texture, screenUV ).rgb.add( this.bloom.rgb ).toVar();
			// lens falloff, strongest in the corners
			const p = screenUV.sub( .5 ).mul( vec2( 1.0, .82 ) );
			c.mulAssign( mix( float( 1 ), float( .74 ), smoothstep( .28, .86, length( p ) ) ) );
			const t = acesFilmicToneMapping( c, this.exposure );
			// keep some of the paint's own saturation in the highlights
			const g = dot( t, vec3( .2126, .7152, .0722 ) );
			const s = mix( vec3( g ), t, 1.06 ).clamp( 0, 1 );
			const e = sRGBTransferOETF( s );
			// one LSB of noise stops the backdrop gradient from banding
			const n = fract( dot( screenCoordinate.xy, vec2( .75487766, .56984029 ) ).mul( 1.0 ) );
			const n2 = fract( n.add( fract( screenCoordinate.x.mul( .36787944 ).add( screenCoordinate.y.mul( 7.2973525 ) ).sin().mul( 43758.5453 ) ) ) );
			return vec4( e.add( n2.sub( .5 ).div( 255 ) ), 1 );

		} )();

	}

	resize( w, h ) {

		if ( this.size.x === w && this.size.y === h ) return false;
		this.size.set( w, h );
		for ( const t of [ this.scene, ...this.avg, this.trace, this.out ] ) t.setSize( w, h );
		this.mirror.resize( w, h );
		floorUniforms.mirrorSize.value.copy( this.mirror.size );
		this.count = 0;
		return true;

	}

	reset() {

		this.count = 0;

	}

	get settled() {

		return this.count >= SETTLE;

	}

	pass( material, rt ) {

		this.renderer.setRenderTarget( rt );
		this.quad.material = material;
		this.quad.render( this.renderer );
		this.renderer.setRenderTarget( null );

	}

	// one more live sample
	sample( scene, camera ) {

		const { renderer, size } = this, i = this.count;
		const jx = i ? halton( i, 2 ) - .5 : 0, jy = i ? halton( i, 3 ) - .5 : 0;
		camera.setViewOffset( size.x, size.y, jx, jy, size.x, size.y );
		camera.updateProjectionMatrix();
		floorUniforms.seed.value = i;
		floorUniforms.near.value = camera.near;
		floorUniforms.far.value = camera.far;
		floorUniforms.tanHalf.value = Math.tan( camera.fov * Math.PI / 360 ) / camera.zoom;

		this.mirror.render( renderer, scene, camera );
		renderer.setRenderTarget( this.scene );
		renderer.render( scene, camera );
		renderer.setRenderTarget( null );
		camera.clearViewOffset();
		camera.updateProjectionMatrix();

		const next = 1 - this.k;
		this.history.value = this.avg[ this.k ].texture;
		this.weight.value = 1 / ( i + 1 );
		this.pass( this.mixer, this.avg[ next ] );
		this.k = next;
		this.count ++;

	}

	present( still = 0 ) {

		this.live.value = this.avg[ this.k ].texture;
		this.fade.value = still;
		this.pass( this.blend, this.out );
		this.pass( this.grade, null );

	}

}
