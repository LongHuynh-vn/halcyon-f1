// Turns the packed model into plain geometry plus two material sets: node
// materials with baked light for the live view, stock physical materials for
// the path tracer.
import {
	Box3, BufferAttribute, BufferGeometry, Color, Group, LinearSRGBColorSpace, Mesh, MeshPhysicalMaterial, Sphere, Vector2,
	Vector3
} from 'three/webgpu';
import { LOOK, UV_SPAN } from './look.js';
import { StudioMaterial } from './light.js';

const linear = ( c ) => new Color().setRGB( ...c, LinearSRGBColorSpace );

function unpack( geometry, matrix ) {

	const src = geometry.attributes, n = src.position.count;
	const P = new Float32Array( n * 3 ), N = new Float32Array( n * 3 ), T = new Float32Array( n * 2 );
	const v = new Vector3();
	for ( let i = 0; i < n; i ++ ) {

		v.fromBufferAttribute( src.position, i ).applyMatrix4( matrix );
		P[ i * 3 ] = v.x, P[ i * 3 + 1 ] = v.y, P[ i * 3 + 2 ] = v.z;
		v.fromBufferAttribute( src.normal, i ).normalize();
		N[ i * 3 ] = v.x, N[ i * 3 + 1 ] = v.y, N[ i * 3 + 2 ] = v.z;
		T[ i * 2 ] = src.uv.getX( i ), T[ i * 2 + 1 ] = src.uv.getY( i );

	}

	const g = new BufferGeometry();
	g.setAttribute( 'position', new BufferAttribute( P, 3 ) );
	g.setAttribute( 'normal', new BufferAttribute( N, 3 ) );
	g.setAttribute( 'uv', new BufferAttribute( T, 2 ) );
	for ( const name of [ 'light', 'ring0', 'ring1', 'dome' ] ) {

		const s = src[ '_' + name ], q = new Uint8Array( n * 4 );
		for ( let i = 0; i < n; i ++ ) for ( let k = 0; k < 4; k ++ ) q[ i * 4 + k ] = Math.round( s.getComponent( i, k ) * 255 );
		g.setAttribute( name, new BufferAttribute( q, 4, true ) );

	}

	g.setIndex( new BufferAttribute( new Uint32Array( geometry.index.array ), 1 ) );
	g.computeBoundingBox();
	g.computeBoundingSphere();
	return g;

}

function params( name, tiles, cache ) {

	const s = LOOK[ name ];
	if ( ! s ) throw new Error( `The model uses an unknown surface, “${name}”.` );
	const p = {
		color: linear( s.c ), metalness: s.m ?? 0, roughness: s.r ?? .5,
		clearcoat: s.cc ?? 0, clearcoatRoughness: s.cr ?? 0, specularIntensity: s.si ?? 1
	};
	if ( s.e ) p.emissive = linear( s.e ), p.emissiveIntensity = 1;
	const tile = ( id ) => {

		const [ a, b ] = Array.isArray( s.t ) ? s.t : [ s.t, s.t ];
		const key = `${id}:${a}:${b}`;
		if ( ! cache.has( key ) ) {

			const t = tiles[ id ].clone();
			t.repeat.set( UV_SPAN / a, UV_SPAN / b );
			t.needsUpdate = true;
			cache.set( key, t );

		}

		return cache.get( key );

	};

	if ( s.n ) p.normalMap = tile( s.n ), p.normalScale = new Vector2( s.ns, s.ns );
	if ( s.map ) p.map = tile( s.map );
	if ( s.clear ) p.transparent = true, p.opacity = s.clear, p.depthWrite = false;
	return p;

}

export function buildCar( gltf, env, ground, tiles ) {

	const live = new Group(), traced = new Group(), cache = new Map();
	live.name = 'car';
	gltf.scene.updateMatrixWorld( true );
	const box = new Box3();
	let triangles = 0;

	gltf.scene.traverse( ( o ) => {

		if ( ! o.isMesh ) return;
		const name = o.material.name;
		const g = unpack( o.geometry, o.matrixWorld );
		o.geometry.dispose();
		triangles += g.index.count / 3;
		box.union( g.boundingBox );
		const p = params( name, tiles, cache );
		const m = new Mesh( g, new StudioMaterial( p, env, ground ) );
		m.name = name;
		m.layers.enable( 1 );
		m.renderOrder = LOOK[ name ].clear ? 2 : 0;
		m.matrixAutoUpdate = false;
		live.add( m );

		// the tracer reorders the index while building its tree, so it gets its own copy
		const pg = new BufferGeometry();
		for ( const k of [ 'position', 'normal', 'uv' ] ) pg.setAttribute( k, g.attributes[ k ] );
		pg.setIndex( g.index.clone() );
		const pm = new MeshPhysicalMaterial( p );
		if ( LOOK[ name ].clear ) Object.assign( pm, { transparent: false, opacity: 1, transmission: 1, ior: 1.1, thickness: 0, color: new Color( .96, .98, .99 ) } );
		pm.name = name;
		const t = new Mesh( pg, pm );
		t.name = name;
		traced.add( t );

	} );

	return { live, traced, box, triangles, sphere: box.getBoundingSphere( new Sphere() ) };

}
