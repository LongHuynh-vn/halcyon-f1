// Directional visibility, ray cast per vertex.
//
// The live view mirrors a few long light banks in the lacquer. Whether a given
// spot can actually see a bank, or has a wheel or a wing in the way, is stored
// on the vertices as open sky in nineteen directions:
//
//   _RING0, _RING1   sixteen compass points, 15 degrees above the horizon, where
//                    the side, front and rear banks sit. Two per byte: multiples
//                    of 45 degrees in the high nibble, those plus 22.5 in the low
//   _DOME            straight up, up and forwards, up and rearwards (u8 x4)
//
// Runs on the CPU with three-mesh-bvh across worker threads.
import { availableParallelism } from 'node:os';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { BufferAttribute, BufferGeometry, DoubleSide, Ray, Vector3 } from 'three';
import { CENTER, MeshBVH } from 'three-mesh-bvh';

const RAYS = 12, CONE = 10 * Math.PI / 180, LIFT = .20, OFFSET = .0016;
const EL = 15 * Math.PI / 180, S = Math.SQRT1_2, RING = 16;

// three.js axes: +X driver's left, +Y up, +Z towards the nose
export const DIRECTIONS = [
	...Array.from( { length: RING }, ( _, k ) => k * 2 * Math.PI / RING ).map( ( a ) => [ Math.sin( a ) * Math.cos( EL ), Math.sin( EL ), Math.cos( a ) * Math.cos( EL ) ] ),
	[ 0, 1, 0 ], [ 0, S, S ], [ 0, S, - S ]
];
const K = DIRECTIONS.length;

if ( ! isMainThread && workerData?.visibility ) {

	const { bvh, position, index, P, N, out, next, count } = workerData.visibility;
	const g = new BufferGeometry();
	g.setAttribute( 'position', new BufferAttribute( position, 3 ) );
	g.setIndex( new BufferAttribute( index, 1 ) );
	const tree = MeshBVH.deserialize( bvh, g );
	const ray = new Ray(), d = new Vector3(), t = new Vector3(), b = new Vector3();
	const cursor = new Int32Array( next ), V = new Float32Array( out );
	const STEP = 512;

	for ( ;; ) {

		const from = Atomics.add( cursor, 0, STEP );
		if ( from >= count ) break;
		for ( let i = from; i < Math.min( count, from + STEP ); i ++ ) {

			const nx = N[ i * 3 ], ny = N[ i * 3 + 1 ], nz = N[ i * 3 + 2 ];
			ray.origin.set( P[ i * 3 ] + nx * OFFSET, P[ i * 3 + 1 ] + ny * OFFSET, P[ i * 3 + 2 ] + nz * OFFSET );
			const spin = ( Math.sin( i * 12.9898 ) * 43758.5453 % 1 ) * Math.PI * 2;
			for ( let k = 0; k < K; k ++ ) {

				d.fromArray( DIRECTIONS[ k ] );
				// a direction behind the surface is judged by its nearest neighbour just above it
				const up = d.x * nx + d.y * ny + d.z * nz;
				if ( up < LIFT ) d.x += nx * ( LIFT - up ), d.y += ny * ( LIFT - up ), d.z += nz * ( LIFT - up ), d.normalize();
				t.set( Math.abs( d.y ) < .9 ? 0 : 1, Math.abs( d.y ) < .9 ? 1 : 0, 0 ).cross( d ).normalize();
				b.crossVectors( d, t );
				let open = 0;
				for ( let r = 0; r < RAYS; r ++ ) {

					const a = r * 2.39996 + spin, q = Math.sqrt( ( r + .5 ) / RAYS ) * Math.tan( CONE );
					const x = Math.cos( a ) * q, y = Math.sin( a ) * q;
					ray.direction.set( d.x + t.x * x + b.x * y, d.y + t.y * x + b.y * y, d.z + t.z * x + b.z * y ).normalize();
					if ( ! tree.raycastFirst( ray, DoubleSide ) ) open ++;

				}

				V[ i * K + k ] = open / RAYS;

			}

		}

	}

	parentPort.postMessage( 'done' );

}

const shared = ( A, n ) => new A( new SharedArrayBuffer( n * A.BYTES_PER_ELEMENT ) );

export async function bakeVisibility( doc, seeThrough = [ 'polycarbonate' ] ) {

	const prims = doc.getRoot().listMeshes().flatMap( ( m ) => m.listPrimitives() );
	let nv = 0, ni = 0;
	for ( const p of prims ) nv += p.getAttribute( 'POSITION' ).getCount(), ni += p.getIndices().getCount();
	const pos = shared( Float32Array, nv * 3 ), nrm = new Float32Array( nv * 3 ), all = new Uint32Array( ni );
	let v = 0, e = 0, solid = [];
	const spans = [];
	for ( const p of prims ) {

		const a = p.getAttribute( 'POSITION' ).getArray(), n = p.getAttribute( 'NORMAL' ).getArray(), f = p.getIndices().getArray();
		pos.set( a, v * 3 );
		nrm.set( n, v * 3 );
		for ( let i = 0; i < f.length; i ++ ) all[ e + i ] = f[ i ] + v;
		if ( ! seeThrough.includes( p.getMaterial().getName() ) ) solid.push( [ e, f.length ] );
		spans.push( [ p, v, a.length / 3 ] );
		v += a.length / 3;
		e += f.length;

	}

	const index = shared( Uint32Array, solid.reduce( ( s, r ) => s + r[ 1 ], 0 ) );
	let o = 0;
	for ( const [ from, n ] of solid ) index.set( all.subarray( from, from + n ), o ), o += n;

	// vertices that share a place and a direction count as one
	const group = new Uint32Array( nv ), seen = new Map();
	let count = 0;
	for ( let i = 0; i < nv; i ++ ) {

		const key = `${Math.round( pos[ i * 3 ] * 5e4 )},${Math.round( pos[ i * 3 + 1 ] * 5e4 )},${Math.round( pos[ i * 3 + 2 ] * 5e4 )},${Math.round( nrm[ i * 3 ] * 4 )},${Math.round( nrm[ i * 3 + 1 ] * 4 )},${Math.round( nrm[ i * 3 + 2 ] * 4 )}`;
		let g = seen.get( key );
		if ( g === undefined ) seen.set( key, g = count ++ );
		group[ i ] = g;

	}

	seen.clear();
	const P = shared( Float32Array, count * 3 ), N = shared( Float32Array, count * 3 );
	for ( let i = 0; i < nv; i ++ ) for ( let k = 0; k < 3; k ++ ) P[ group[ i ] * 3 + k ] = pos[ i * 3 + k ], N[ group[ i ] * 3 + k ] += nrm[ i * 3 + k ];
	for ( let i = 0; i < count; i ++ ) {

		const l = Math.hypot( N[ i * 3 ], N[ i * 3 + 1 ], N[ i * 3 + 2 ] ) || 1;
		for ( let k = 0; k < 3; k ++ ) N[ i * 3 + k ] /= l;

	}

	const g = new BufferGeometry();
	g.setAttribute( 'position', new BufferAttribute( pos, 3 ) );
	g.setIndex( new BufferAttribute( index, 1 ) );
	const tree = new MeshBVH( g, { strategy: CENTER, targetLeafSize: 6, maxLeafSize: 6, useSharedArrayBuffer: true } );
	const bvh = MeshBVH.serialize( tree, { cloneBuffers: false } );
	const out = new SharedArrayBuffer( count * K * 4 ), next = new SharedArrayBuffer( 4 );
	await Promise.all( Array.from( { length: Math.max( 2, availableParallelism() - 2 ) }, () => new Promise( ( done, fail ) => {

		const w = new Worker( new URL( import.meta.url ), { workerData: { visibility: { bvh, position: pos, index: g.index.array, P, N, out, next, count } } } );
		w.on( 'message', () => done() );
		w.on( 'error', fail );

	} ) ) );

	// smooth along the surface, and let values creep into vertices buried in another part
	let V = new Float32Array( out );
	const edges = [];
	for ( let i = 0; i < all.length; i += 3 ) for ( let k = 0; k < 3; k ++ ) {

		const a = group[ all[ i + k ] ], b = group[ all[ i + ( k + 1 ) % 3 ] ];
		if ( a !== b && N[ a * 3 ] * N[ b * 3 ] + N[ a * 3 + 1 ] * N[ b * 3 + 1 ] + N[ a * 3 + 2 ] * N[ b * 3 + 2 ] > .8 ) edges.push( a, b );

	}

	const buried = new Uint8Array( count );
	for ( let i = 0; i < count; i ++ ) {

		let s = 0;
		for ( let k = 0; k < K; k ++ ) s += V[ i * K + k ];
		buried[ i ] = s === 0 ? 1 : 0;

	}

	for ( let round = 0; round < 5; round ++ ) {

		const sum = new Float32Array( count * K ), w = new Float32Array( count );
		for ( let i = 0; i < edges.length; i += 2 ) for ( let s = 0; s < 2; s ++ ) {

			const a = edges[ i + s ], b = edges[ i + 1 - s ];
			if ( round < 2 && buried[ b ] ) continue;
			for ( let k = 0; k < K; k ++ ) sum[ a * K + k ] += V[ b * K + k ];
			w[ a ] ++;

		}

		const R = new Float32Array( V );
		for ( let i = 0; i < count; i ++ ) {

			if ( ! w[ i ] ) continue;
			if ( round < 2 ) {

				if ( ! buried[ i ] ) continue;
				for ( let k = 0; k < K; k ++ ) R[ i * K + k ] = sum[ i * K + k ] / w[ i ];
				buried[ i ] = 2;

			} else for ( let k = 0; k < K; k ++ ) R[ i * K + k ] = .45 * V[ i * K + k ] + .55 * sum[ i * K + k ] / w[ i ];

		}

		for ( let i = 0; i < count; i ++ ) if ( buried[ i ] === 2 ) buried[ i ] = 0;
		V = R;

	}

	const buffer = doc.getRoot().listBuffers()[ 0 ];
	for ( const [ p, from, n ] of spans ) {

		const A = [ 0, 1, 2 ].map( ( set ) => {

			const q = new Uint8Array( n * 4 );
			for ( let i = 0; i < n; i ++ ) for ( let k = 0; k < 4; k ++ ) {

				const at = group[ from + i ] * K;
				if ( set < 2 ) {

					const d = at + ( set * 4 + k ) * 2;
					q[ i * 4 + k ] = Math.round( V[ d ] * 15 ) * 16 + Math.round( V[ d + 1 ] * 15 );

				} else q[ i * 4 + k ] = k < 3 ? Math.min( 255, Math.round( V[ at + RING + k ] * 32 ) * 8 ) : 255;

			}

			return doc.createAccessor().setType( 'VEC4' ).setArray( q ).setNormalized( true ).setBuffer( buffer );

		} );
		p.setAttribute( '_RING0', A[ 0 ] ).setAttribute( '_RING1', A[ 1 ] ).setAttribute( '_DOME', A[ 2 ] );

	}

	return { count, rays: count * K * RAYS };

}
