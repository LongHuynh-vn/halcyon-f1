// Generates every tiling surface texture used on the car. All of them are
// procedural and original; run `npm run textures` to rebuild public/assets/tex.
//
//   carbon_n / carbon_c   2x2 twill, four tows per tile
//   flake_n               metallic flake facets under the clearcoat
//   rubber_n              tyre surface grain
//   metal_n               fine turning marks
//   cloth_n               knitted fabric for the seat and harness
//   foam_n                soft pebbled cover for the headrest
//   floor_d               studio floor: grain, smudges, fine scratches
import { mkdir } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import sharp from 'sharp';

const OUT = join( dirname( fileURLToPath( import.meta.url ) ), '../public/assets/tex' );

const hash = ( x, y, s ) => {

	let h = ( x * 374761393 + y * 668265263 + s * 2147483647 ) | 0;
	h = Math.imul( h ^ ( h >>> 13 ), 1274126177 );
	h = Math.imul( h ^ ( h >>> 16 ), 2246822519 );
	return ( ( h ^ ( h >>> 13 ) ) >>> 0 ) / 4294967296;

};

const mod = ( a, n ) => ( ( a % n ) + n ) % n;
const lerp = ( a, b, t ) => a + ( b - a ) * t;
const ease = ( t ) => t * t * t * ( t * ( 6 * t - 15 ) + 10 );
const clamp = ( x, a = 0, b = 1 ) => Math.min( b, Math.max( a, x ) );

// value noise that repeats every `nx` by `ny` cells
function noise( u, v, nx, ny, seed ) {

	const x = u * nx, y = v * ny;
	const i = Math.floor( x ), j = Math.floor( y );
	const a = ease( x - i ), b = ease( y - j );
	const h = ( p, q ) => hash( mod( p, nx ), mod( q, ny ), seed );
	return lerp( lerp( h( i, j ), h( i + 1, j ), a ), lerp( h( i, j + 1 ), h( i + 1, j + 1 ), a ), b );

}

function fbm( u, v, nx, ny, seed, oct = 4, gain = .5 ) {

	let s = 0, a = 1, t = 0;
	for ( let o = 0; o < oct; o ++ ) {

		s += a * noise( u, v, nx << o, ny << o, seed + o * 17 );
		t += a;
		a *= gain;

	}

	return s / t;

}

// tangent-space normals from a tiling height function (units: texels)
function normals( n, height, strength ) {

	const H = new Float32Array( n * n );
	for ( let y = 0; y < n; y ++ ) for ( let x = 0; x < n; x ++ ) H[ y * n + x ] = height( ( x + .5 ) / n, ( y + .5 ) / n, x, y );
	const px = Buffer.alloc( n * n * 3 );
	for ( let y = 0; y < n; y ++ ) for ( let x = 0; x < n; x ++ ) {

		const dx = ( H[ y * n + mod( x + 1, n ) ] - H[ y * n + mod( x - 1, n ) ] ) * .5 * strength;
		// image rows run downwards while V runs up
		const dy = ( H[ mod( y - 1, n ) * n + x ] - H[ mod( y + 1, n ) * n + x ] ) * .5 * strength;
		writeNormal( px, ( y * n + x ) * 3, - dx, - dy, 1 );

	}

	return px;

}

function writeNormal( px, o, x, y, z ) {

	const l = Math.hypot( x, y, z );
	px[ o ] = Math.round( ( x / l * .5 + .5 ) * 255 );
	px[ o + 1 ] = Math.round( ( y / l * .5 + .5 ) * 255 );
	px[ o + 2 ] = Math.round( ( z / l * .5 + .5 ) * 255 );

}

async function save( name, px, n, channels = 3, opt = { nearLossless: true, quality: 70 } ) {

	const f = join( OUT, name + '.webp' );
	const r = await sharp( px, { raw: { width: n, height: n, channels } } ).webp( opt ).toFile( f );
	console.log( name.padEnd( 10 ), `${n}x${n}`, ( r.size / 1024 ).toFixed( 0 ) + ' KB' );

}

// ------------------------------------------------------------------ carbon --
// 2x2 twill: warp tow i passes over weft tow j when (i + j) mod 4 < 2.
function twill( n = 512 ) {

	const N = Buffer.alloc( n * n * 3 ), C = Buffer.alloc( n * n * 3 );
	const T = 4, cell = n / T;
	for ( let y = 0; y < n; y ++ ) for ( let x = 0; x < n; x ++ ) {

		const u = ( x + .5 ) / cell, v = ( y + .5 ) / cell;
		const i = Math.floor( u ), j = Math.floor( v );
		const warp = mod( i + j, 4 ) < 2;
		// across = position over the tow width, along = position in its two-cell float
		const across = ( warp ? u - i : v - j ) * 2 - 1;
		const start = warp ? mod( j + i, 4 ) : mod( i + j, 4 ) - 2;
		const along = ( ( start + ( warp ? v - j : u - i ) ) / 2 ) * 2 - 1;
		const tow = warp ? i : j + 9;
		// rounded tow with a flat crown; it dives under its neighbours at both ends
		const sx = Math.sign( across ) * Math.pow( Math.abs( across ), 2.6 ) * .62;
		const sy = Math.sign( along ) * Math.pow( Math.abs( along ), 5.0 ) * .75;
		// filaments: high frequency ridges that run along the tow
		const f = noise( ( warp ? u : v ) / T, ( warp ? v : u ) / T, 92, 6, 31 + tow * 7 ) - .5;
		const f2 = noise( ( warp ? u : v ) / T, ( warp ? v : u ) / T, 46, 3, 77 + tow * 3 ) - .5;
		const a = sx + f * .20 + f2 * .12;
		const nx = warp ? a : sy, ny = warp ? - sy : - a;
		writeNormal( N, ( y * n + x ) * 3, nx, ny, 1 );
		const gap = 1 - .55 * Math.pow( Math.abs( across ), 14 ) - .30 * Math.pow( Math.abs( along ), 12 );
		const tone = ( warp ? 1.0 : .80 ) * ( .93 + .14 * hash( tow, warp ? 1 : 2, 5 ) ) * ( 1 + f * .22 ) * gap;
		const c = Math.round( 255 * clamp( Math.pow( .80 * tone, 1 / 2.2 ) ) );
		C.fill( c, ( y * n + x ) * 3, ( y * n + x ) * 3 + 3 );

	}

	return [ N, C ];

}

// ------------------------------------------------------------------- flake --
function flakes( n = 512 ) {

	const px = Buffer.alloc( n * n * 3 );
	const cells = 168;
	// jittered Voronoi cells, each with one facet direction
	for ( let y = 0; y < n; y ++ ) for ( let x = 0; x < n; x ++ ) {

		const u = ( x + .5 ) / n * cells, v = ( y + .5 ) / n * cells;
		const i = Math.floor( u ), j = Math.floor( v );
		let best = 9, bi = 0, bj = 0;
		for ( let a = - 1; a <= 1; a ++ ) for ( let b = - 1; b <= 1; b ++ ) {

			const p = mod( i + a, cells ), q = mod( j + b, cells );
			const dx = i + a + hash( p, q, 1 ) - u, dy = j + b + hash( p, q, 2 ) - v;
			const d = dx * dx + dy * dy;
			if ( d < best ) best = d, bi = p, bj = q;

		}

		const on = hash( bi, bj, 3 ) < .62 ? 1 : .15;
		const t = Math.pow( hash( bi, bj, 4 ), 1.7 ) * .34 * on, f = hash( bi, bj, 5 ) * Math.PI * 2;
		writeNormal( px, ( y * n + x ) * 3, Math.cos( f ) * t, Math.sin( f ) * t, 1 );

	}

	return px;

}

// ------------------------------------------------------------------- floor --
function floor( n = 1024 ) {

	const px = Buffer.alloc( n * n * 3 );
	const lines = [];
	for ( let k = 0; k < 150; k ++ ) {

		const a = hash( k, 1, 9 ) * Math.PI, l = .03 + .12 * hash( k, 2, 9 ) ** 2;
		lines.push( { x: hash( k, 3, 9 ), y: hash( k, 4, 9 ), c: Math.cos( a ), s: Math.sin( a ), l, w: .25 + hash( k, 5, 9 ) * .5, i: .2 + .8 * hash( k, 6, 9 ) } );

	}

	const scratch = new Float32Array( n * n );
	for ( const s of lines ) {

		const steps = Math.ceil( s.l * n * 2 );
		const bend = ( hash( s.x * 1e4 | 0, 7, 9 ) - .5 ) * .5;
		for ( let t = 0; t < steps; t ++ ) {

			const k = t / steps - .5, b = bend * k * k * s.l;
			const x = ( s.x + s.c * k * s.l - s.s * b ) * n, y = ( s.y + s.s * k * s.l + s.c * b ) * n;
			const i = mod( Math.round( x ), n ), j = mod( Math.round( y ), n );
			scratch[ j * n + i ] = Math.max( scratch[ j * n + i ], s.i * ( 1 - 4 * k * k ) );

		}

	}

	for ( let y = 0; y < n; y ++ ) for ( let x = 0; x < n; x ++ ) {

		const u = ( x + .5 ) / n, v = ( y + .5 ) / n, o = ( y * n + x ) * 3;
		px[ o ] = Math.round( 255 * fbm( u, v, 64, 64, 3, 4, .62 ) );
		px[ o + 1 ] = Math.round( 255 * clamp( .5 + ( fbm( u + .08 * fbm( u, v, 5, 5, 11 ), v, 4, 4, 8, 5, .55 ) - .5 ) * 1.9 ) );
		px[ o + 2 ] = Math.round( 255 * scratch[ y * n + x ] );

	}

	return px;

}

await mkdir( OUT, { recursive: true } );
const [ cn, cc ] = twill();
await save( 'carbon_n', cn, 512 );
await save( 'carbon_c', cc, 512, 3, { quality: 90 } );
await save( 'flake_n', flakes(), 512 );
await save( 'rubber_n', normals( 512, ( u, v ) =>
	fbm( u, v, 96, 96, 21, 3, .6 ) * 1.0 + .7 * Math.pow( fbm( u, v, 40, 14, 55, 2 ), 3 ), 3.4 ), 512 );
await save( 'metal_n', normals( 512, ( u, v ) =>
	noise( u, v, 4, 256, 61 ) * .8 + noise( u, v, 9, 128, 62 ) * .6 + noise( u, v, 64, 64, 63 ) * .12, .62 ), 512 );
await save( 'cloth_n', normals( 256, ( u, v ) => {

	const a = Math.sin( u * Math.PI * 2 * 24 ) * Math.sin( v * Math.PI * 2 * 24 );
	const b = Math.abs( Math.sin( ( u + v ) * Math.PI * 2 * 24 ) );
	return a * .9 + b * .6 + noise( u, v, 64, 64, 4 ) * .7;

}, 1.1 ), 256 );
await save( 'foam_n', normals( 512, ( u, v ) =>
	Math.pow( Math.abs( fbm( u, v, 48, 48, 91, 2, .5 ) - .5 ) * 2, .6 ) * 1.2 + fbm( u, v, 128, 128, 92, 2 ) * .4, 1.6 ), 512 );
await save( 'floor_d', floor(), 1024, 3, { quality: 88 } );
