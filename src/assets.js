import { NoColorSpace, RepeatWrapping, SRGBColorSpace, TextureLoader } from 'three/webgpu';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { HDRLoader } from 'three/addons/loaders/HDRLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';

const BASE = import.meta.env.BASE_URL + 'assets/';

// rough transfer sizes, used only to weight the progress bar until headers arrive
const FILES = {
	model: [ 'halcyon.glb', 176e5 ],
	hdr: [ 'studio.hdr', 6e5 ]
};

const TILES = [ 'carbon_n', 'carbon_c', 'flake_n', 'rubber_n', 'metal_n', 'cloth_n', 'foam_n', 'floor_d' ];

async function download( path, estimate, report ) {

	let res;
	try {

		res = await fetch( BASE + path );

	} catch {

		throw new Error( `Could not reach “${path}”. Check the connection and that the page is served over http.` );

	}

	const type = res.headers.get( 'content-type' ) || '';
	if ( ! res.ok || type.includes( 'text/html' ) ) throw new Error( `“${path}” is missing (HTTP ${res.status}). Check that the assets folder is complete, then reload.` );

	const total = Number( res.headers.get( 'content-length' ) ) || estimate;
	if ( ! res.body ) {

		const b = await res.arrayBuffer();
		report( total, total );
		return b;

	}

	const reader = res.body.getReader(), parts = [];
	let got = 0;
	for ( ;; ) {

		const { done, value } = await reader.read();
		if ( done ) break;
		parts.push( value );
		got += value.length;
		report( got, Math.max( total, got ) );

	}

	const out = new Uint8Array( got );
	let o = 0;
	for ( const p of parts ) out.set( p, o ), o += p.length;
	return out.buffer;

}

export async function loadAssets( onProgress ) {

	const state = {};
	const tick = ( k ) => ( got, total ) => {

		state[ k ] = [ got, total ];
		let a = 0, b = 0;
		for ( const key in FILES ) {

			const s = state[ key ] || [ 0, FILES[ key ][ 1 ] ];
			a += s[ 0 ];
			b += s[ 1 ];

		}

		onProgress( a / b );

	};

	const loader = new TextureLoader();
	const texture = ( path ) => loader.loadAsync( BASE + path ).catch( () => {

		throw new Error( `Could not load “${path}”. Check that the assets folder is complete, then reload.` );

	} );

	const tiles = {};
	const jobs = TILES.map( async ( name ) => {

		const t = await texture( `tex/${name}.webp` );
		t.wrapS = t.wrapT = RepeatWrapping;
		t.colorSpace = name.endsWith( '_c' ) ? SRGBColorSpace : NoColorSpace;
		t.anisotropy = 12;
		tiles[ name ] = t;

	} );

	const [ glb, hdr, floor ] = await Promise.all( [
		download( ...FILES.model, tick( 'model' ) ),
		download( ...FILES.hdr, tick( 'hdr' ) ),
		texture( 'floor.png' ),
		...jobs
	] );

	floor.colorSpace = NoColorSpace;
	floor.anisotropy = 8;

	const gltf = await new GLTFLoader().setMeshoptDecoder( MeshoptDecoder ).parseAsync( glb, '' );
	const env = new HDRLoader().parse( hdr );

	return { gltf, env, floor, tiles };

}
