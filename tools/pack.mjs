// Prepares the raw Blender export for the web: directional visibility for the live
// reflections, cache-friendly vertex order, 16-bit positions, 14-bit normals and
// meshopt-encoded buffers.
import { readFile, stat } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS, EXTMeshoptCompression } from '@gltf-transform/extensions';
import { prune, quantize, reorder } from '@gltf-transform/functions';
import { MeshoptDecoder, MeshoptEncoder } from 'meshoptimizer';
import { bakeVisibility } from './visibility.mjs';

const ROOT = join( dirname( fileURLToPath( import.meta.url ) ), '..' );
const IN = join( ROOT, 'build/halcyon-raw.glb' ), OUT = join( ROOT, 'public/assets/halcyon.glb' );

await MeshoptEncoder.ready;
await MeshoptDecoder.ready;
const io = new NodeIO().registerExtensions( ALL_EXTENSIONS ).registerDependencies( {
	'meshopt.encoder': MeshoptEncoder, 'meshopt.decoder': MeshoptDecoder } );
const doc = await io.readBinary( new Uint8Array( await readFile( IN ) ) );

const t0 = Date.now();
const vis = await bakeVisibility( doc );
console.log( `visibility: ${( vis.rays / 1e6 ).toFixed( 0 )}M rays for ${vis.count} points in ${( ( Date.now() - t0 ) / 1000 ).toFixed( 1 )}s` );

await doc.transform(
	reorder( { encoder: MeshoptEncoder, target: 'size' } ),
	// 14-bit normals keep reflections smooth in the clearcoat
	quantize( { quantizePosition: 16, quantizeNormal: 14, quantizeTexcoord: 16, quantizationVolume: 'scene', cleanup: false } ),
	// drop the float originals, keep the custom light attribute
	prune( { keepAttributes: true, keepLeaves: true } )
);
// the FILTER method would squeeze normals into 8 bits, which shows up as ragged highlights on the paint
doc.createExtension( EXTMeshoptCompression ).setRequired( true )
	.setEncoderOptions( { method: EXTMeshoptCompression.EncoderMethod.QUANTIZE } );
await io.write( OUT, doc );

let v = 0, t = 0;
for ( const m of doc.getRoot().listMeshes() ) for ( const p of m.listPrimitives() ) {

	v += p.getAttribute( 'POSITION' ).getCount();
	t += p.getIndices().getCount() / 3;

}

const mb = async ( f ) => ( ( await stat( f ) ).size / 1e6 ).toFixed( 1 ) + ' MB';
console.log( `${doc.getRoot().listMeshes().length} meshes, ${v} vertices, ${t} triangles: ${await mb( IN )} -> ${await mb( OUT )}` );
