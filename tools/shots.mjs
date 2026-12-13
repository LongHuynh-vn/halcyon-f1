// Captures views of the running page.
//
//   node tools/shots.mjs --out DIR [--views hero,side] [--size 1920x1080] [--dpr 1] [--clean]
//                        [--still SAMPLES] [--url http://localhost:5183/] [--webgl] [--eval "js"]
//                        [--cam "ex,ey,ez,tx,ty,tz[,fov]"] [--name file] [--swap "asset=/local/file"]
import { mkdir, readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { launch, watch } from './browser.mjs';

const arg = ( k, d ) => {

	const i = process.argv.indexOf( '--' + k );
	return i < 0 ? d : ( process.argv[ i + 1 ]?.startsWith( '--' ) || process.argv[ i + 1 ] === undefined ? true : process.argv[ i + 1 ] );

};

const [ W, H ] = arg( 'size', '1920x1080' ).split( 'x' ).map( Number );
const out = arg( 'out', 'screenshots' ), dpr = Number( arg( 'dpr', 1 ) ), samples = arg( 'still', false );
const url = new URL( arg( 'url', 'http://localhost:5183/' ) );
url.searchParams.set( 'dpr', dpr );
if ( arg( 'webgl', false ) ) url.searchParams.set( 'webgl', '1' );

await mkdir( out, { recursive: true } );
const browser = await launch( W, H, dpr );
const page = await browser.newPage(), problems = watch( page );

// --swap "studio.hdr=/tmp/other.hdr" serves a local file in place of an asset, for comparing variants
if ( arg( 'swap', false ) ) {

	const [ from, to ] = arg( 'swap' ).split( '=' );
	const body = await readFile( to );
	await page.setRequestInterception( true );
	page.on( 'request', ( r ) => r.url().includes( from ) ? r.respond( { status: 200, contentType: 'application/octet-stream', body } ) : r.continue() );

}

const t0 = Date.now();
await page.goto( url.href, { waitUntil: 'load' } );
await page.waitForFunction( 'window.halcyon || document.body.classList.contains("failed")', { timeout: 180000 } );
if ( await page.evaluate( 'document.body.classList.contains("failed")' ) ) {

	console.log( 'FAILED:', await page.evaluate( 'document.getElementById("error-title").textContent + " / " + document.getElementById("error-text").textContent' ) );
	console.log( problems.join( '\n' ) );
	await browser.close();
	process.exit( 1 );

}

console.log( `loaded in ${( ( Date.now() - t0 ) / 1000 ).toFixed( 1 )}s`, JSON.stringify( await page.evaluate( '({ ...halcyon.stats })' ) ) );
if ( arg( 'clean', false ) ) await page.addStyleTag( { content: '#mark,#tools,#status,#toast,#hint{display:none!important}' } );
if ( arg( 'eval', false ) ) await page.evaluate( arg( 'eval' ) );

const shoot = async ( name ) => {

	if ( samples ) {

		const s0 = Date.now();
		await page.evaluate( 'halcyon.still.on || halcyon.setStill( true )' );
		await page.waitForFunction( `halcyon.still.failed || halcyon.still.obj?.ready && ! halcyon.still.obj.stale && halcyon.still.fade >= 1 && halcyon.still.obj.shown >= ${Number( samples )}`, { timeout: 800000, polling: 250 } );
		console.log( `  ${name}: ${await page.evaluate( 'halcyon.still.obj?.shown' )} spp in ${( ( Date.now() - s0 ) / 1000 ).toFixed( 1 )}s`, await page.evaluate( 'halcyon.still.failed' ) ? 'FAILED' : '' );

	} else {

		await page.waitForFunction( 'halcyon.frame.settled && ! halcyon.rig.tween', { timeout: 60000 } );

	}

	await new Promise( ( r ) => setTimeout( r, 120 ) );
	await page.screenshot( { path: join( out, name + '.png' ) } );

};

const cam = arg( 'cam', false );
if ( cam ) {

	const c = cam.split( ',' ).map( Number );
	await page.evaluate( ( c ) => {

		const { rig } = window.halcyon;
		rig.touched = true;
		rig.camera.position.set( c[ 0 ], c[ 1 ], c[ 2 ] );
		rig.controls.target.set( c[ 3 ], c[ 4 ], c[ 5 ] );
		if ( c[ 6 ] ) rig.camera.fov = c[ 6 ], rig.camera.updateProjectionMatrix();
		rig.controls.update();
		window.halcyon.wake();

	}, c );
	await new Promise( ( r ) => setTimeout( r, 600 ) );
	await shoot( arg( 'name', 'cam' ) );

} else for ( const v of arg( 'views', 'hero' ).split( ',' ) ) {

	await page.evaluate( ( v ) => window.halcyon.rig.go( v, true ), v );
	await new Promise( ( r ) => setTimeout( r, 500 ) );
	await shoot( v );

}

console.log( problems.length ? 'console problems:\n' + [ ...new Set( problems ) ].slice( 0, 20 ).join( '\n' ) : 'console clean' );
await browser.close();
