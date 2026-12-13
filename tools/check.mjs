// End-to-end check of the running page: loading, both back ends, framing at
// several window sizes, controls, error states and orbit speed.
//
//   npm run dev        (or npm run build && npm run preview)
//   npm run check -- [--url http://localhost:5183/] [--shots DIR]
import { mkdir } from 'node:fs/promises';
import { join } from 'node:path';
import { launch, watch } from './browser.mjs';

const arg = ( k, d ) => {

	const i = process.argv.indexOf( '--' + k );
	return i < 0 ? d : process.argv[ i + 1 ];

};

const URL_ = arg( 'url', 'http://localhost:5183/' ), SHOTS = arg( 'shots', null );
if ( SHOTS ) await mkdir( SHOTS, { recursive: true } );
let failed = 0;
const check = ( ok, text ) => {

	console.log( `  ${ok ? 'ok  ' : 'FAIL'} ${text}` );
	if ( ! ok ) failed ++;

};

const sleep = ( ms ) => new Promise( ( r ) => setTimeout( r, ms ) );
const shoot = ( page, name ) => SHOTS && page.screenshot( { path: join( SHOTS, name + '.png' ) } );
const open = async ( page, query = '' ) => {

	const t = Date.now();
	await page.goto( URL_ + query, { waitUntil: 'load' } );
	await page.waitForFunction( 'window.halcyon || document.body.classList.contains( "failed" )', { timeout: 120000 } );
	return ( Date.now() - t ) / 1000;

};

const settle = ( page ) => page.waitForFunction( 'window.halcyon && ! halcyon.rig.tween && halcyon.frame.settled', { timeout: 60000, polling: 100 } );
const pose = ( page ) => page.evaluate( '[ ...halcyon.camera.position, ...halcyon.rig.controls.target ]' );
const apart = ( a, b ) => Math.hypot( ...a.map( ( v, i ) => v - b[ i ] ) );

// ------------------------------------------------------------------- WebGPU --
{

	console.log( 'WebGPU' );
	const browser = await launch( 1440, 900 );
	const page = await browser.newPage(), problems = watch( page ), files = [];
	page.on( 'response', ( r ) => r.url().includes( '/assets/' ) && files.push( r.status() ) );
	const s = await open( page );
	const stats = await page.evaluate( '({ ...halcyon.stats })' );
	check( stats.backend === 'webgpu', `runs on WebGPU, ready in ${s.toFixed( 1 )}s with ${stats.triangles.toLocaleString( 'en' )} triangles` );
	check( files.length >= 11 && files.every( ( c ) => c < 400 ), `${files.length} asset requests, all answered` );
	await settle( page );
	await sleep( 1000 );
	check( await page.evaluate( '! document.getElementById( "loader" )' ), 'loading cover removed' );

	// the whole car stays in frame, and large, at every window size
	for ( const [ w, h, name ] of [ [ 1920, 1080, 'desktop' ], [ 1440, 900, 'laptop' ], [ 2560, 1080, 'ultrawide' ], [ 1024, 768, 'tablet landscape' ], [ 820, 1180, 'tablet portrait' ], [ 844, 390, 'phone landscape' ], [ 390, 844, 'phone portrait' ] ] ) {

		// touch devices load fresh, the desktop window is resized live
		const phone = w < 900, view = phone ? await browser.newPage() : page;
		await view.bringToFront();
		await view.setViewport( { width: w, height: h, deviceScaleFactor: phone ? 2 : 1, hasTouch: phone, isMobile: phone } );
		if ( phone ) await open( view );
		await sleep( phone ? 1000 : 300 );
		await settle( view );
		const b = await view.evaluate( () => {

			const { rig, camera } = window.halcyon, v = camera.position.clone();
			let x0 = 9, x1 = - 9, y0 = 9, y1 = - 9;
			for ( const p of rig.hull ) v.copy( p ).project( camera ), x0 = Math.min( x0, v.x ), x1 = Math.max( x1, v.x ), y0 = Math.min( y0, v.y ), y1 = Math.max( y1, v.y );
			return [ x0, x1, y0, y1, document.documentElement.scrollWidth <= innerWidth && document.documentElement.scrollHeight <= innerHeight ];

		} );
		const inside = b[ 0 ] > - 1 && b[ 1 ] < 1 && b[ 2 ] > - 1 && b[ 3 ] < 1;
		check( inside && b[ 4 ], `${name} ${w}x${h}: car spans ${Math.round( ( b[ 1 ] - b[ 0 ] ) * 50 )}% of the width, ${Math.round( ( b[ 3 ] - b[ 2 ] ) * 50 )}% of the height` );
		await shoot( view, `size-${w}x${h}` );
		if ( phone ) await view.close();

	}

	await page.bringToFront();
	await page.setViewport( { width: 1440, height: 900, deviceScaleFactor: 1 } );
	await sleep( 300 );
	await settle( page );

	// controls
	const home = await pose( page );
	await page.mouse.move( 720, 300 );
	await page.mouse.down();
	await page.mouse.move( 980, 340, { steps: 12 } );
	await page.mouse.up();
	await sleep( 900 );
	const turned = await pose( page );
	check( apart( home, turned ) > 1, 'dragging orbits' );
	await page.mouse.wheel( { deltaY: - 600 } );
	await sleep( 900 );
	const near = await pose( page );
	const range = ( p ) => Math.hypot( p[ 0 ] - p[ 3 ], p[ 1 ] - p[ 4 ], p[ 2 ] - p[ 5 ] );
	check( range( near ) < range( turned ) * .95, `scrolling zooms, ${range( turned ).toFixed( 2 )} m to ${range( near ).toFixed( 2 )} m` );
	await page.click( '#reset' );
	await sleep( 1500 );
	await settle( page );
	check( apart( home, await pose( page ) ) < 1e-3, 'reset returns to the opening view' );
	await page.mouse.click( 560, 620, { count: 2 } );
	await sleep( 1200 );
	check( range( await pose( page ) ) < 3, 'double-click moves in on a part' );
	await page.keyboard.press( '4' );
	await sleep( 1500 );
	const side = await pose( page );
	check( Math.abs( side[ 2 ] - side[ 5 ] ) < .2 && side[ 0 ] > 5, 'number keys pick a view' );
	await page.keyboard.press( 'ArrowRight' );
	await sleep( 600 );
	check( apart( side, await pose( page ) ) > .2, 'arrow keys orbit' );
	await page.keyboard.press( 'r' );
	await sleep( 1500 );
	check( apart( home, await pose( page ) ) < 1e-3, 'R resets' );
	await page.click( '#help' );
	check( await page.evaluate( '! document.getElementById( "panel" ).hidden && document.querySelectorAll( "#views button" ).length === 8' ), 'help opens with eight views' );
	await sleep( 300 );
	await shoot( page, 'help' );
	await page.keyboard.press( 'Escape' );
	check( await page.evaluate( 'document.getElementById( "panel" ).hidden' ), 'Escape closes it' );

	// orbit speed: frame pacing while turning, then the cost of one frame with the GPU drained
	for ( const dpr of [ 1, 2 ] ) {

		await page.setViewport( { width: 1728, height: 1080, deviceScaleFactor: dpr } );
		await sleep( 400 );
		const r = await page.evaluate( async () => {

			const { rig, renderer, frame, scene, camera } = window.halcyon, t = [], cost = [];
			const q = ( a, p ) => a.sort( ( x, y ) => x - y )[ Math.floor( a.length * p ) ];
			rig.go( 'hero', true );
			let last = 0, size;
			await new Promise( ( done ) => {

				const turn = ( now ) => {

					if ( last ) t.push( now - last );
					last = now;
					camera.position.applyAxisAngle( camera.up, .012 );
					size = [ frame.size.x, frame.size.y ];
					if ( t.length < 240 ) requestAnimationFrame( turn );
					else done();

				};

				requestAnimationFrame( turn );

			} );
			await new Promise( ( r ) => setTimeout( r, 1200 ) );
			const queue = renderer.backend.device.queue, rest = [ frame.size.x, frame.size.y ];
			for ( let i = 0; i < 30; i ++ ) {

				await queue.onSubmittedWorkDone();
				const a = performance.now();
				frame.reset();
				frame.sample( scene, camera );
				frame.present( 0 );
				await queue.onSubmittedWorkDone();
				cost.push( performance.now() - a );

			}

			rig.go( 'hero', true );
			return { mid: q( t, .5 ), slow: q( t, .95 ), cost: q( cost, .5 ), size, rest };

		} );
		check( r.mid < 34, `orbiting: ${( 1000 / r.mid ).toFixed( 0 )} fps median at ${r.size.join( 'x' )}, 95th percentile ${r.slow.toFixed( 1 )} ms` );
		check( r.rest[ 0 ] === 1728 * dpr, `full resolution at rest, ${r.rest.join( 'x' )}, ${r.cost.toFixed( 1 )} ms for one complete frame` );

	}

	check( problems.length === 0, problems.length ? 'console: ' + [ ...new Set( problems ) ].slice( 0, 4 ).join( ' | ' ) : 'console clean' );
	await browser.close();

}

// ------------------------------------------------------- path-traced still --
for ( const denoise of [ true, false ] ) {

	console.log( denoise ? 'Path-traced still' : 'Path-traced still without the denoiser' );
	const browser = await launch( 1200, 750 );
	const page = await browser.newPage(), problems = watch( page );
	if ( ! denoise ) {

		await page.setRequestInterception( true );
		page.on( 'request', ( r ) => r.url().endsWith( '.tza' ) ? r.respond( { status: 404, body: '' } ) : r.continue() );

	}

	await open( page );
	await settle( page );
	const t0 = Date.now();
	await page.click( '#still' );
	const shown = () => page.waitForFunction( 'halcyon.still.fade >= 1 && halcyon.still.obj.shown > 0', { timeout: 180000, polling: 100 } );
	await shown();
	check( true, `first image after ${( ( Date.now() - t0 ) / 1000 ).toFixed( 1 )}s, ${await page.evaluate( 'Math.round( halcyon.still.obj.shown )' )} samples` );
	if ( denoise ) {

		await page.mouse.move( 600, 300 );
		await page.mouse.down();
		await page.mouse.move( 700, 320, { steps: 8 } );
		check( await page.evaluate( 'halcyon.still.fade === 0' ), 'moving the camera returns to the live view' );
		await page.mouse.up();
		await shown();
		check( true, 'the still restarts from the new angle' );
		await page.setViewport( { width: 900, height: 700, deviceScaleFactor: 1 } );
		await sleep( 400 );
		await shown();
		const size = await page.evaluate( '[ halcyon.frame.trace.width, halcyon.frame.trace.height ]' );
		check( size[ 0 ] === 900 && size[ 1 ] === 700, 'and follows a resized window' );
		await page.keyboard.press( 's' );
		await page.waitForFunction( 'halcyon.still.fade === 0', { timeout: 5000 } );
		check( await page.evaluate( 'document.getElementById( "still" ).getAttribute( "aria-pressed" ) === "false"' ), 'S turns it off' );
		check( problems.length === 0, problems.length ? 'console: ' + [ ...new Set( problems ) ].slice( 0, 4 ).join( ' | ' ) : 'console clean' );

	} else check( await page.evaluate( 'halcyon.still.obj.denoiser === null' ), 'raw samples are shown instead' );
	await browser.close();

}

// ----------------------------------------------------------------- WebGL 2 --
{

	console.log( 'WebGL 2 fallback' );
	const browser = await launch( 1440, 900 );
	const page = await browser.newPage(), problems = watch( page );
	const s = await open( page, '?webgl' );
	check( await page.evaluate( 'halcyon.stats.backend' ) === 'webgl2', `runs on WebGL 2, ready in ${s.toFixed( 1 )}s` );
	check( await page.evaluate( 'document.getElementById( "still" ).hidden' ), 'path-traced still is not offered' );
	await settle( page );
	await shoot( page, 'webgl' );
	check( problems.length === 0, problems.length ? 'console: ' + [ ...new Set( problems ) ].slice( 0, 4 ).join( ' | ' ) : 'console clean' );
	await browser.close();

}

// ------------------------------------------------------------- what can fail --
console.log( 'Failures' );
for ( const [ file, name ] of [ [ 'halcyon.glb', 'model' ], [ 'studio.hdr', 'lighting' ], [ 'floor.png', 'floor' ] ] ) {

	const browser = await launch( 1200, 750 );
	const page = await browser.newPage();
	await page.setRequestInterception( true );
	page.on( 'request', ( r ) => r.url().includes( file ) ? r.respond( { status: 404, body: '' } ) : r.continue() );
	await open( page );
	const text = await page.evaluate( '[ document.getElementById( "error" ).hidden, document.getElementById( "error-title" ).textContent, document.getElementById( "error-text" ).textContent ]' );
	check( ! text[ 0 ] && text[ 2 ].includes( file ), `missing ${name}: “${text[ 1 ]}. ${text[ 2 ]}”` );
	if ( name === 'model' ) await sleep( 900 ), await shoot( page, 'error-asset' );
	await browser.close();

}

{

	const browser = await launch( 1200, 750 );
	const page = await browser.newPage();
	await page.evaluateOnNewDocument( () => {

		Object.defineProperty( navigator, 'gpu', { get: () => undefined } );
		const real = HTMLCanvasElement.prototype.getContext;
		HTMLCanvasElement.prototype.getContext = function ( kind, ...a ) {

			return /webgl|webgpu/.test( kind ) ? null : real.call( this, kind, ...a );

		};

	} );
	await open( page );
	const text = await page.evaluate( '[ document.getElementById( "error" ).hidden, document.getElementById( "error-title" ).textContent, document.getElementById( "error-text" ).textContent ]' );
	check( ! text[ 0 ] && /WebGL/.test( text[ 2 ] ), `no 3D support: “${text[ 1 ]}. ${text[ 2 ]}”` );
	await sleep( 900 );
	await shoot( page, 'error-gpu' );
	await browser.close();

}

// ----------------------------------------------------------- slow connection --
{

	const browser = await launch( 1200, 750 );
	const page = await browser.newPage();
	const net = await page.createCDPSession();
	await net.send( 'Network.emulateNetworkConditions', { offline: false, latency: 40, downloadThroughput: 5e6, uploadThroughput: 1e6 } );
	await page.setCacheEnabled( false );
	const seen = [];
	page.goto( URL_ ).catch( () => {} );
	for ( let i = 0; i < 60; i ++ ) {

		await sleep( 250 );
		const v = await page.evaluate( 'document.getElementById( "loader" )?.getAttribute( "aria-valuenow" )' ).catch( () => null );
		if ( v != null ) seen.push( Number( v ) );
		if ( seen.at( - 1 ) > 40 && seen.at( - 1 ) < 80 && ! seen.shot ) seen.shot = true, await shoot( page, 'loading' );
		if ( await page.evaluate( '!! window.halcyon' ).catch( () => false ) ) break;

	}

	const steps = new Set( seen ).size;
	check( steps > 6 && seen.every( ( v, i ) => ! i || v >= seen[ i - 1 ] ), `progress climbs through ${steps} steps on a 40 Mbit/s line` );
	await browser.close();

}

console.log( failed ? `\n${failed} checks failed` : '\nall checks passed' );
process.exit( failed ? 1 : 0 );
