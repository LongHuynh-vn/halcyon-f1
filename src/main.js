import './style.css';
import {
	DataTexture, EquirectangularReflectionMapping, NoToneMapping, RGBAFormat, Scene, SRGBColorSpace, Vector3, WebGPURenderer
} from 'three/webgpu';
import { loadAssets } from './assets.js';
import { buildCar } from './car.js';
import { Frame } from './frame.js';
import { studioUniforms } from './light.js';
import { STUDIO } from './look.js';
import { Rig, VIEWS } from './rig.js';
import { Still, SAMPLES } from './still.js';
import { FloorMirror, makeBackdrop, makeFloor } from './studio.js';
import { UI } from './ui.js';

const query = new URLSearchParams( location.search );
const ui = new UI();

async function makeRenderer( canvas ) {

	const force = query.has( 'webgl' );
	if ( ! navigator.gpu || force ) {

		const probe = document.createElement( 'canvas' ).getContext( 'webgl2' );
		if ( ! probe ) throw Object.assign( new Error( 'This browser has neither WebGPU nor WebGL 2 available. Update the browser, or turn on hardware acceleration in its settings.' ), { title: '3D graphics are unavailable' } );
		probe.getExtension( 'WEBGL_lose_context' )?.loseContext();

	}

	const renderer = new WebGPURenderer( { canvas, antialias: false, alpha: false, powerPreference: 'high-performance', forceWebGL: force, trackTimestamp: ! force } );
	const lost = renderer.onDeviceLost;
	renderer.onDeviceLost = ( info ) => {

		lost.call( renderer, info );
		renderer.setAnimationLoop( null );
		ui.error( 'The 3D view stopped', 'The graphics driver reset or ran out of memory. Reload to start again.' );

	};

	await renderer.init();
	renderer.toneMapping = NoToneMapping;
	renderer.outputColorSpace = SRGBColorSpace;
	renderer.setClearColor( 0x000000, 0 );
	return renderer;

}

function hullPoints( car ) {

	// enough of the silhouette to frame by: the extreme points in many directions
	const dirs = [];
	for ( let i = 0; i < 96; i ++ ) {

		const y = 1 - 2 * ( i + .5 ) / 96, r = Math.sqrt( 1 - y * y ), a = i * 2.39996;
		dirs.push( new Vector3( Math.cos( a ) * r, y, Math.sin( a ) * r ) );

	}

	const best = dirs.map( () => ( { d: - Infinity, p: new Vector3() } ) );
	for ( const m of car.live.children ) {

		const a = m.geometry.attributes.position.array;
		for ( let i = 0; i < a.length; i += 3 * 23 ) {

			for ( let k = 0; k < dirs.length; k ++ ) {

				const d = a[ i ] * dirs[ k ].x + a[ i + 1 ] * dirs[ k ].y + a[ i + 2 ] * dirs[ k ].z;
				if ( d > best[ k ].d ) best[ k ].d = d, best[ k ].p.set( a[ i ], a[ i + 1 ], a[ i + 2 ] );

			}

		}

	}

	return best.map( ( b ) => b.p );

}

async function start() {

	const canvas = document.getElementById( 'view' );
	ui.progress( 0, 'Loading' );
	const renderer = await makeRenderer( canvas );
	const assets = await loadAssets( ( p ) => ui.progress( p * .82, 'Loading the car' ) );
	ui.progress( .85, 'Unpacking surfaces' );
	await new Promise( ( r ) => setTimeout( r ) );

	const h = assets.env;
	const env = new DataTexture( h.data, h.width, h.height, RGBAFormat, h.type );
	Object.assign( env, { mapping: EquirectangularReflectionMapping, flipY: true, colorSpace: h.colorSpace, minFilter: h.minFilter, magFilter: h.magFilter, needsUpdate: true } );

	const car = buildCar( assets.gltf, env, assets.floor, assets.tiles );
	const mirror = new FloorMirror( .5 );
	const floor = makeFloor( env, assets.floor, assets.tiles, mirror );
	const scene = new Scene();
	scene.add( makeBackdrop(), floor, car.live );
	studioUniforms.floorLevel.value = STUDIO.floorAlbedo * ( assets.gltf.asset?.extras?.openFloor ?? 2.05 );

	const frame = new Frame( renderer, mirror );
	let dirty = true;
	const wake = () => dirty = true;
	const rig = new Rig( canvas, hullPoints( car ), wake );
	const camera = rig.camera;

	// ---------------------------------------------------------------- size --
	// `moving` is the share of full resolution this GPU can hold while orbiting;
	// at rest the picture is always drawn at full resolution
	const pixel = { cap: Number( query.get( 'dpr' ) ) || 2, moving: 1, now: 1, ratio: 1 };
	const resize = () => {

		const w = Math.max( 1, innerWidth ), h = Math.max( 1, innerHeight );
		pixel.ratio = devicePixelRatio;
		const dpr = Math.min( devicePixelRatio || 1, pixel.cap ) * pixel.now;
		renderer.setPixelRatio( dpr );
		renderer.setSize( w, h, false );
		rig.resize( w, h );
		frame.resize( Math.floor( w * dpr ), Math.floor( h * dpr ) );
		wake();

	};

	addEventListener( 'resize', resize );
	resize();
	rig.go( query.get( 'view' ) in VIEWS ? query.get( 'view' ) : 'hero', true );

	ui.progress( .9, 'Compiling materials' );
	await renderer.compileAsync( scene, camera );
	ui.progress( .97, 'Compiling materials' );

	// --------------------------------------------------------------- still --
	const still = { on: false, obj: null, fade: 0, failed: false };
	const canTrace = renderer.backend.isWebGPUBackend === true;
	ui.enableStill( canTrace );
	const setStill = async ( on ) => {

		if ( ! canTrace || still.failed ) return;
		still.on = on;
		ui.still( on );
		if ( on && ! still.obj ) {

			const s = still.obj = new Still( renderer, car.traced, env, ( stage, p, n ) => ui.stillProgress( stage, p, n, SAMPLES ) );
			ui.stillProgress( 'building', 0, 0, SAMPLES );
			try {

				await s.init( camera );

			} catch ( e ) {

				console.error( e );
				still.failed = true;
				still.on = false;
				ui.still( false );
				ui.toast( 'The path tracer could not start on this GPU. The live view is unaffected.' );

			}

		}

		wake();

	};

	// ------------------------------------------------------------ controls --
	ui.bind( {
		reset: () => rig.go( 'hero' ),
		view: ( v ) => rig.go( v ),
		still: () => setStill( ! still.on ),
		views: VIEWS
	} );
	canvas.addEventListener( 'dblclick', ( e ) => {

		const p = rig.pick( e.clientX, e.clientY, car.live );
		if ( p ) rig.focus( p );

	} );
	addEventListener( 'keydown', ( e ) => {

		if ( e.metaKey || e.ctrlKey || e.altKey ) return;
		const keys = Object.keys( VIEWS );
		const n = Number( e.key ) - 1;
		if ( e.key === 'r' || e.key === 'R' ) rig.go( 'hero' );
		else if ( e.key === 's' || e.key === 'S' ) setStill( ! still.on );
		else if ( e.key === '?' || e.key === 'h' || e.key === 'H' ) ui.toggleHelp();
		else if ( e.key === 'Escape' ) ui.toggleHelp( false );
		else if ( n >= 0 && n < keys.length ) rig.go( keys[ n ] );
		else if ( e.key.startsWith( 'Arrow' ) ) {

			const a = { ArrowLeft: [ - .07, 0 ], ArrowRight: [ .07, 0 ], ArrowUp: [ 0, - .05 ], ArrowDown: [ 0, .05 ] }[ e.key ];
			rig.nudge( ...a );

		}

	} );
	document.addEventListener( 'visibilitychange', wake );
	for ( const type of [ 'pointerdown', 'wheel', 'keydown' ] ) addEventListener( type, () => ui.hint( false ), { once: true, passive: true } );

	// ---------------------------------------------------------------- loop --
	const stats = { ms: 0, fps: 0, frames: 0, triangles: car.triangles, backend: canTrace ? 'webgpu' : 'webgl2' };
	const last = { m: camera.matrixWorld.clone(), p: camera.projectionMatrix.clone(), t: performance.now(), rest: 0, moving: false };
	let slow = 0, fast = 0;
	const sharpen = ( scale ) => {

		if ( scale === pixel.now ) return;
		pixel.now = scale;
		resize();

	};

	renderer.setAnimationLoop( () => {

		const now = performance.now(), dt = Math.min( .1, ( now - last.t ) / 1000 );
		last.t = now;
		// moving the window to another display can change the ratio without a resize
		if ( devicePixelRatio !== pixel.ratio ) resize();
		rig.update( dt );
		const moved = ! last.m.equals( camera.matrixWorld ) || ! last.p.equals( camera.projectionMatrix );
		if ( moved ) last.m.copy( camera.matrixWorld ), last.p.copy( camera.projectionMatrix );
		if ( moved || dirty ) {

			frame.reset();
			last.rest = now;
			if ( still.obj ) still.obj.stale = true;

		}

		dirty = false;

		// resolution follows the hardware while the camera moves
		if ( moved && last.moving ) {

			stats.ms += ( dt * 1000 - stats.ms ) * .12;
			slow = stats.ms > 21 ? slow + 1 : 0;
			fast = stats.ms < 17.5 ? fast + 1 : 0;
			if ( slow > 12 && pixel.moving > .5 ) pixel.moving = Math.max( .5, pixel.moving - .125 ), slow = 0;
			else if ( fast > 240 && pixel.moving < 1 ) pixel.moving = Math.min( 1, pixel.moving + .125 ), fast = 0;
			sharpen( pixel.moving );

		} else if ( ! moved && now - last.rest > 140 ) sharpen( 1 );

		last.moving = moved;

		const t = still.obj;
		const tracing = still.on && t?.ready && now - last.rest > 180;
		if ( tracing ) {

			if ( t.stale ) t.restart( camera );
			if ( ! t.done ) t.step( frame.trace );
			if ( t.shown ) still.fade = Math.min( 1, still.fade + dt * 2 );

		} else if ( moved || ! still.on ) still.fade = moved ? 0 : Math.max( 0, still.fade - dt * 4 );

		const busy = tracing ? ! t.done || still.fade < 1 : still.fade > 0;
		if ( ! frame.settled && still.fade < 1 ) frame.sample( scene, camera );
		else if ( ! busy && ! stats.force ) return;
		frame.present( still.fade );
		stats.frames ++;

	} );

	// first frames are drawn under the cover so the reveal is already clean
	const drawn = performance.now();
	await new Promise( ( r ) => {

		const wait = () => frame.count >= 6 || frame.count && performance.now() - drawn > 1500 ? r() : setTimeout( wait, 16 );
		wait();

	} );
	ui.ready();
	window.halcyon = { renderer, scene, camera, car, frame, rig, still, setStill, stats, studioUniforms, VIEWS, wake };

}

start().catch( ( e ) => {

	console.error( e );
	ui.error( e.title || 'The car could not be loaded', e.message || String( e ) );

} );
