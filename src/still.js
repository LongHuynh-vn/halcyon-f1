// Path-traced still. Loaded only when asked for: it needs WebGPU, builds an
// acceleration structure over the whole car and compiles compute kernels.
//
// Samples accumulate in passes. Each pass ends with a denoise guided by albedo
// and normals, and only those clean images are shown, so a usable still arrives
// early and then sharpens. Without the denoiser the raw average is shown.
import { Scene } from 'three/webgpu';
import { backdropTexture, makeTracedFloor } from './studio.js';

const PASSES = [ 40, 160, 400 ];
export const SAMPLES = PASSES.at( - 1 );

const WEIGHTS = new URL( import.meta.env.BASE_URL + 'assets/denoise/rt_hdr_alb_nrm.tza', location.href ).href;

export class Still {

	constructor( renderer, traced, env, report ) {

		this.renderer = renderer;
		this.report = report;
		this.ready = false;
		this.stale = true;         // the camera moved since the last sample
		this.shown = 0;            // samples behind the image in the target, 0 while there is none
		this.done = false;
		this.samples = 0;
		this.pass = 0;
		this.scene = new Scene();
		this.scene.add( traced, makeTracedFloor() );
		this.scene.environment = env;
		this.scene.background = backdropTexture();
		this.scene.updateMatrixWorld( true );

	}

	async init( camera ) {

		const [ { WebGPUPathTracer, OIDNDenoiser }, { GenerateMeshBVHWorker }, { loadDenoiser } ] = await Promise.all( [
			import( 'three-gpu-pathtracer/webgpu' ),
			import( 'three-mesh-bvh/worker' ),
			import( 'oidn-webgpu' )
		] );
		const t = this.tracer = new WebGPUPathTracer( this.renderer );
		t.setBVHWorker( GenerateMeshBVHWorker );
		t.renderToCanvas = false;
		t.maxBounces = 8;
		t.maxTransparentBounces = 6;
		t.maxSamples = PASSES[ 0 ];
		t.filterGlossyFactor = .35;
		t.clampIndirect = 8;
		t.dynamicLowRes = false;
		t.renderDelay = 0;
		t.fadeDuration = 0;
		t.targetFrameTime = 24;
		t.addEventListener( 'progress', ( e ) => {

			if ( e.stage === 'rendering' && e.samples ) this.samples = e.samples.avg;
			if ( e.stage !== 'denoising' ) this.report( e.stage, e.progress, this.samples );

		} );
		const drop = ( error ) => {

			if ( ! this.denoiser ) return;
			console.warn( 'Denoiser unavailable, showing raw samples.', error );
			this.denoiser = null;
			this.stale = true;
			t.setDenoiser( null );

		};

		// the tracer's adapter speaks an older oidn-webgpu dialect, so translate it
		const initUNetFromURL = async ( url, { device } ) => {

			const net = await loadDenoiser( url, { device, hdr: true } );
			return {
				dispose: () => net.dispose(),
				tileExecute: ( { color, albedo, normal, scheduling, progress, done } ) => {

					const stop = new AbortController();
					net.denoise( { color, albedo, normal }, {
						scheduling, signal: stop.signal,
						progress: ( { output, region, index, count } ) => progress( output, null, region, index, count )
					} ).then( ( r ) => done( r.output ) ).catch( ( e ) => e.name === 'AbortError' || drop( e ) );
					return () => stop.abort();

				}
			};

		};

		this.denoiser = new OIDNDenoiser( { initUNetFromURL, auxWeightsUrl: WEIGHTS } );
		this.denoiser.addEventListener( 'error', ( e ) => drop( e.error ) );
		t.setDenoiser( this.denoiser );
		await t.setScene( this.scene, camera );
		this.ready = true;

	}

	// call when the camera has come to rest
	restart( camera ) {

		this.samples = this.shown = 0;
		this.pass = this.denoiser ? 0 : PASSES.length - 1;
		this.stale = this.done = false;
		this.tracer.maxSamples = PASSES[ this.pass ];
		this.tracer.setCamera( camera );

	}

	step( target ) {

		const t = this.tracer;
		t.renderSample();
		if ( t.complete ) {

			t.renderTo( target, { output: 'beauty', resize: false } );
			this.shown = PASSES[ this.pass ];
			if ( this.pass < PASSES.length - 1 ) t.maxSamples = PASSES[ ++ this.pass ];
			else this.done = true, this.report( 'done', 1, SAMPLES );

		} else if ( ! this.denoiser && this.samples >= 24 ) {

			t.renderTo( target, { output: 'accumulated', resize: false } );
			this.shown = this.samples;

		}

	}

}
