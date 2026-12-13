import { defineConfig } from 'vite';

// The path tracer picks a material lobe by Fresnel alone, so nineteen out of
// twenty samples on black carbon, rubber or the studio floor go to a diffuse
// lobe that returns almost nothing. Weighting that lobe by its albedo keeps the
// estimator unbiased (sampling and evaluation share this function) and cuts the
// noise on dark glossy surfaces several times over.
function albedoAwareLobes() {

	const from = 'weights.diffuse = remaining;';
	const to = `weights.diffuse = remaining * clamp( dot( surf.color, vec3f( 0.2126, 0.7152, 0.0722 ) ) * 1.15, 0.06, 1.0 );
		let lobeTotal = max( weights.clearcoat + weights.specular + weights.transmission + weights.diffuse, 1e-6 );
		weights.clearcoat /= lobeTotal;
		weights.specular /= lobeTotal;
		weights.transmission /= lobeTotal;
		weights.diffuse /= lobeTotal;`;
	return {
		name: 'albedo-aware-lobes',
		transform( code, id ) {

			if ( ! id.includes( 'three-gpu-pathtracer' ) || ! id.includes( 'sampling.wgsl.js' ) ) return null;
			if ( ! code.includes( from ) ) this.error( 'three-gpu-pathtracer changed: update the lobe weighting patch in vite.config.js' );
			return { code: code.replace( from, to ), map: null };

		}
	};

}

export default defineConfig( {
	base: './',
	plugins: [ albedoAwareLobes() ],
	server: { port: 5183, strictPort: false },
	preview: { port: 5184 },
	build: { target: 'esnext', chunkSizeWarningLimit: 2500, assetsInlineLimit: 0 },
	worker: { format: 'es' },
	// the path tracer spawns its own workers, which the dependency optimiser would break
	optimizeDeps: { exclude: [ 'three-gpu-pathtracer', 'three-mesh-bvh' ], include: [ 'three', 'three/webgpu', 'three/tsl' ] },
	resolve: { dedupe: [ 'three' ] }
} );
