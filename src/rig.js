// Camera: orbit, framing and view changes.
import { MathUtils, PerspectiveCamera, Raycaster, Spherical, Vector2, Vector3 } from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const RAD = Math.PI / 180;

const FOV = 23;

// az 0 looks at the nose, 90 at the driver's left; el is height above the horizon.
// Full-car views are fitted to the window; close-ups give an exact eye and target.
// The square-on views use a longer lens, so the proportions read true. `tall` is the
// azimuth and height to drift to in portrait windows, where a long car needs an end-on angle.
export const VIEWS = {
	hero: { label: 'Front three-quarter', az: 33.5, el: 10.5, tall: [ 17, 23 ], fill: [ .955, .80 ], lift: - .035 },
	heroRight: { label: 'Front three-quarter, right', az: - 35, el: 11, tall: [ - 17, 23 ], fill: [ .955, .80 ], lift: - .035 },
	front: { label: 'Front', az: 0, el: 4.5, fov: 12, fill: [ .72, .72 ], lift: - .03 },
	side: { label: 'Side', az: 90, el: 3.5, fov: 15, fill: [ .93, .70 ], lift: - .02 },
	rearQuarter: { label: 'Rear three-quarter', az: 145, el: 14, tall: [ 163, 26 ], fill: [ .93, .80 ], lift: - .02 },
	rear: { label: 'Rear', az: 180, el: 7, fov: 12, fill: [ .72, .72 ], lift: - .03 },
	frontSuspension: { label: 'Front suspension', eye: [ .10, 1.32, 1.22 ], at: [ .415, .405, .005 ], half: [ .50, .345 ] },
	rearSuspension: { label: 'Rear suspension', eye: [ .25, 1.45, - 2.50 ], at: [ .385, .375, - 3.60 ], half: [ .50, .345 ] }
};

const ease = ( t ) => t < .5 ? 4 * t * t * t : 1 - Math.pow( - 2 * t + 2, 3 ) / 2;

export class Rig {

	constructor( canvas, hull, onChange ) {

		this.camera = new PerspectiveCamera( FOV, 1, .05, 140 );
		this.canvas = canvas;
		this.hull = hull;
		this.onChange = onChange;
		this.view = 'hero';
		this.tween = null;
		this.touched = false;
		this.ray = new Raycaster();

		const c = this.controls = new OrbitControls( this.camera, canvas );
		c.enableDamping = true;
		c.dampingFactor = .07;
		c.rotateSpeed = .62;
		c.zoomSpeed = .75;
		c.panSpeed = .7;
		c.minDistance = .55;
		c.maxDistance = 24;
		c.minPolarAngle = 4 * RAD;
		c.maxPolarAngle = 89.2 * RAD;
		c.addEventListener( 'start', () => {

			this.tween = null;
			this.touched = true;

		} );

	}

	get moving() {

		return !! this.tween;

	}

	// smallest distance at which every hull point sits inside the requested share of the frame
	fit( v, aspect = this.camera.aspect ) {

		const fov = v.fov ?? FOV, tan = Math.tan( fov * RAD / 2 );
		if ( v.eye ) {

			const at = new Vector3( ...v.at ), dir = new Vector3( ...v.eye ).sub( at );
			const need = Math.max( v.half[ 1 ] / tan, v.half[ 0 ] / ( tan * aspect ) );
			return { eye: at.clone().addScaledVector( dir.normalize(), need ), at, fov };

		}

		const portrait = MathUtils.clamp( ( 1.25 - aspect ) / .7, 0, 1 );
		const az = MathUtils.lerp( v.az, v.tall?.[ 0 ] ?? v.az, portrait ), el = MathUtils.lerp( v.el, v.tall?.[ 1 ] ?? v.el, portrait );
		const dir = new Vector3().setFromSpherical( new Spherical( 1, ( 90 - el ) * RAD, az * RAD ) );
		const right = new Vector3( 0, 1, 0 ).cross( dir ).normalize(), up = dir.clone().cross( right );
		const at = new Vector3( 0, .45, - 1.48 );
		const fx = MathUtils.lerp( v.fill[ 0 ], .97, portrait ), fy = v.fill[ 1 ];
		let d = 8;
		const q = new Vector3();
		for ( let k = 0; k < 24; k ++ ) {

			let x0 = 9, x1 = - 9, y0 = 9, y1 = - 9;
			for ( const p of this.hull ) {

				q.copy( p ).sub( at );
				const z = d - q.dot( dir );
				const x = q.dot( right ) / ( z * tan * aspect ), y = q.dot( up ) / ( z * tan );
				x0 = Math.min( x0, x ), x1 = Math.max( x1, x ), y0 = Math.min( y0, y ), y1 = Math.max( y1, y );

			}

			at.addScaledVector( right, ( x0 + x1 ) / 2 * d * tan * aspect );
			at.addScaledVector( up, ( ( y0 + y1 ) / 2 - v.lift ) * d * tan );
			d *= MathUtils.lerp( 1, Math.max( ( x1 - x0 ) / 2 / fx, ( y1 - y0 ) / 2 / fy ), .8 );

		}

		return { eye: at.clone().addScaledVector( dir, d ), at, fov };

	}

	lens( fov ) {

		if ( this.camera.fov === fov ) return;
		this.camera.fov = fov;
		this.camera.updateProjectionMatrix();

	}

	place( { eye, at, fov } ) {

		this.lens( fov );
		this.camera.position.copy( eye );
		this.controls.target.copy( at );
		this.controls.update();

	}

	resize( w, h ) {

		this.camera.aspect = w / h;
		this.camera.updateProjectionMatrix();
		// keep an untouched preset framed as the window changes
		if ( ! this.touched && ! this.tween ) this.place( this.fit( VIEWS[ this.view ] ) );

	}

	go( name, instant = false ) {

		const v = VIEWS[ name ];
		if ( ! v ) return;
		this.view = name;
		this.touched = false;
		const to = this.fit( v );
		// cancel any residual damping before taking over
		this.controls.enableDamping = false;
		this.controls.update();
		this.controls.enableDamping = true;
		if ( instant || matchMedia( '(prefers-reduced-motion: reduce)' ).matches ) return this.tween = null, this.place( to ), this.onChange();
		this.fly( to, 1.15 );

	}

	fly( to, seconds ) {

		const from = new Spherical().setFromVector3( this.camera.position.clone().sub( this.controls.target ) );
		const end = new Spherical().setFromVector3( to.eye.clone().sub( to.at ) );
		let dt = end.theta - from.theta;
		dt -= Math.round( dt / ( 2 * Math.PI ) ) * 2 * Math.PI;
		this.tween = { t: 0, seconds, from, end, dt, a: this.controls.target.clone(), b: to.at.clone(), lens: [ this.camera.fov, to.fov ?? this.camera.fov ] };

	}

	// keyboard orbit
	nudge( dTheta, dPhi ) {

		const at = this.controls.target;
		const s = new Spherical().setFromVector3( this.camera.position.clone().sub( at ) );
		s.theta += dTheta;
		s.phi = MathUtils.clamp( s.phi + dPhi, this.controls.minPolarAngle, this.controls.maxPolarAngle );
		this.touched = true;
		this.fly( { eye: new Vector3().setFromSpherical( s ).add( at ), at: at.clone() }, .22 );

	}

	focus( point ) {

		this.touched = true;
		const eye = this.camera.position, d = eye.distanceTo( point );
		const dist = Math.max( 1.1, Math.min( d, 2.4 ) );
		const dir = eye.clone().sub( point ).normalize();
		this.fly( { eye: point.clone().addScaledVector( dir, dist ), at: point.clone(), fov: FOV }, .8 );

	}

	pick( x, y, group ) {

		const r = this.canvas.getBoundingClientRect();
		this.ray.setFromCamera( new Vector2( ( x - r.left ) / r.width * 2 - 1, 1 - ( y - r.top ) / r.height * 2 ), this.camera );
		return this.ray.intersectObjects( group.children, false )[ 0 ]?.point ?? null;

	}

	update( dt ) {

		const w = this.tween;
		if ( w ) {

			w.t = Math.min( 1, w.t + dt / w.seconds );
			const k = ease( w.t );
			const s = new Spherical(
				Math.exp( MathUtils.lerp( Math.log( w.from.radius ), Math.log( w.end.radius ), k ) ),
				MathUtils.lerp( w.from.phi, w.end.phi, k ),
				w.from.theta + w.dt * k );
			const at = w.a.clone().lerp( w.b, k );
			this.lens( MathUtils.lerp( ...w.lens, k ) );
			this.controls.target.copy( at );
			this.camera.position.setFromSpherical( s ).add( at );
			this.camera.lookAt( at );
			if ( w.t >= 1 ) this.tween = null, this.controls.update();

		} else {

			this.controls.update( dt );
			const c = this.controls.target;
			c.set( MathUtils.clamp( c.x, - 1.1, 1.1 ), MathUtils.clamp( c.y, .05, 1.1 ), MathUtils.clamp( c.z, - 4.4, 1.4 ) );

		}

		if ( this.camera.position.y < .07 ) this.camera.position.y = .07, this.camera.lookAt( this.controls.target );
		this.camera.updateMatrixWorld();

	}

}
