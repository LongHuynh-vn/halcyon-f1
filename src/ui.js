const $ = ( id ) => document.getElementById( id );

export class UI {

	constructor() {

		this.root = document.body;

	}

	progress( p, text ) {

		$( 'bar' ).style.transform = `scaleX(${Math.min( 1, p ).toFixed( 4 )})`;
		$( 'load-text' ).textContent = `${text} ${Math.round( Math.min( 1, p ) * 100 )}%`;
		$( 'loader' ).setAttribute( 'aria-valuenow', Math.round( p * 100 ) );
		// say so when nothing has moved for a while
		$( 'load-slow' ).hidden = true;
		clearTimeout( this.stall );
		if ( p < 1 ) this.stall = setTimeout( () => $( 'load-slow' ).hidden = false, 15000 );

	}

	ready() {

		this.progress( 1, 'Ready' );
		this.root.classList.add( 'ready' );
		setTimeout( () => $( 'loader' ).remove(), 900 );
		$( 'hint' ).textContent = matchMedia( '(pointer: coarse)' ).matches ? 'Drag to orbit, pinch to zoom' : 'Drag to orbit, scroll to zoom';
		setTimeout( () => this.hint( true ), 1400 );
		setTimeout( () => this.hint( false ), 9000 );

	}

	// first-visit nudge; gone for good after the first interaction
	hint( on ) {

		if ( on && this.hinted ) return;
		if ( ! on ) this.hinted = true;
		$( 'hint' ).classList.toggle( 'on', on );

	}

	error( title, message ) {

		clearTimeout( this.stall );
		$( 'loader' )?.remove();
		$( 'error-title' ).textContent = title;
		$( 'error-text' ).textContent = message;
		$( 'error' ).hidden = false;
		$( 'retry' ).onclick = () => location.reload();
		this.root.classList.add( 'failed' );

	}

	bind( { reset, view, still, views } ) {

		$( 'reset' ).onclick = reset;
		$( 'still' ).onclick = still;
		$( 'help' ).onclick = () => this.toggleHelp();
		const list = $( 'views' );
		Object.entries( views ).forEach( ( [ key, v ], i ) => {

			const b = document.createElement( 'button' );
			b.innerHTML = `<kbd>${i + 1}</kbd><span></span>`;
			b.lastChild.textContent = v.label;
			b.onclick = () => view( key );
			list.append( b );

		} );
		addEventListener( 'pointerdown', ( e ) => {

			if ( ! e.target.closest( '#panel, #help' ) ) this.toggleHelp( false );

		} );

	}

	toggleHelp( on = $( 'panel' ).hidden ) {

		$( 'panel' ).hidden = ! on;
		$( 'help' ).setAttribute( 'aria-expanded', on );

	}

	enableStill( ok ) {

		$( 'still' ).hidden = ! ok;
		for ( const e of document.querySelectorAll( '[data-trace]' ) ) e.hidden = ! ok;

	}

	still( on ) {

		$( 'still' ).setAttribute( 'aria-pressed', on );
		$( 'status' ).hidden = ! on;
		if ( on ) $( 'status' ).textContent = 'Preparing path tracer';

	}

	stillProgress( stage, p, n, total ) {

		const pct = p == null ? '' : ` ${Math.round( p * 100 )}%`;
		const text = { building: `Building ray structure${pct}`, compiling: `Compiling kernels${pct}`,
			rendering: `Path tracing, ${Math.floor( n )} of ${total} samples`, done: `Path traced, ${total} samples per pixel` }[ stage ];
		if ( text ) $( 'status' ).textContent = text;
		$( 'still' ).style.setProperty( '--p', stage === 'rendering' || stage === 'done' ? Math.min( 1, n / total ) : 0 );

	}

	toast( text ) {

		const t = $( 'toast' );
		t.textContent = text;
		t.hidden = false;
		clearTimeout( this.timer );
		this.timer = setTimeout( () => t.hidden = true, 6000 );

	}

}
