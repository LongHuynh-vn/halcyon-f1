// Launches a locally installed Chromium-family browser for the capture and check scripts.
// Set CHROME to the executable to pick a specific one.
import { existsSync } from 'node:fs';
import puppeteer from 'puppeteer-core';

const CANDIDATES = [
	process.env.CHROME,
	'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
	'/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge',
	'/usr/bin/google-chrome', '/usr/bin/chromium',
	'C:/Program Files/Google/Chrome/Application/chrome.exe'
];

export async function launch( width = 1600, height = 900, dpr = 1, extra = [] ) {

	const executablePath = CANDIDATES.find( ( p ) => p && existsSync( p ) );
	if ( ! executablePath ) throw new Error( 'No Chrome found. Set CHROME to the path of a Chromium-family browser.' );
	return puppeteer.launch( {
		executablePath, headless: 'new', defaultViewport: { width, height, deviceScaleFactor: dpr },
		args: [ '--enable-unsafe-webgpu', '--use-angle=metal', '--ignore-gpu-blocklist', '--hide-scrollbars', '--disable-background-timer-throttling', '--disable-renderer-backgrounding', `--window-size=${width},${height}`, ...extra ],
		protocolTimeout: 900000
	} );

}

// collects everything that went wrong on a page
export function watch( page ) {

	const problems = [];
	page.on( 'console', ( m ) => [ 'error', 'warn', 'warning' ].includes( m.type() ) && problems.push( `${m.type()}: ${m.text()}` ) );
	page.on( 'pageerror', ( e ) => problems.push( 'page error: ' + e.message ) );
	page.on( 'error', ( e ) => problems.push( 'page crashed: ' + e.message ) );
	page.on( 'requestfailed', ( r ) => problems.push( `request failed: ${r.url()} ${r.failure()?.errorText}` ) );
	page.on( 'response', ( r ) => r.status() >= 400 && problems.push( `HTTP ${r.status()}: ${r.url()}` ) );
	return problems;

}
