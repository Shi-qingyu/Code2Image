// Trusted host driver. The model's program runs only in the sandboxed browser.
// stdin: one UTF-8 JSON job; stdout: a sequence of PNGs for the host encoder.
import { once } from 'node:events';
import { readFileSync, existsSync, mkdtempSync, rmSync, mkdirSync, symlinkSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(join(process.argv[2], 'package.json'));
const { chromium } = require('playwright');
const three = dirname(require.resolve('three'));
const origin = 'https://scene.invalid/';
const files = new Map();
for (const name of ['three.module.js', 'three.core.js']) {
  const path = join(three, name);
  if (existsSync(path)) files.set(origin + name, readFileSync(path));
}
if (!files.has(origin + 'three.module.js')) throw new Error('Missing three.module.js');
const { html, width, height, frames, fps, timeout } = JSON.parse(readFileSync(0, 'utf8'));

// Root-owned GPU jobs still launch Chromium as an unprivileged user. Keep the
// native Chromium sandbox on and give each clip its own temporary profile.
if (process.getuid() === 0) {
  process.setgroups([]);
  process.setgid(65534);
  process.setuid(65534);
}
const home = mkdtempSync('/tmp/codingdino-');
process.env.HOME = process.env.TMPDIR = home;

// GPU containers may lack Mozilla NSS/NSPR. Expose only the matching browser
// libraries, never the entire SAM 3D environment or its CUDA libraries.
function useBrowserLibraries() {
  const source = process.env.CODINGDINO_BROWSER_LIBS ||
    resolve(dirname(fileURLToPath(import.meta.url)), '../../.venv-sam3d/lib');
  if (!['libnspr4.so', 'libnss3.so'].every(name => existsSync(join(source, name)))) {
    return false;
  }
  const lib = join(home, 'lib');
  mkdirSync(lib);
  for (const name of [
    'libnspr4.so', 'libplds4.so', 'libplc4.so', 'libnss3.so', 'libnssutil3.so',
    'libsmime3.so', 'libssl3.so', 'libnssckbi.so', 'libnssdbm3.so', 'libsoftokn3.so',
    'libfreebl3.so', 'libfreeblpriv3.so', 'libsqlite3.so.0', 'libnssdbm3.chk',
    'libsoftokn3.chk', 'libfreebl3.chk', 'libfreeblpriv3.chk'
  ]) {
    const file = join(source, name);
    if (existsSync(file)) symlinkSync(file, join(lib, name));
  }
  // Playwright's dependency check uses its own process environment before launch.
  process.env.LD_LIBRARY_PATH = lib;
  return true;
}

async function launch() {
  const options = {
    chromiumSandbox: true, headless: true, timeout: 45000,
    args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader',
           '--disable-background-networking', '--disable-dev-shm-usage',
           '--host-resolver-rules=MAP * ~NOTFOUND', '--force-webrtc-ip-handling-policy=disable_non_proxied_udp']
  };
  if (process.env.CODINGDINO_BROWSER_LIBS) {
    if (!useBrowserLibraries()) throw new Error('Missing NSS/NSPR in CODINGDINO_BROWSER_LIBS');
    return chromium.launch(options);
  }
  try {
    return await chromium.launch(options);
  } catch (error) {
    if (!/lib(?:nss3|nspr4|nssutil3|smime3|plc4|plds4|ssl3)\b/i.test(error.message) ||
        !useBrowserLibraries()) throw error;
    return chromium.launch(options);
  }
}

let browser;
const deadline = setTimeout(() => {
  console.error('Scene exceeded the render time budget');
  process.exitCode = 1;
  browser?.close().catch(() => {});
}, timeout * 1000);
try {
  browser = await launch();
  const ctx = await browser.newContext({
    viewport: { width, height }, deviceScaleFactor: 1, serviceWorkers: 'block',
    acceptDownloads: false, permissions: []
  });
  const page = await ctx.newPage();
  // Never serve the source video, local files, or a real HTTP endpoint.
  const csp = "default-src 'none'; script-src 'self' 'unsafe-inline'; style-src 'unsafe-inline'; " +
              "img-src data: blob:; base-uri 'none'; form-action 'none'; frame-src 'none'; " +
              "worker-src 'none'; connect-src 'none'; sandbox allow-scripts allow-same-origin";
  await ctx.route('**/*', async route => {
    const req = route.request();
    const url = req.url();
    if (url === origin + 'favicon.ico') return route.fulfill({ status: 204 });
    if (req.method() === 'GET' && url === origin && req.resourceType() === 'document') {
      return route.fulfill({ contentType: 'text/html; charset=utf-8', body: html,
                             headers: { 'Content-Security-Policy': csp } });
    }
    if (req.method() === 'GET' && files.has(url) && req.resourceType() === 'script') {
      return route.fulfill({ contentType: 'text/javascript', body: files.get(url) });
    }
    await route.abort('blockedbyclient');
  });
  const errors = [];
  const report = line => { if (errors.length < 4) errors.push(line.slice(0, 500)); };
  page.on('pageerror', err => report(err.message));
  page.on('console', msg => { if (msg.type() === 'error') report(msg.text()); });
  page.on('dialog', dialog => dialog.dismiss());
  await page.goto(origin, { waitUntil: 'load', timeout: 30000 });
  const ready = await page.evaluate(() => window.__VISION2CODE_READY__ === true &&
                                    typeof window.__VISION2CODE_SET_TIME__ === 'function');
  if (!ready || errors.length) {
    throw new Error(errors.join('\n') || 'Missing synchronous READY or SET_TIME hook');
  }
  for (let i = 0; i < frames; ++i) {
    await page.evaluate(t => window.__VISION2CODE_SET_TIME__(t), i / fps);
    const png = await page.screenshot({ type: 'png', timeout: 20000 });
    if (errors.length) throw new Error(errors.join('\n'));
    if (!process.stdout.write(png)) await once(process.stdout, 'drain');
  }
} finally {
  clearTimeout(deadline);
  if (browser) await browser.close();
  rmSync(home, { recursive: true, force: true });
}
