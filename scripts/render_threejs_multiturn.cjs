#!/usr/bin/env node
/**
 * Offline-resilient Three.js r180 headless multi-turn renderer.
 *
 * Usage:
 *   node render_threejs_multiturn.cjs <htmlPath> <outDir>
 *
 * Key design points:
 *   - Zero dependency on external CDNs or HTTP proxies during headless evaluation.
 *   - Serves workspace via ephemeral loopback HTTP server (127.0.0.1:0) and transparently
 *     fulfills ANY Three.js r180 import URL (cdn.jsdelivr.net, unpkg, cdnjs, esm.sh,
 *     /vendor/three/, ./vendor/three/) from local `<repo>/node_modules/three/`.
 *   - Deterministic virtual clock (`t0=0.05s`, `mid=2.0s`, `end=4.0s`) -> `mid.png` (960x540)
 *     + 3-frame `strip.png` (1440x270) + interactive drag `orbit.png` (`orbit_changed`).
 *   - Emits structured `render.json` with pixel/motion telemetry and `orbit_changed`.
 */
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');
const { createHash } = require('node:crypto');
const { spawnSync } = require('node:child_process');

const PROJECT_ROOT = path.resolve(__dirname, '..');
const THREE_PKG_ROOT = process.env.THREE_PKG_ROOT || path.join(PROJECT_ROOT, 'node_modules', 'three');
const FFMPEG_BIN = process.env.FFMPEG_BIN || 'ffmpeg';
const { chromium } = require(path.join(PROJECT_ROOT, 'node_modules', 'playwright-core'));

const [htmlPathArg, outDirArg] = process.argv.slice(2);
if (!htmlPathArg || !outDirArg) {
  console.error('Usage: node render_threejs_multiturn.cjs <htmlPath> <outDir>');
  process.exit(2);
}

const sha256 = buf => createHash('sha256').update(buf).digest('hex');

const MIME_BY_EXT = {
  '.html': 'text/html; charset=utf-8',
  '.htm': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.cjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.svg': 'image/svg+xml',
  '.wasm': 'application/wasm',
};

function resolveLocalThreeAsset(urlStr) {
  let u;
  try {
    u = new URL(urlStr);
  } catch {
    return null;
  }
  const p = decodeURIComponent(u.pathname || '');
  const host = (u.hostname || '').toLowerCase();

  // Direct local /__three__/ or /vendor/three/
  let rel = null;
  if (p.startsWith('/__three__/')) {
    rel = p.slice('/__three__/'.length);
  } else if (p.startsWith('/vendor/three/')) {
    rel = p.slice('/vendor/three/'.length);
    if (rel === 'three.module.js' || rel === 'three.module.min.js' || rel === 'three.core.js' || rel === 'three.core.min.js') {
      rel = `build/${rel}`;
    } else if (rel.startsWith('addons/')) {
      rel = `examples/jsm/${rel.slice('addons/'.length)}`;
    }
  } else if (host === 'cdn.jsdelivr.net' || host === 'unpkg.com' || host === 'esm.sh' || host === 'threejs.org') {
    // e.g. /npm/three@0.180.0/build/three.module.js or /npm/three@0.180.0/examples/jsm/controls/OrbitControls.js
    const m = p.match(/(?:^|\/)(?:npm\/)?three(?:@[^/]+)?\/(.+)$/i);
    if (m) {
      rel = m[1];
      if (rel.startsWith('addons/')) rel = `examples/jsm/${rel.slice('addons/'.length)}`;
    } else if (/\/three(?:@[^/]+)?$/i.test(p)) {
      rel = 'build/three.module.js';
    }
  } else if (host === 'cdnjs.cloudflare.com') {
    const m = p.match(/\/ajax\/libs\/three\.js\/[^/]+\/(.+)$/i);
    if (m) {
      const sub = m[1];
      if (sub === 'three.module.js' || sub === 'three.module.min.js' || sub === 'three.min.js') {
        rel = `build/${sub === 'three.min.js' ? 'three.module.min.js' : sub}`;
      } else {
        rel = sub;
      }
    }
  }

  if (!rel) return null;
  rel = rel.replace(/^\/+/, '');
  // Normalize bare module suffix if omitted
  const candidates = [rel];
  if (!path.extname(rel)) candidates.push(`${rel}.js`);
  if (rel.startsWith('addons/')) candidates.push(`examples/jsm/${rel.slice('addons/'.length)}`);
  for (const c of candidates) {
    const abs = path.resolve(THREE_PKG_ROOT, c);
    if (abs.startsWith(THREE_PKG_ROOT + path.sep) && fs.existsSync(abs) && fs.statSync(abs).isFile()) {
      return abs;
    }
  }
  return null;
}

function analyzeCenterPixels(pngPath) {
  const w = 240, h = 135;
  const res = spawnSync(FFMPEG_BIN, [
    '-v', 'error', '-threads', '2', '-filter_threads', '2', '-i', pngPath,
    '-vf', `scale=${w}:${h}`, '-threads', '2', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-',
  ], { maxBuffer: 4 * 1024 * 1024, timeout: 15000 });
  const buf = res.stdout;
  if (!buf || buf.length < w * h * 3) {
    return { center_std: 0, fg_ratio: 0, edge_p95: 0, mean_lum: 0, canvas_non_empty: false };
  }
  const y0 = Math.floor(h * 0.12), y1 = Math.floor(h * 0.86);
  const x0 = Math.floor(w * 0.06), x1 = Math.floor(w * 0.94);
  const br = [], bg = [], bb = [];
  const pushBg = (x, y) => {
    const i = (y * w + x) * 3;
    br.push(buf[i]); bg.push(buf[i + 1]); bb.push(buf[i + 2]);
  };
  for (let x = x0; x < x1; x++) { pushBg(x, y0); pushBg(x, y1 - 1); }
  for (let y = y0; y < y1; y++) { pushBg(x0, y); pushBg(x1 - 1, y); }
  br.sort((a, b) => a - b); bg.sort((a, b) => a - b); bb.sort((a, b) => a - b);
  const mid = br.length >> 1;
  const bgr = br[mid], bgg = bg[mid], bgb = bb[mid];

  let fgCnt = 0, total = 0, sumL = 0, sumL2 = 0;
  const grads = [];
  for (let y = y0; y < y1 - 1; y++) {
    for (let x = x0; x < x1 - 1; x++) {
      const i = (y * w + x) * 3;
      const r = buf[i], g = buf[i + 1], b = buf[i + 2];
      const dr = r - bgr, dg = g - bgg, db = b - bgb;
      if (dr * dr + dg * dg + db * db > 18 * 18) fgCnt++;
      const lum = 0.299 * r + 0.587 * g + 0.114 * b;
      sumL += lum; sumL2 += lum * lum; total++;
      const iR = (y * w + (x + 1)) * 3;
      const iD = ((y + 1) * w + x) * 3;
      const gx = (Math.abs(r - buf[iR]) + Math.abs(g - buf[iR + 1]) + Math.abs(b - buf[iR + 2])) / 3;
      const gy = (Math.abs(r - buf[iD]) + Math.abs(g - buf[iD + 1]) + Math.abs(b - buf[iD + 2])) / 3;
      grads.push(gx + gy);
    }
  }
  const meanL = sumL / Math.max(1, total);
  const centerStd = Math.sqrt(Math.max(0, sumL2 / Math.max(1, total) - meanL * meanL));
  const fgRatio = fgCnt / Math.max(1, total);
  grads.sort((a, b) => a - b);
  const edgeP95 = grads.length ? grads[Math.floor(grads.length * 0.95)] : 0;
  const canvasNonEmpty = fgRatio >= 0.012 && edgeP95 >= 4.0;
  return {
    center_std: Number(centerStd.toFixed(2)),
    fg_ratio: Number(fgRatio.toFixed(4)),
    edge_p95: Number(edgeP95.toFixed(2)),
    mean_lum: Number(meanL.toFixed(1)),
    canvas_non_empty: canvasNonEmpty,
  };
}

function rmsImageDiff(pngA, pngB) {
  const w = 240, h = 135;
  const load = p => spawnSync(FFMPEG_BIN, [
    '-v', 'error', '-threads', '2', '-filter_threads', '2', '-i', p,
    '-vf', `scale=${w}:${h}`, '-threads', '2', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-',
  ], { maxBuffer: 4 * 1024 * 1024, timeout: 15000 }).stdout;
  const a = load(pngA);
  const b = load(pngB);
  if (!a || !b || a.length !== b.length || a.length === 0) return 0;
  let sumSq = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    sumSq += d * d;
  }
  return Number(Math.sqrt(sumSq / a.length).toFixed(2));
}

function prepareHtmlForServing(rawHtml) {
  // Only inject an importmap if the HTML uses bare `from 'three'` WITHOUT any importmap.
  const hasImportMap = /<script[^>]*type=["']importmap["'][^>]*>/i.test(rawHtml);
  if (!hasImportMap && /from\s+['"]three(\/addons\/)?/.test(rawHtml)) {
    const inject = `<script type="importmap">\n${JSON.stringify({
      imports: {
        three: '/__three__/build/three.module.js',
        'three/addons/': '/__three__/examples/jsm/',
      },
    }, null, 2)}\n</script>\n`;
    if (/<head[^>]*>/i.test(rawHtml)) {
      return rawHtml.replace(/<head[^>]*>/i, m => `${m}\n${inject}`);
    }
    return inject + rawHtml;
  }
  return rawHtml;
}

function startStaticServer(wsDir, entryHtmlContent) {
  return new Promise((resolve, reject) => {
    const server = http.createServer((req, res) => {
      const urlPath = decodeURIComponent((req.url || '/').split('?')[0]);
      if (urlPath === '/' || urlPath === '/_entry.html') {
        res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'no-store' });
        res.end(entryHtmlContent);
        return;
      }
      const localThree = resolveLocalThreeAsset(`http://127.0.0.1${urlPath}`);
      if (localThree) {
        const ext = path.extname(localThree).toLowerCase();
        res.writeHead(200, { 'Content-Type': MIME_BY_EXT[ext] || 'application/octet-stream' });
        fs.createReadStream(localThree).pipe(res);
        return;
      }
      const rel = urlPath.replace(/^\/+/, '');
      const abs = path.resolve(wsDir, rel);
      if (abs.startsWith(wsDir + path.sep) && fs.existsSync(abs) && fs.statSync(abs).isFile()) {
        const ext = path.extname(abs).toLowerCase();
        res.writeHead(200, { 'Content-Type': MIME_BY_EXT[ext] || 'application/octet-stream' });
        fs.createReadStream(abs).pipe(res);
        return;
      }
      res.writeHead(404);
      res.end('Not Found');
    });
    server.on('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      resolve({ server, port: addr.port });
    });
  });
}

(async () => {
  const htmlPath = path.resolve(htmlPathArg);
  const outDir = path.resolve(outDirArg);
  fs.mkdirSync(outDir, { recursive: true });
  const wsDir = path.dirname(htmlPath);
  const rawHtml = fs.readFileSync(htmlPath, 'utf8');
  const servedHtml = prepareHtmlForServing(rawHtml);

  const { server, port } = await startStaticServer(wsDir, servedHtml);
  const errors = [];
  let hasCanvas = false;
  let frameHashes = {};
  let motionDetected = false;
  let motionDiffRms = 0;
  let orbitChanged = false;
  let orbitDiffRms = 0;
  let pixelStats = { center_std: 0, fg_ratio: 0, edge_p95: 0, mean_lum: 0, canvas_non_empty: false };

  const launchArgs = [
    '--disable-dev-shm-usage',
    '--use-gl=angle',
    '--use-angle=swiftshader',
    '--enable-unsafe-swiftshader',
  ];
  if (process.env.BENCH_DOCKER_SANDBOX === '1') {
    launchArgs.push('--no-sandbox');
  }
  const browser = await chromium.launch({
    headless: true,
    args: launchArgs,
  });

  try {
    const context = await browser.newContext({ viewport: { width: 960, height: 540 } });

    // Intercept ANY external CDN Three.js request and fulfill from local node_modules/three@0.180.0
    await context.route('**/*', route => {
      const reqUrl = route.request().url();
      if (reqUrl.startsWith(`http://127.0.0.1:${port}/`) || reqUrl.startsWith('data:') || reqUrl.startsWith('blob:')) {
        return route.continue();
      }
      const localThree = resolveLocalThreeAsset(reqUrl);
      if (localThree) {
        const ext = path.extname(localThree).toLowerCase();
        return route.fulfill({
          status: 200,
          contentType: MIME_BY_EXT[ext] || 'application/javascript; charset=utf-8',
          body: fs.readFileSync(localThree),
        });
      }
      // Block unintended external web fonts / trackers cleanly so offline renders never stall
      if (/fonts\.(?:googleapis|gstatic)\.com/i.test(reqUrl)) {
        return route.fulfill({ status: 200, contentType: 'text/css', body: '' });
      }
      return route.abort('blockedbyclient');
    });

    await context.addInitScript(() => {
      let virtualNow = 0;
      let nextId = 1;
      let queue = new Map();
      performance.now = () => virtualNow;
      Date.now = () => 1700000000000 + Math.floor(virtualNow);
      window.requestAnimationFrame = cb => {
        const id = nextId++;
        queue.set(id, cb);
        return id;
      };
      window.cancelAnimationFrame = id => { queue.delete(id); };
      window.__stepVirtualFrame = dtMs => {
        virtualNow += dtMs;
        const batch = Array.from(queue.entries());
        queue = new Map();
        for (const [, cb] of batch) {
          try { cb(virtualNow); } catch (e) { setTimeout(() => { throw e; }, 0); }
        }
        return batch.length;
      };
    });

    const page = await context.newPage();
    page.on('pageerror', e => errors.push(`pageerror: ${e.message}`));
    page.on('console', m => { if (m.type() === 'error') errors.push(`console.error: ${m.text()}`); });

    await page.goto(`http://127.0.0.1:${port}/_entry.html`, { waitUntil: 'networkidle', timeout: 30000 })
      .catch(e => errors.push(`goto: ${e.message}`));
    await page.waitForTimeout(800);

    // Deterministic 3 timestamps: t=0.05s, t=2.0s, t=4.0s
    const capturePoints = [
      { tag: 't0', steps: 2, dt: 25 },
      { tag: 'mid', steps: 12, dt: 166 },
      { tag: 'end', steps: 12, dt: 166 },
    ];
    for (const cp of capturePoints) {
      await page.evaluate(({ steps, dt }) => {
        for (let i = 0; i < steps; i++) window.__stepVirtualFrame(dt);
      }, cp);
      const dst = path.join(outDir, `${cp.tag}.png`);
      await page.screenshot({ path: dst, timeout: 30000 });
      frameHashes[cp.tag] = sha256(fs.readFileSync(dst));
    }

    const t0Png = path.join(outDir, 't0.png');
    const midPng = path.join(outDir, 'mid.png');
    const endPng = path.join(outDir, 'end.png');
    motionDiffRms = Math.max(rmsImageDiff(t0Png, midPng), rmsImageDiff(midPng, endPng));
    motionDetected = new Set(Object.values(frameHashes)).size >= 2 && motionDiffRms >= 0.4;
    hasCanvas = await page.evaluate(() => Boolean(document.querySelector('canvas, svg')));

    if (fs.existsSync(midPng)) {
      pixelStats = analyzeCenterPixels(midPng);
    }

    // OrbitControls interactive drag probe (drag horizontally across canvas center)
    const orbitPng = path.join(outDir, 'orbit.png');
    try {
      await page.mouse.move(480, 270);
      await page.mouse.down();
      await page.mouse.move(680, 230, { steps: 8 });
      await page.mouse.up();
      await page.evaluate(() => {
        for (let i = 0; i < 6; i++) window.__stepVirtualFrame(16);
      });
      await page.screenshot({ path: orbitPng, timeout: 30000 });
      orbitDiffRms = rmsImageDiff(endPng, orbitPng);
      orbitChanged = orbitDiffRms >= 1.5;
    } catch (e) {
      errors.push(`orbit_probe: ${e.message}`);
    }

    await context.close();

    // Build 3-frame strip (1440x270)
    const stripPath = path.join(outDir, 'strip.png');
    const st = spawnSync(FFMPEG_BIN, [
      '-y', '-hide_banner', '-loglevel', 'error',
      '-filter_threads', '2', '-filter_complex_threads', '2',
      '-threads', '2', '-i', t0Png,
      '-threads', '2', '-i', midPng,
      '-threads', '2', '-i', endPng,
      '-filter_complex', '[0:v]scale=480:270[a];[1:v]scale=480:270[b];[2:v]scale=480:270[c];[a][b][c]hstack=inputs=3',
      '-threads', '2',
      stripPath,
    ], { encoding: 'utf8', timeout: 30000 });
    if (st.status !== 0) errors.push(`ffmpeg_strip: ${st.stderr}`);
  } catch (e) {
    errors.push(`fatal: ${e.message}`);
  } finally {
    await browser.close();
    server.close();
  }

  const report = {
    html_path: htmlPath,
    three_version: '0.180.0-local',
    runtime_clean: errors.length === 0,
    errors,
    has_canvas: hasCanvas,
    canvas_non_empty: pixelStats.canvas_non_empty,
    pixel_stats: pixelStats,
    motion_detected: motionDetected,
    motion_diff_rms: motionDiffRms,
    orbit_changed: orbitChanged,
    orbit_diff_rms: orbitDiffRms,
    frame_hashes: frameHashes,
  };
  fs.writeFileSync(path.join(outDir, 'render.json'), JSON.stringify(report, null, 2) + '\n');
  console.log(JSON.stringify(report));
})();
