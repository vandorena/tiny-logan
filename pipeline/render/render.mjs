// Playwright driver: node pipeline/render/render.mjs data/render/main/manifest.json [--force]
// Writes <dir>/color/<id>.png, <dir>/height/<id>.png and <dir>/results.json (sha256 per frame).
// A shot with any tile load error or incomplete load is DROPPED (not written) and reported.
import { build } from 'esbuild';
import { chromium } from 'playwright';
import { createServer } from 'node:http';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '../..');
const args = process.argv.slice(2);
const manifestPath = path.resolve(args.find((a) => !a.startsWith('--')) || 'data/render/main/manifest.json');
const force = args.includes('--force');
const outDir = path.dirname(manifestPath);

function readEnv() {
  const env = {};
  for (const line of fs.readFileSync(path.join(root, '.env'), 'utf8').split('\n')) {
    const m = line.match(/^([A-Z0-9_]+)=(.*)$/);
    if (m) env[m[1]] = m[2].trim();
  }
  return env;
}
const token = readEnv().CESIUM_ION_TOKEN;
if (!token) throw new Error('CESIUM_ION_TOKEN missing from .env');

// bundle the page
const dist = path.join(here, 'dist');
fs.mkdirSync(dist, { recursive: true });
await build({ entryPoints: [path.join(here, 'src/page.js')], bundle: true, format: 'esm', outfile: path.join(dist, 'page.js'), logLevel: 'warning' });
fs.writeFileSync(path.join(dist, 'index.html'), '<!doctype html><html><body style="margin:0"><script type="module" src="/page.js"></script></body></html>');
const dracoDir = path.join(here, 'node_modules/three/examples/jsm/libs/draco/gltf');

const types = { '.html': 'text/html', '.js': 'text/javascript', '.wasm': 'application/wasm' };
const server = createServer((req, res) => {
  const url = req.url.split('?')[0];
  const file = url.startsWith('/draco/') ? path.join(dracoDir, url.slice(7)) : path.join(dist, url === '/' ? 'index.html' : url);
  fs.readFile(file, (err, data) => {
    if (err) { res.writeHead(404); return res.end(); }
    res.writeHead(200, { 'content-type': types[path.extname(file)] || 'application/octet-stream' });
    res.end(data);
  });
}).listen(0);
const port = server.address().port;

const browser = await chromium.launch({ args: ['--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist'] });
const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
const resultsPath = path.join(outDir, 'results.json');
const results = fs.existsSync(resultsPath) && !force ? JSON.parse(fs.readFileSync(resultsPath, 'utf8')) : {};
for (const d of ['color', 'height']) fs.mkdirSync(path.join(outDir, d), { recursive: true });

const sha = (b) => createHash('sha256').update(b).digest('hex');
const save = (p, dataURL) => { const b = Buffer.from(dataURL.split(',')[1], 'base64'); fs.writeFileSync(p + '.tmp', b); fs.renameSync(p + '.tmp', p); return sha(b); };

let dropped = 0;
for (const m of manifest.manifests) {
  const page = await browser.newPage({ viewport: { width: 256, height: 256 } });
  page.on('console', (msg) => { if (msg.type() === 'error') console.error('  [page]', msg.text()); });
  await page.goto(`http://localhost:${port}/`);
  await page.waitForFunction(() => typeof window.setup === 'function');
  console.log('GPU:', await page.evaluate(() => {
    const gl = document.createElement('canvas').getContext('webgl2');
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    return ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : 'unknown';
  }));
  await page.evaluate(([c, t, o]) => window.setup(c, t, o), [m.camera, token, m.render_opts || {}]);
  if (m.render_opts) console.log('render opts:', JSON.stringify(m.render_opts));
  const probeErr = await page.evaluate(([p, s]) => window.checkProbes(p, s), [m.probes, m.shots[0]]);
  console.log(`registration check: worst probe error ${probeErr.toFixed(4)} px`);
  if (probeErr > 0.05) throw new Error('three.js camera disagrees with geo.py');

  for (const shot of m.shots) {
    if (results[shot.id]?.ok && !force) continue;
    const r = await page.evaluate((s) => window.renderShot(s), shot);
    const ok = r.loaded && r.errors.length === 0;
    if (!ok) {
      dropped++;
      results[shot.id] = { ok: false, loaded: r.loaded, errors: r.errors.slice(0, 5), ms: r.ms };
      console.log(`DROP ${shot.id}  loaded=${r.loaded} errors=${r.errors.length}`);
    } else {
      results[shot.id] = { ok: true, ms: r.ms, shot,
        color_sha256: save(path.join(outDir, 'color', shot.id + '.png'), r.color),
        height_sha256: save(path.join(outDir, 'height', shot.id + '.png'), r.height) };
      console.log(`ok   ${shot.id}  ${(r.ms / 1000).toFixed(1)}s`);
    }
    fs.writeFileSync(resultsPath, JSON.stringify(results, null, 1));
  }
  await page.close();
}
await browser.close();
server.close();
console.log(`done. dropped ${dropped}`);
