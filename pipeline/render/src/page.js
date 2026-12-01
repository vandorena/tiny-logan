// Browser side of the renderer. Exposes window.setup(camera, token) and window.renderShot(shot).
// World space = local ENU (metres) at the map origin; the tileset group maps ECEF -> ENU.
import * as THREE from 'three';
import { TilesRenderer } from '3d-tiles-renderer';
import { CesiumIonAuthPlugin, GLTFExtensionsPlugin, TileCompressionPlugin } from '3d-tiles-renderer/plugins';
import { DRACOLoader } from 'three/examples/jsm/loaders/DRACOLoader.js';

const SIZE = 2048;
const MISSING = 0xff00ff; // magenta = "no geometry", easy to detect

let renderer, scene, camera, tiles, heightRT, heightMat, cam;
let cullCam = null, cullPad = 0; // with the sea clamp, raised water comes from tiles just outside the frame
// Optional sea-level clamp: Google's water mesh sags metres below MSL and steps between tile patches,
// which at 30 deg tilt shifts the texture 3.77 px per metre. Raising sub-sea vertices to MSL flattens it.
const seaUniform = { value: -1e9 }; // ellipsoidal metres; -1e9 = off
const SEA_CLAMP = /* glsl */ `
    w.z = max(w.z, uSea - dot(w.xy, w.xy) / (2.0 * 6371000.0)); // MSL in local ENU (curvature drop)`;

function patchSeaClamp(mat) {
  if (mat.userData.seaClamp) return;
  mat.userData.seaClamp = true;
  mat.onBeforeCompile = (sh) => {
    sh.uniforms.uSea = seaUniform;
    sh.vertexShader = 'uniform float uSea;\n' + sh.vertexShader.replace('#include <project_vertex>', `
    vec4 w = modelMatrix * vec4(transformed, 1.0);${SEA_CLAMP}
    vec4 mvPosition = viewMatrix * w;
    gl_Position = projectionMatrix * mvPosition;`);
  };
  mat.customProgramCacheKey = () => 'seaClamp';
  mat.needsUpdate = true;
}
const errors = []; // cleared only after being reported, so setup errors count against the first shot

const heightVert = /* glsl */ `
  uniform float uSea;
  out float vUp;
  void main() {
    vec4 w = modelMatrix * vec4(position, 1.0);${SEA_CLAMP}
    vUp = w.z;                       // ENU up, metres
    gl_Position = projectionMatrix * viewMatrix * w;
  }`;
const heightFrag = /* glsl */ `
  in float vUp;
  out vec4 outColor;
  void main() {
    // h = (R<<16 | G<<8 | B) / 100 - 200   (cm resolution, -200..+167572 m)
    float v = floor((vUp + 200.0) * 100.0 + 0.5);
    float r = floor(v / 65536.0);
    float g = floor(mod(v / 256.0, 256.0));
    float b = mod(v, 256.0);
    outColor = vec4(r / 255.0, g / 255.0, b / 255.0, 1.0);
  }`;

window.setup = async (cameraSpec, token, opts = {}) => {
  cam = cameraSpec;
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = SIZE;
  document.body.appendChild(canvas);
  renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(1);
  renderer.setSize(SIZE, SIZE, false);
  renderer.setClearColor(MISSING, 1);

  heightRT = new THREE.WebGLRenderTarget(SIZE, SIZE, { samples: 0, depthBuffer: true,
    minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter });
  if (opts.seaLevel != null) seaUniform.value = opts.seaLevel;
  heightMat = new THREE.ShaderMaterial({ vertexShader: heightVert, fragmentShader: heightFrag, uniforms: { uSea: seaUniform },
    glslVersion: THREE.GLSL3, side: THREE.DoubleSide });

  scene = new THREE.Scene();
  camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 1, 60000);

  // Fixed camera: never moves, only the frustum window changes per shot (whole pixels).
  const v = new THREE.Vector3(...cam.view_dir);
  camera.position.copy(v.clone().multiplyScalar(-25000));
  camera.up.set(...cam.screen_up);
  camera.lookAt(0, 0, 0);
  camera.updateMatrixWorld(true);

  tiles = new TilesRenderer();
  const draco = new DRACOLoader().setDecoderPath('/draco/');
  tiles.registerPlugin(new CesiumIonAuthPlugin({ apiToken: token, assetId: '2275207', autoRefreshToken: true }));
  tiles.registerPlugin(new GLTFExtensionsPlugin({ dracoLoader: draco }));
  tiles.registerPlugin(new TileCompressionPlugin());
  tiles.errorTarget = opts.errorTarget ?? 2;
  tiles.lruCache.minSize = 3000;
  tiles.lruCache.maxSize = 8000;
  if (opts.seaLevel != null) tiles.addEventListener('load-model', ({ scene: m }) =>
    m.traverse((o) => { if (o.material) [].concat(o.material).forEach(patchSeaClamp); }));
  tiles.addEventListener('load-error', (e) => errors.push(String(e.url || e.error?.message || e.error)));

  const m = new THREE.Matrix4().set(...cam.ecef_to_enu_rowmajor);
  tiles.group.matrixAutoUpdate = false;
  tiles.group.matrix.copy(m);
  tiles.group.updateMatrixWorld(true);
  scene.add(tiles.group);
  if (opts.seaLevel != null) {
    cullPad = opts.cullPadPx ?? 128;
    cullCam = camera.clone();
    tiles.setCamera(cullCam);
  } else tiles.setCamera(camera);
  return true;
};

function setFrustum(shot) {
  const s = cam.m_per_px;
  camera.left = shot.x * s;
  camera.right = (shot.x + shot.w) * s;
  camera.top = -shot.y * s;
  camera.bottom = -(shot.y + shot.h) * s;
  camera.updateProjectionMatrix();
  if (cullCam) {
    // same pose and pixel size, frame padded on every side, so LOD choice matches the unpadded camera
    const p = cullPad * s;
    Object.assign(cullCam, { left: camera.left - p, right: camera.right + p, top: camera.top + p, bottom: camera.bottom - p });
    cullCam.updateProjectionMatrix();
    cullCam.updateMatrixWorld(true);
    tiles.setResolution(cullCam, shot.w + 2 * cullPad, shot.h + 2 * cullPad);
  } else tiles.setResolutionFromRenderer(camera, renderer);
}

// Registration self-check: project ENU probes with the three.js camera, compare to geo.py.
window.checkProbes = (probes, shot) => {
  setFrustum(shot);
  let worst = 0;
  for (const p of probes) {
    const ndc = new THREE.Vector3(...p.enu).project(camera);
    const x = shot.x + (ndc.x + 1) / 2 * shot.w;
    const y = shot.y + (1 - ndc.y) / 2 * shot.h;
    worst = Math.max(worst, Math.hypot(x - p.px[0], y - p.px[1]));
  }
  return worst;
};

const frame = () => new Promise((r) => requestAnimationFrame(r));

async function waitLoaded(timeoutMs) {
  const t0 = performance.now();
  let stable = 0;
  while (performance.now() - t0 < timeoutMs) {
    camera.updateMatrixWorld();
    tiles.update();
    renderer.render(scene, camera);
    await frame();
    const st = tiles.stats;
    const busy = st.queued + st.downloading + st.parsing;
    stable = (tiles.root && busy === 0 && !tiles.isLoading && tiles.loadProgress === 1) ? stable + 1 : 0;
    if (stable >= 12) return true;
  }
  return false;
}

function rtToPngDataURL(rt) {
  const buf = new Uint8Array(SIZE * SIZE * 4);
  renderer.readRenderTargetPixels(rt, 0, 0, SIZE, SIZE, buf);
  const c = document.createElement('canvas');
  c.width = c.height = SIZE;
  const ctx = c.getContext('2d');
  const img = ctx.createImageData(SIZE, SIZE);
  const row = SIZE * 4;
  for (let y = 0; y < SIZE; y++) img.data.set(buf.subarray((SIZE - 1 - y) * row, (SIZE - y) * row), y * row); // flip GL rows
  ctx.putImageData(img, 0, 0);
  return c.toDataURL('image/png');
}

window.renderShot = async (shot, timeoutMs = 180000) => {
  setFrustum(shot);
  const t0 = performance.now();
  const loaded = await waitLoaded(timeoutMs);

  // colour pass -> canvas
  scene.overrideMaterial = null;
  renderer.setRenderTarget(null);
  renderer.setClearColor(MISSING, 1);
  renderer.render(scene, camera);
  const color = renderer.domElement.toDataURL('image/png');

  // height pass -> RT (no MSAA, so encoded values never blend)
  scene.overrideMaterial = heightMat;
  renderer.setRenderTarget(heightRT);
  renderer.setClearColor(0x000000, 0);
  renderer.clear();
  renderer.render(scene, camera);
  renderer.setRenderTarget(null);
  scene.overrideMaterial = null;
  const height = rtToPngDataURL(heightRT);

  const errs = errors.splice(0);
  return { loaded: loaded && !!tiles.root, errors: errs, ms: Math.round(performance.now() - t0), color, height,
    stats: { ...tiles.stats } };
};
