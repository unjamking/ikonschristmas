// IKONS Christmas 2026 — scene + integration.
// Loader (loader.js) and 2D interface (ui.js) are separate modules; this file owns the WebGL cabin, the tree,
// the wish ornaments, the fire/snow effects and the finale ("the wishes take flight").
import './tokens.css';
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { createWindowFinale, T as FT } from './finale.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { createLoader } from './loader.js';
import { createUI } from './ui.js';
import { getOrnaments, postWish } from './api.js';

const qs = new URLSearchParams(location.search);
const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;
const small = Math.min(innerWidth, innerHeight) < 700;
// Countdown target: Christmas 2026, the visitor's local midnight. ?countdown=N (seconds) for rehearsals.
const TARGET = qs.has('countdown') ? new Date(Date.now() + 1000 * +qs.get('countdown')) : new Date(2026, 11, 25, 0, 0, 0);

const loader = createLoader(document.getElementById('loader'));

// ------------------------------------------------------------------ renderer, camera, post
const canvas = document.getElementById('scene');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(devicePixelRatio, small ? 1.5 : 1.75));
renderer.setSize(innerWidth, innerHeight);
renderer.toneMapping = THREE.AgXToneMapping;
renderer.toneMappingExposure = 0.95;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x07090f);
scene.fog = new THREE.Fog(0x0a0807, 9, 26);

const camera = new THREE.PerspectiveCamera(40, innerWidth / innerHeight, 0.05, 60);
const HOME = { pos: new THREE.Vector3(0.35, 1.55, 4.3), target: new THREE.Vector3(0.25, 1.32, -0.7) };
function frameHome() {
  // portrait screens: pull back and centre on the tree so it never crops
  const a = camera.aspect;
  camera.fov = a < 1 ? 52 : 40;
  const k = a < 1 ? 1.25 : 1;
  HOME.pos.set(a < 1 ? -0.3 : 0.35, 1.55, 4.3 * k);
  HOME.target.set(a < 1 ? -0.45 : 0.25, 1.32, -0.7);
  camera.updateProjectionMatrix();
}
frameHome();
camera.position.copy(HOME.pos);

const controls = new OrbitControls(camera, canvas);
controls.target.copy(HOME.target);
Object.assign(controls, {
  enableDamping: true, dampingFactor: 0.06, enablePan: false, rotateSpeed: 0.5, zoomSpeed: 0.6,
  minDistance: 0.8, maxDistance: 6.5, minPolarAngle: 1.12, maxPolarAngle: 1.66,
  minAzimuthAngle: -0.55, maxAzimuthAngle: 0.55,
  autoRotate: !reduceMotion, autoRotateSpeed: 0.12,
});
let idleAt = 0;
controls.addEventListener('start', () => { controls.autoRotate = false; idleAt = performance.now(); });
controls.addEventListener('end', () => { idleAt = performance.now(); });

const composer = new EffectComposer(renderer);
composer.addPass(new RenderPass(scene, camera));
const bloom = new UnrealBloomPass(new THREE.Vector2(innerWidth / 2, innerHeight / 2), 0.45, 0.4, 0.95);
// Half-float targets aren't linearly filterable on some GPUs (ANGLE/Metal on Apple Silicon): the blur's low
// mips then upsample as hard squares. Use float when it filters, else 8-bit.
for (const rt of [bloom.renderTargetBright, ...bloom.renderTargetsHorizontal, ...bloom.renderTargetsVertical]) {
  rt.texture.type = renderer.extensions.has('OES_texture_float_linear') ? THREE.FloatType : THREE.UnsignedByteType;
}
composer.addPass(bloom);
composer.addPass(new OutputPass());

addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight;
  frameHome();
  renderer.setSize(innerWidth, innerHeight);
  composer.setSize(innerWidth, innerHeight);
  bloom.setSize(innerWidth / 2, innerHeight / 2);
});

// ------------------------------------------------------------------ loading (real byte progress)
const ASSETS = [  // [url, approx bytes for weighting before Content-Length arrives, label]
  ['/models/cabin.glb', 8.3e6, 'building the cabin'],
  ['/models/ikons_christmas_tree.glb', 2.65e6, 'raising the tree'],
  ['/models/ikons_wish_ornaments.glb', 1.3e6, 'unpacking ornaments'],
  ['/models/props.glb', 2.6e6, 'waking the dog (gently)'],
];
const got = ASSETS.map(() => 0), tot = ASSETS.map(a => a[1]);
const report = (i) => loader.progress(0.92 * got.reduce((s, v) => s + v, 0) / tot.reduce((s, v) => s + v, 0), ASSETS[i][2]);
const gltfLoader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);  // santa.glb is meshopt-compressed
const loadGLB = (i) => new Promise((res, rej) => gltfLoader.load(ASSETS[i][0], res, (e) => {
  if (e.total) tot[i] = e.total;
  got[i] = e.loaded;
  report(i);
}, rej));

const [cabinG, treeG, wishG, propsG, slotsJson, existing] = await Promise.all([
  loadGLB(0), loadGLB(1), loadGLB(2), loadGLB(3).catch(() => null),  // the chair and the dog are optional extras
  fetch('/models/ikons_tree_ornament_positions.json').then(r => r.json()),
  qs.has('demo') ? Promise.resolve(null) : getOrnaments().catch(() => null),  // null = no server: local-only mode
]);
const offline = existing === null;
loader.progress(0.94, 'lighting the fire');

// ------------------------------------------------------------------ cabin + tree
const cabin = cabinG.scene;
scene.add(cabin);
const anchor = (n) => cabin.getObjectByName(n).getWorldPosition(new THREE.Vector3());
cabin.traverse(o => {
  if (!o.isMesh) return;
  const m = o.material;
  m.envMapIntensity = 0.22;  // the room is lit by fire + tree; reflections stay for glossy things only
  if (m.name === 'Embers') m.emissiveIntensity = 3.2;
  if (m.name.startsWith('Glow_')) m.emissiveIntensity = 9;  // oil-lamp flames
  if (m.name === 'WindowGlass' || m.name === 'Frost') o.renderOrder = 2;
  if (/Outside_/.test(o.name)) m.fog = false;
  if (o.name === 'Outside_Trees') m.alphaToCoverage = true;  // soft cut-out edges on the forest cards
});

const tree = treeG.scene;
const treeRoot = tree.getObjectByName('IKONS_ChristmasTree');
tree.position.copy(anchor('Anchor_Tree'));
scene.add(tree);
tree.traverse(o => { if (o.isMesh && o.material.alphaTest > 0) o.material.alphaToCoverage = true; });
const starMats = [];  // the topper is a small assembly (gold frame, amber core, crystal, rays): glow them together
tree.getObjectByName('Star').traverse(o => { if (o.isMesh && !starMats.includes(o.material)) starMats.push(o.material); });
for (const m of starMats) if (m.metalness > 0.5) {  // the gold catches the room's firelight, and keeps a little warmth of its own
  m.envMapIntensity = 2.6;
  m.color.multiplyScalar(1.25);
  m.emissive.set(0xffb85a); m.emissiveIntensity = Math.max(m.emissiveIntensity, 0.09);
  if (m.emissiveMap) m.emissiveMap = null, m.needsUpdate = true;
}
const starBase = starMats.map(m => m.emissiveIntensity);
const bulbMats = [];
tree.getObjectByName('FairyLights').traverse(o => { if (o.isMesh && o.material.emissiveIntensity > 1) bulbMats.push(o.material); });
const bulbBase = bulbMats.map(m => m.emissiveIntensity);

// ------------------------------------------------------------------ lights
scene.add(new THREE.HemisphereLight(0xffd9b0, 0x1a0d06, 0.12));
const FIRE = anchor('Anchor_Fire');
const fireLight = new THREE.PointLight(0xff7a30, 4, 0, 1.8);
fireLight.position.copy(FIRE).add(new THREE.Vector3(0, 0.45, 0.95));
scene.add(fireLight);
const treeGlow = new THREE.PointLight(0xffb066, 1.6, 0, 1.9);
for (const n of ['Anchor_Sconce_0', 'Anchor_Sconce_1']) {  // soft local glow from the wall oil lamps
  if (!cabin.getObjectByName(n)) continue;
  const l = new THREE.PointLight(0xffa050, 0.35, 2.2, 2);
  l.position.copy(anchor(n)); scene.add(l);
}
treeGlow.position.copy(tree.position).add(new THREE.Vector3(0, 1.1, 0.25));
scene.add(treeGlow);
const moon = new THREE.DirectionalLight(0x9db4ff, 0.45);
moon.position.copy(anchor('Anchor_Window')).add(new THREE.Vector3(-1.5, 2.5, -3));
moon.target.position.copy(tree.position);
scene.add(moon, moon.target);
const starLight = new THREE.PointLight(0xffc070, 0, 0, 2);
starLight.position.set(0, 2.7, 0);
treeRoot.add(starLight);

// reflections: capture the lit cabin itself (fire, window, walls) into the environment map
const pmrem = new THREE.PMREMGenerator(renderer);
tree.visible = false;
scene.position.set(0.4, -1.4, -1.0);  // fromScene captures at the origin: move the room so the probe sits mid-cabin
scene.updateMatrixWorld(true);
const envRT = pmrem.fromScene(scene, 0.03, 0.1, 30);
scene.position.set(0, 0, 0);
scene.updateMatrixWorld(true);
tree.visible = true;
scene.environment = envRT.texture;
scene.environmentIntensity = 1.0;

// ------------------------------------------------------------------ shared shader bits
const NOISE = /* glsl */`
  float hash(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
  float noise(vec2 p){ vec2 i = floor(p), f = fract(p); vec2 u = f * f * (3. - 2. * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), u.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), u.x), u.y); }
  float fbm(vec2 p){ float v = 0., a = .5; for (int i = 0; i < 4; i++) { v += a * noise(p); p *= 2.03; a *= .5; } return v; }`;
const uTime = { value: 0 };

function glowTexture() {
  const c = document.createElement('canvas'); c.width = c.height = 128;
  const g = c.getContext('2d'), r = g.createRadialGradient(64, 64, 0, 64, 64, 64);
  r.addColorStop(0, 'rgba(255,255,255,1)'); r.addColorStop(0.25, 'rgba(255,255,255,0.35)'); r.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = r; g.fillRect(0, 0, 128, 128);
  return new THREE.CanvasTexture(c);
}
const GLOW = glowTexture();

// ------------------------------------------------------------------ fire: noise-shaded billboards + embers
const flameMat = (intensity, seed) => new THREE.ShaderMaterial({
  uniforms: { uTime, uSeed: { value: seed }, uIntensity: { value: intensity } },
  transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
  vertexShader: `varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }`,
  fragmentShader: `uniform float uTime, uSeed, uIntensity; varying vec2 vUv; ${NOISE}
    void main(){
      vec2 uv = vUv; float t = uTime * 1.5 + uSeed * 13.;
      vec2 q = vec2(uv.x * 4.5 + uSeed, uv.y * 2.2 - t);
      float n = fbm(q + fbm(q * 1.9 + t * .35));
      float x = abs(uv.x - .5) * 2.;
      float tongues = .6 + .4 * sin(uv.x * 19. + uSeed * 7. + n * 4.);   // separate licks of flame
      float shape = 1. - smoothstep(.0, 1., x / (1.02 - uv.y * .95));
      float h = uv.y * (1.25 - .45 * tongues) + n * .5 - .08;
      float raw = shape * (1. - smoothstep(.1, .85, h)) * smoothstep(.0, .08, uv.y) * (.5 + n);
      float body = smoothstep(.22, .42, raw);   // crisp flame edge instead of a soft cloud
      float core = smoothstep(.5, .8, raw);
      vec3 col = mix(vec3(.75, .12, .015), vec3(1., .42, .06), core) + vec3(.35, .22, .08) * core * core;
      gl_FragColor = vec4(col * body * uIntensity * .55, 1.);
    }`,
});
const flames = new THREE.Group();
flames.position.copy(FIRE);
[[-0.2, 0.36, 0.5, 1.3], [0.03, 0.48, 0.62, 1.6], [0.22, 0.34, 0.46, 1.2]].forEach(([x, w, h, k], i) => {
  const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h).translate(0, h / 2, 0), flameMat(k, i * 0.37));
  m.position.set(x, -0.04, 0.02 * i);
  flames.add(m);
});
scene.add(flames);

function particles(n, make, mat) {
  const g = new THREE.BufferGeometry();
  const pos = new Float32Array(n * 3), seed = new Float32Array(n);
  for (let i = 0; i < n; i++) { make(i, pos, i * 3); seed[i] = Math.random(); }
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('aSeed', new THREE.BufferAttribute(seed, 1));
  const p = new THREE.Points(g, mat);
  p.frustumCulled = false;
  return p;
}
const embers = particles(70, (i, p, o) => { p[o] = (Math.random() - .5) * .55; p[o + 1] = 0; p[o + 2] = (Math.random() - .5) * .2; },
  new THREE.ShaderMaterial({
    uniforms: { uTime }, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    vertexShader: `attribute float aSeed; uniform float uTime; varying float vA;
      void main(){ float life = fract(uTime * (.25 + aSeed * .35) + aSeed * 7.); vec3 p = position;
        p.y += life * .75; p.x += sin(uTime * 3. + aSeed * 40.) * .05 * life;
        vA = (1. - life) * smoothstep(0., .1, life);
        vec4 mv = modelViewMatrix * vec4(p, 1.); gl_PointSize = (1.5 + aSeed * 2.) * (5. / -mv.z) * ${renderer.getPixelRatio().toFixed(2)}; gl_Position = projectionMatrix * mv; }`,
    fragmentShader: `varying float vA; void main(){ float d = length(gl_PointCoord - .5); if (d > .5) discard;
      gl_FragColor = vec4(vec3(1., .45, .1) * 4. * vA * (1. - d * 2.), 1.); }`,
  }));
embers.position.copy(FIRE).add(new THREE.Vector3(0, 0.08, 0));
scene.add(embers);

// candles on the mantel
const candleFlames = [0, 1, 2].map(i => {
  const m = new THREE.Mesh(new THREE.PlaneGeometry(0.045, 0.09).translate(0, 0.035, 0), flameMat(3.5, 2 + i));
  m.position.copy(anchor('Anchor_Candle_' + i));
  const halo = new THREE.Sprite(new THREE.SpriteMaterial({ map: GLOW, color: 0xffa040, blending: THREE.AdditiveBlending, depthWrite: false, opacity: 0.35 }));
  halo.scale.setScalar(0.28); halo.position.y = 0.04; m.add(halo);
  scene.add(m);
  return m;
});

// ------------------------------------------------------------------ snow beyond the window
const WIN = anchor('Anchor_Window');
const win = createWindowFinale({ scene, cabin, loader: gltfLoader, WIN, reduceMotion });
const snow = particles(small ? 900 : 1800, (i, p, o) => {
  p[o] = WIN.x + (Math.random() - .5) * 9; p[o + 1] = Math.random() * 7; p[o + 2] = WIN.z - 0.3 - Math.random() * 6.5;
}, new THREE.ShaderMaterial({
  uniforms: { uTime }, transparent: true, depthWrite: false, fog: false,
  vertexShader: `attribute float aSeed; uniform float uTime; varying float vA;
    void main(){ vec3 p = position; p.y = mod(p.y - uTime * (.35 + aSeed * .4), 7.);
      p.x += sin(uTime * (.4 + aSeed) + aSeed * 30.) * .25;
      vec4 mv = modelViewMatrix * vec4(p, 1.); gl_PointSize = (1. + aSeed * 2.) * (14. / -mv.z) * ${renderer.getPixelRatio().toFixed(2)};
      vA = .55 + aSeed * .4; gl_Position = projectionMatrix * mv; }`,
  fragmentShader: `varying float vA; void main(){ float d = length(gl_PointCoord - .5); if (d > .5) discard;
    gl_FragColor = vec4(vec3(.85, .9, 1.) * .9, vA * (1. - d * 2.)); }`,
}));
scene.add(snow);

// ------------------------------------------------------------------ wreath + mantel garland from the tree's own needle cards
const cardSrc = (() => { let m; tree.getObjectByName('Foliage').traverse(o => { if (!m && o.isInstancedMesh) m = o; }); return m; })();
const bowSrc = (() => { let m; tree.getObjectByName('Decorations').traverse(o => { if (!m && o.isMesh) m = o; }); return m; })();
function greenery(points, scale) {
  const im = new THREE.InstancedMesh(cardSrc.geometry, cardSrc.material, points.length);
  const M = new THREE.Matrix4(), q = new THREE.Quaternion(), e = new THREE.Euler();
  points.forEach((p, i) => {
    e.set(Math.random() * 6.3, Math.random() * 6.3, Math.random() * 6.3);
    M.compose(p, q.setFromEuler(e), new THREE.Vector3().setScalar(scale * (0.8 + Math.random() * 0.4)));
    im.setMatrixAt(i, M);
  });
  if (cardSrc.instanceColor) {  // depth tint lives in vertex colour; keep instances at full tone
    for (let i = 0; i < points.length; i++) im.setColorAt(i, new THREE.Color(1, 1, 1));
  }
  scene.add(im);
  return im;
}
const W0 = anchor('Anchor_Wreath');
const wreathPts = Array.from({ length: 260 }, (_, i) => {
  const a = i / 260 * Math.PI * 2, r = 0.24 + (Math.random() - .5) * .07;
  return new THREE.Vector3(W0.x + Math.cos(a) * r, W0.y + Math.sin(a) * r, W0.z + 0.06 + Math.random() * .05);
});
greenery(wreathPts, 1.3);
const GL = anchor('Anchor_Garland_L'), GR = anchor('Anchor_Garland_R');
const garlandPath = (s) => new THREE.Vector3().lerpVectors(GL, GR, s).add(new THREE.Vector3(0, -0.16 * Math.sin(Math.PI * s) - 0.02, 0.03));
greenery(Array.from({ length: 170 }, (_, i) => garlandPath(i / 169).add(new THREE.Vector3(0, (Math.random() - .5) * .06, (Math.random() - .5) * .06))), 1.1);
if (bowSrc) {
  const bow = new THREE.Mesh(bowSrc.geometry, bowSrc.material);
  bow.position.set(W0.x, W0.y - 0.26, W0.z + 0.12);
  bow.scale.setScalar(0.9);
  scene.add(bow);
}
const garlandBulbs = new THREE.InstancedMesh(new THREE.SphereGeometry(0.012, 8, 6),
  new THREE.MeshStandardMaterial({ color: 0xffd9a0, emissive: 0xffa050, emissiveIntensity: 6 }), 36);
for (let i = 0; i < 22; i++) garlandBulbs.setMatrixAt(i, new THREE.Matrix4().setPosition(garlandPath((i + 0.5) / 22).add(new THREE.Vector3(0, -0.02, 0.06))));
for (let i = 0; i < 14; i++) {  // and a ring of them on the wreath
  const a = i / 14 * Math.PI * 2;
  garlandBulbs.setMatrixAt(22 + i, new THREE.Matrix4().setPosition(W0.x + Math.cos(a) * 0.25, W0.y + Math.sin(a) * 0.25, W0.z + 0.12));
}
scene.add(garlandBulbs);

// ------------------------------------------------------------------ wish ornaments (instanced per variant)
const slots = slotsJson.slots, R0 = slotsJson.templateRadius, CAP = slots.length;
const mkInst = (geo, mat) => { const m = new THREE.InstancedMesh(geo, mat, CAP); m.count = 0; m.frustumCulled = false; treeRoot.add(m); return m; };
const capSrc = wishG.scene.getObjectByName('WishCap');
const iCap = mkInst(capSrc.geometry, capSrc.material);
const iThread = mkInst(new THREE.CylinderGeometry(0.00045, 0.00045, 1, 4).translate(0, -0.5, 0), capSrc.material);
const wishMats = new Set();
wishG.scene.traverse(o => { if (o.isMesh && o.material.name === 'Bulb_WarmWhite') o.material.emissiveIntensity = 1.4; });  // tiny lit windows / lantern flames
const variants = new Map(slotsJson.variants.map(v => {
  const meshes = [];
  wishG.scene.getObjectByName('Wish_' + v.name).traverse(o => { if (o.isMesh) { meshes.push(mkInst(o.geometry, o.material)); wishMats.add(o.material); } });
  return [v.name, { ...v, meshes, used: 0 }];
}));
// Ornaments carry a little of their own light so they read from across the room, and catch the fire.
const WARM = new THREE.Color(1, 0.65, 0.3);
for (const m of wishMats) if (m.name !== 'Bulb_WarmWhite') {
  m.userData.c0 = m.color.clone().lerp(WARM, 0.35);
  m.emissive.copy(m.userData.c0); m.emissiveIntensity = 0.14;
  m.envMapIntensity = 1.6;
}
// Edge light: the ornament's own colour brightens toward its silhouette, so each piece reads as lit glass/metal.
for (const m of wishMats) if (m.name !== 'Bulb_WarmWhite') m.onBeforeCompile = (sh) => {
  sh.fragmentShader = sh.fragmentShader.replace('#include <emissivemap_fragment>',
    '#include <emissivemap_fragment>\n totalEmissiveRadiance *= .55 + 3.2 * pow(1. - saturate(dot(normal, normalize(vViewPosition))), 2.5);');
};
// Sparkles circling the visitor's own ornaments, so they can find them on the tree.
const sparks = (() => {
  const N = 7, mat = new THREE.ShaderMaterial({
    uniforms: { uTime, uH: { value: 1 } }, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, fog: false,
    vertexShader: `attribute float aK, aR; uniform float uTime, uH; varying float vA;
      void main(){ float a = aK * 6.2832 + uTime * .7;
        vec3 p = position + vec3(cos(a), .45 * sin(2. * a + uTime * .9), sin(a)) * aR * 1.55;
        vec4 mv = modelViewMatrix * vec4(p, 1.); vA = .55 + .45 * sin(uTime * 3.1 + aK * 23.);
        gl_PointSize = aR * .9 * projectionMatrix[1][1] * uH / -mv.z; gl_Position = projectionMatrix * mv; }`,
    fragmentShader: `varying float vA; void main(){ vec2 q = abs(gl_PointCoord - .5) * 2.; float d = length(q);
      float star = max(0., 1. - d * 1.6) + max(0., 1. - q.x * 6.) * max(0., 1. - q.y) + max(0., 1. - q.y * 6.) * max(0., 1. - q.x);
      if (star <= .01) discard; gl_FragColor = vec4(vec3(1., .82, .5) * star * vA * 1.6, 1.); }`,
  });
  const g = new THREE.BufferGeometry(), pts = new THREE.Points(g, mat);
  pts.frustumCulled = false; pts.renderOrder = 2;
  treeRoot.add(pts);
  const sizeH = () => { mat.uniforms.uH.value = renderer.domElement.height / 2; };
  sizeH(); addEventListener('resize', sizeH);
  return {
    update(slotIds) {
      const pos = [], k = [], r = [];
      for (const id of slotIds) for (let i = 0; i < N; i++) { pos.push(...slots[id].c); k.push(i / N); r.push(slots[id].r); }
      g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
      g.setAttribute('aK', new THREE.Float32BufferAttribute(k, 1));
      g.setAttribute('aR', new THREE.Float32BufferAttribute(r, 1));
    },
  };
})();
const taken = new Set(), hung = [];  // hung: { slot, v, k, at }
const isMine = new Set();  // slots holding this visitor's own wishes
const tmp = { M: new THREE.Matrix4(), Q: new THREE.Quaternion(), P: new THREE.Vector3(), S: new THREE.Vector3() };
const Y = new THREE.Vector3(0, 1, 0), ZERO = new THREE.Matrix4().makeScale(0, 0, 0);

function finalMatrix(slotIdx, v, out) {
  const s = slots[slotIdx], { Q, P, S } = tmp;
  if (v.face) Q.setFromAxisAngle(Y, Math.atan2(s.c[0], s.c[2]) + (((slotIdx * 0.618) % 1) - 0.5) * 0.6);
  else Q.fromArray(s.q);
  S.setScalar(s.r / R0);
  if (v.clip) P.fromArray(s.c); else P.fromArray(s.p).y -= s.drop;
  return out.compose(P, Q, S);
}
function setThread(slotIdx, v, frac) {
  const s = slots[slotIdx];
  if (v.clip || frac <= 0) { iCap.setMatrixAt(slotIdx, ZERO); iThread.setMatrixAt(slotIdx, ZERO); }
  else {
    iCap.setMatrixAt(slotIdx, finalMatrix(slotIdx, v, tmp.M));
    tmp.M.compose(tmp.P.fromArray(s.p), new THREE.Quaternion(), tmp.S.set(1, s.drop * frac, 1));
    iThread.setMatrixAt(slotIdx, tmp.M);
  }
  iCap.instanceMatrix.needsUpdate = iThread.instanceMatrix.needsUpdate = true;
}
function setVariantMatrix(v, k, m) {
  for (const mesh of v.meshes) { mesh.setMatrixAt(k, m); mesh.instanceMatrix.needsUpdate = true; }
}
// cap + thread InstancedMeshes are indexed by slot id; make sure every index below the highest is defined
function growCapCount(slotIdx) {
  for (let i = iCap.count; i <= slotIdx; i++) { iCap.setMatrixAt(i, ZERO); iThread.setMatrixAt(i, ZERO); }
  iCap.count = iThread.count = Math.max(iCap.count, slotIdx + 1);
}
function hang(slotIdx, name, at = Date.now()) {
  const v = variants.get(name);
  if (!v || taken.has(slotIdx) || slotIdx >= CAP) return null;
  taken.add(slotIdx);
  const k = v.used++;
  for (const mesh of v.meshes) mesh.count = v.used;
  setVariantMatrix(v, k, finalMatrix(slotIdx, v, tmp.M));
  growCapCount(slotIdx);
  setThread(slotIdx, v, 1);
  const h = { slot: slotIdx, v, k, at };
  hung.push(h);
  return h;
}
// same rule as the server: first free slot (fill order) with room for the piece
const firstFit = (v) => slots.findIndex((s, i) => !taken.has(i) && s.t >= v.tail);

if (existing) existing.ornaments.forEach(o => hang(o.slot, o.variant, Date.parse(o.at)));
if (qs.has('demo')) {  // rehearsal: ?demo=N hangs N random ornaments locally
  const names = [...variants.keys()];
  for (let i = 0; i < Math.min(+qs.get('demo') || 120, CAP); i++) {
    const v = variants.get(names[(i * 17 + 5) % names.length]);
    const s = firstFit(v);
    if (s >= 0) hang(s, v.name);
  }
}

// ------------------------------------------------------------------ arrival of a new wish
const flights = [];
function sparkle(pos) {
  const n = 36, g = new THREE.BufferGeometry(), p = new Float32Array(n * 3), vel = [];
  for (let i = 0; i < n; i++) {
    p.set([pos.x, pos.y, pos.z], i * 3);
    vel.push(new THREE.Vector3().randomDirection().multiplyScalar(0.25 + Math.random() * 0.45));
  }
  g.setAttribute('position', new THREE.BufferAttribute(p, 3));
  const pts = new THREE.Points(g, new THREE.PointsMaterial({ color: 0xffd27a, size: 0.025, map: GLOW, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending }));
  pts.frustumCulled = false;
  scene.add(pts);
  const pulse = new THREE.PointLight(0xffc070, 3, 1.5, 2);
  pulse.position.copy(pos);
  scene.add(pulse);
  flights.push({ t0: performance.now(), dur: 1400, step(t) {
    for (let i = 0; i < n; i++) { p[i * 3] += vel[i].x * 0.016; p[i * 3 + 1] += vel[i].y * 0.016 - 0.0015 * t; p[i * 3 + 2] += vel[i].z * 0.016; }
    g.attributes.position.needsUpdate = true;
    pts.material.opacity = 1 - t; pulse.intensity = 3 * (1 - t);
  }, end() { scene.remove(pts, pulse); g.dispose(); } });
}
// The tree turns on its stand so a new wish always lands on the side facing the visitor.
const starNode = tree.getObjectByName('Star'), starYaw = starNode.rotation.y;
let turn = null;
function presentSlot(slotIdx) {
  const c = slots[slotIdx].c;
  const camAng = Math.atan2(camera.position.x - tree.position.x, camera.position.z - tree.position.z);
  let to = camAng - Math.atan2(c[0], c[2]);
  to = tree.rotation.y + Math.atan2(Math.sin(to - tree.rotation.y), Math.cos(to - tree.rotation.y));  // shortest way round
  turn = { from: tree.rotation.y, to, t0: performance.now(), dur: reduceMotion ? 1 : 2200 };
}
function flyIn(h) {
  presentSlot(h.slot);
  const end = finalMatrix(h.slot, h.v, new THREE.Matrix4());
  const endPos = new THREE.Vector3().setFromMatrixPosition(end);
  const worldEnd = () => treeRoot.localToWorld(endPos.clone());
  if (reduceMotion) { tree.rotation.y = turn.to; tree.updateMatrixWorld(true); sparkle(worldEnd()); return; }
  // start just in front of the camera, low centre (where the wish card was), arc up and over to the branch
  const start = treeRoot.worldToLocal(camera.localToWorld(new THREE.Vector3(0, -0.35, -1.2)));
  const ctrl = start.clone().lerp(endPos, 0.5).add(new THREE.Vector3(0, 0.7, 0));
  const q = new THREE.Quaternion(), qEnd = new THREE.Quaternion(), sEnd = new THREE.Vector3(), pEnd = new THREE.Vector3();
  end.decompose(pEnd, qEnd, sEnd);
  setThread(h.slot, h.v, 0);
  const carrier = new THREE.Sprite(new THREE.SpriteMaterial({ map: GLOW, color: 0xffc46a, blending: THREE.AdditiveBlending, depthWrite: false, opacity: 0.9 }));
  carrier.scale.setScalar(0.22);
  treeRoot.add(carrier);  // the wish is carried in by a little light
  flights.push({ t0: performance.now(), dur: 2400, step(t) {
    const e = t < .5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
    const a = start.clone().multiplyScalar((1 - e) ** 2).add(ctrl.clone().multiplyScalar(2 * e * (1 - e))).add(endPos.clone().multiplyScalar(e * e));
    q.setFromAxisAngle(Y, (1 - e) * 5).multiply(qEnd);
    setVariantMatrix(h.v, h.k, tmp.M.compose(a, q, sEnd.clone().multiplyScalar(0.6 + 0.4 * e)));
    carrier.position.copy(a).y -= 0.04; carrier.material.opacity = 0.9 * (1 - e * e);
    if (t > 0.85) setThread(h.slot, h.v, (t - 0.85) / 0.15);
  }, end() { treeRoot.remove(carrier); carrier.material.dispose(); setVariantMatrix(h.v, h.k, end); setThread(h.slot, h.v, 1);
    if (isMine.has(h.slot)) sparks.update(isMine); const w = worldEnd(); sparkle(w); focusOn(w); } });
}

// ------------------------------------------------------------------ camera moves (eased)
let camMove = null;
function moveCamera(pos, target, dur = 2200, then) {
  if (reduceMotion) { camera.position.copy(pos); controls.target.copy(target); then?.(); return; }
  camMove = { p0: camera.position.clone(), t0v: controls.target.clone(), p1: pos.clone(), t1: target.clone(), start: performance.now(), dur, then };
}
let returnTimer;
let holding = false;  // camera parked on one of the visitor's wishes while they read it
function focusOn(worldPos, hold = false) {
  clearTimeout(returnTimer);
  holding = hold;
  controls.autoRotate = false;
  const out = worldPos.clone().sub(tree.position).setY(0).normalize();
  const pos = worldPos.clone().add(out.multiplyScalar(0.95)).add(new THREE.Vector3(0, 0.12, 0)).lerp(camera.position, 0.12);
  moveCamera(pos, worldPos, 2000, () => { if (!hold) returnTimer = setTimeout(() => moveCamera(HOME.pos, HOME.target, 2600), 3500); });
}

// ------------------------------------------------------------------ finale: the wishes take flight
const finale = { on: false, t0: 0, motes: null };
function buildMotes() {
  // one light per wish (plus some from the fairy lights) rising through the cabin, out the window, into the sky
  const sources = hung.map(h => treeRoot.localToWorld(new THREE.Vector3().setFromMatrixPosition(finalMatrix(h.slot, h.v, tmp.M))));
  slotsJson.lights.filter((_, i) => i % 3 === 0).forEach(l => sources.push(treeRoot.localToWorld(new THREE.Vector3().fromArray(l.p))));
  const n = sources.length, pos = new Float32Array(n * 3), seed = new Float32Array(n);
  const paths = sources.map((p0, i) => {
    const sw = (Math.random() - .5) * 0.9;
    const p1 = p0.clone().add(new THREE.Vector3(sw, 0.9 + Math.random() * 0.7, sw * .5));
    const p2 = WIN.clone().add(new THREE.Vector3((Math.random() - .5) * 1.3, (Math.random() - .5) * 1.4, -0.2));
    const p3 = win.starAt();  // settle as stars round the opening in the clouds
    seed[i] = Math.random();
    return { p0, p1, p2, p3, delay: (p0.y / 3) * 2.5 + Math.random() * 2.5, dur: 6 + Math.random() * 3 };
  });
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('aSeed', new THREE.BufferAttribute(seed, 1));
  const pts = new THREE.Points(g, new THREE.ShaderMaterial({
    uniforms: { uTime }, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, fog: false,
    vertexShader: `attribute float aSeed; uniform float uTime; varying float vT;
      void main(){ vec4 mv = modelViewMatrix * vec4(position, 1.); vT = .7 + .3 * sin(uTime * (1.5 + aSeed * 3.) + aSeed * 50.);
        gl_PointSize = (4. + aSeed * 4.) * (14. / -mv.z) * ${renderer.getPixelRatio().toFixed(2)}; gl_Position = projectionMatrix * mv; }`,
    fragmentShader: `varying float vT; void main(){ float d = length(gl_PointCoord - .5); if (d > .5) discard;
      float a = pow(1. - d * 2., 2.); gl_FragColor = vec4(vec3(1., .78, .4) * 3.2 * vT * a, 1.); }`,
  }));
  pts.frustumCulled = false;
  scene.add(pts);
  return { pts, pos, paths, g };
}
function bez(a, b, c, d, t, out) {
  const u = 1 - t;
  return out.set(0, 0, 0).addScaledVector(a, u * u * u).addScaledVector(b, 3 * u * u * t).addScaledVector(c, 3 * u * t * t).addScaledVector(d, t * t * t);
}
function startFinale(skip = 0) {  // skip: seconds to jump ahead (rehearsal: ?finale=20)
  if (finale.on) return;
  finale.on = true;
  finale.t0 = performance.now() - skip * 1000;
  clearTimeout(returnTimer);
  controls.enabled = false;
  controls.autoRotate = false;
  Object.assign(controls, { minPolarAngle: 0, maxPolarAngle: Math.PI, minDistance: 0, maxDistance: Infinity, minAzimuthAngle: -Infinity, maxAzimuthAngle: Infinity });  // the finale camera looks up at Santa and the sky
  finale.motes = buildMotes();
  win.start();
  if (reduceMotion) moveCamera(win.SKY.pos, win.SKY.target);
  else {
    moveCamera(new THREE.Vector3(0.2, 1.45, 4.6), new THREE.Vector3(-0.4, 1.7, -0.8), 3000);
    const at = (sec, fn) => sec >= skip ? setTimeout(fn, (sec - skip) * 1000) : fn(0);
    at(5.5, (d = 5500) => moveCamera(win.CLOSE.pos, win.CLOSE.target, d));  // up to the window as Santa arrives
    at(FT.sky, (d = 4500) => moveCamera(win.SKY.pos, win.SKY.target, d));  // then up to the sky
  }
  ui.showFinale(reduceMotion ? 1500 : Math.max(0, FT.card - skip) * 1000);
}
function stepFinale(now) {
  const t = (now - finale.t0) / 1000;
  win.step(t);
  const ign = Math.min(1, t / 2.5);
  starMats.forEach((m, i) => { m.emissiveIntensity = starBase[i] * (1 + 14 * ign * ign); });
  starLight.intensity = 6 * ign;
  const glow = Math.min(1, Math.max(0, (t - 1.5) / 3));
  for (const m of wishMats) {  // every ornament glows in its own colour, warmed toward gold
    if (!m.userData.c0) m.userData.c0 = m.color.clone().lerp(new THREE.Color(1, 0.65, 0.3), 0.35);
    m.emissive.copy(m.userData.c0); m.emissiveIntensity = Math.max(m.userData.e0 ?? 0, glow * 0.32);
  }
  bloom.strength = 0.45 + glow * 0.35;
  const { pos, paths, g } = finale.motes, P = new THREE.Vector3();
  for (let i = 0; i < paths.length; i++) {
    const p = paths[i];
    const k = reduceMotion ? 1 : Math.min(1, Math.max(0, (t - 3 - p.delay) / p.dur));
    const e = k < .5 ? 2 * k * k : 1 - Math.pow(-2 * k + 2, 2) / 2;
    bez(p.p0, p.p1, p.p2, p.p3, e, P);
    if (k >= 1) P.y += Math.sin(t * 0.5 + i) * 0.03;  // settled into the sky: drift like stars
    pos[i * 3] = P.x; pos[i * 3 + 1] = P.y; pos[i * 3 + 2] = P.z;
  }
  g.attributes.position.needsUpdate = true;
}

// ------------------------------------------------------------------ the visitor's own wishes
// The text never leaves the server except to the admin; a copy stays in this browser so its author can reread it.
const MINE_KEY = 'ikons-christmas-2026-wishes';
const sameWish = (w, h) => h.slot === w.slot && h.v.name === w.variant && (!w.at || h.at === Date.parse(w.at));
let mine = [];
try { mine = JSON.parse(localStorage.getItem(MINE_KEY)) || []; } catch { /* storage blocked: nothing remembered */ }
mine = mine.filter(w => hung.some(h => sameWish(w, h)));
const saveMine = () => { try { localStorage.setItem(MINE_KEY, JSON.stringify(mine)); } catch { /* private mode */ } };
for (const w of mine) isMine.add(w.slot);
sparks.update(isMine);
function showMine(i) {
  const h = hung.find(h => sameWish(mine[i], h));
  if (!h) return;
  presentSlot(h.slot);
  const keep = tree.rotation.y;  // where will the ornament be once the tree has turned?
  tree.rotation.y = turn.to; tree.updateMatrixWorld(true);
  const p = treeRoot.localToWorld(new THREE.Vector3().fromArray(slots[h.slot].c));
  tree.rotation.y = keep; tree.updateMatrixWorld(true);
  focusOn(p, true);
}

// ------------------------------------------------------------------ UI
const ui = createUI(document.getElementById('ui'), {
  variants: [...variants.values()].map(({ name, family, w, tail, face, clip }) => ({ name, family, w, tail, face, clip })),
  thumb: (name) => `/thumbs/${name}.webp`,
  capacity: CAP,
  count: hung.length,
  target: TARGET,
  mine: mine.map(({ text, at }) => ({ text, at })),
  onShowMine: showMine,
  onCloseMine() { holding = false; moveCamera(HOME.pos, HOME.target, 2600); },
  async onSubmit(text, variantName) {
    let res;
    if (offline) {  // no server (static preview): hang locally so the experience still works
      const v = variants.get(variantName), s = firstFit(v);
      if (s < 0) throw Object.assign(new Error("That ornament doesn't fit anywhere left on the tree. Try a round one."), { status: 409 });
      res = { slot: s, variant: variantName };
    } else res = await postWish(text, variantName);
    isMine.add(res.slot);
    const h = hang(res.slot, res.variant);
    if (h) {
      flyIn(h);
      mine.push({ slot: res.slot, variant: res.variant, text, at: res.at });
      saveMine();
      ui.setMine(mine.map(({ text, at }) => ({ text, at })));
    }
    ui.setCount(hung.length);
    return res;
  },
});
let markReady;
const ready = new Promise(r => { markReady = r; });
ui.onZero = () => ready.then(startFinale);  // never play the finale behind the loading screen

// keep the tree in sync with other visitors' wishes
if (!offline) setInterval(async () => {
  if (document.hidden || finale.on) return;
  try {
    const r = await getOrnaments();
    let added = false;
    r.ornaments.forEach(o => { if (!taken.has(o.slot)) added = !!hang(o.slot, o.variant, Date.parse(o.at)) || added; });
    if (added) ui.setCount(hung.length);
  } catch { /* offline for a moment: try again next tick */ }
}, 20000);

// ------------------------------------------------------------------ the rocking chair and the sleeping dog
// Props face their local +Z; yaw is the world heading (0 = toward the default camera's side of the room).
function placeAt(obj, anchorName, yawDeg) {
  const a = obj && cabin.getObjectByName(anchorName);
  if (!a) return null;
  const holder = new THREE.Group();
  a.getWorldPosition(holder.position);
  holder.rotation.y = THREE.MathUtils.degToRad(yawDeg);
  obj.position.set(0, 0, 0); obj.quaternion.identity();
  holder.add(obj);
  scene.add(holder);
  return obj;
}
const chair = placeAt(propsG?.scene.getObjectByName('RockingChair'), 'Anchor_Chair', -70);  // three-quarters to the fire
const dog = placeAt(propsG?.scene.getObjectByName('DogBed'), 'Anchor_DogBed', -15);  // sleeping face toward the visitor
// rocking = the rocker arc rolling on the floor: turn by θ about the arc centre (R above the floor), roll forward Rθ
const rock = { R: chair?.userData.rockRadius || 0.9, th: 0, w: 0, M: new THREE.Matrix4() };
function stepChair(dt) {
  if (!chair) return;
  rock.w += (-((2 * Math.PI * 0.55) ** 2) * rock.th - 0.55 * rock.w) * dt;
  rock.th = Math.max(-0.22, Math.min(0.22, rock.th + rock.w * dt));
  const R = rock.R;
  chair.matrixAutoUpdate = false;
  chair.matrix.makeTranslation(0, R, R * rock.th).multiply(rock.M.makeRotationX(rock.th)).multiply(new THREE.Matrix4().makeTranslation(0, -R, 0));
  chair.matrixWorldNeedsUpdate = true;
}
const dogParts = dog && {
  body: dog.getObjectByName('Dog_Body'), head: dog.getObjectByName('Dog_Head'), tail: dog.getObjectByName('Dog_Tail'),
  ears: [dog.getObjectByName('Dog_Ear_L'), dog.getObjectByName('Dog_Ear_R')].filter(Boolean), pet: -1e9,
};
if (dogParts) for (const o of [dogParts.body, dogParts.head, dogParts.tail, ...dogParts.ears]) if (o) o.userData.rest = { q: o.quaternion.clone(), s: o.scale.clone() };
const tmpQ = new THREE.Quaternion(), X = new THREE.Vector3(1, 0, 0), Z = new THREE.Vector3(0, 0, 1);
function stepDog(t, now) {
  if (!dogParts) return;
  const { body, head, tail, ears } = dogParts, since = (now - dogParts.pet) / 1000;
  const br = reduceMotion ? 0 : Math.sin(t * 2 * Math.PI * 0.25);  // slow sleepy breathing
  if (body) body.scale.copy(body.userData.rest.s).multiply(tmpS.set(1 + 0.02 * br, 1 + 0.02 * br, 1));
  const lift = since < 2.6 ? Math.sin(Math.PI * since / 2.6) : 0;  // a sleepy head lift when petted…
  if (head) head.quaternion.copy(head.userData.rest.q).multiply(tmpQ.setFromAxisAngle(X, -0.14 * lift));
  const wag = since < 2.2 ? Math.sin(since * 14) * (1 - since / 2.2) : 0;  // …and a few tail thumps
  if (tail) tail.quaternion.copy(tail.userData.rest.q).multiply(tmpQ.setFromAxisAngle(Y, 0.25 * wag));
  ears.forEach((e, i) => e.quaternion.copy(e.userData.rest.q).multiply(tmpQ.setFromAxisAngle(Z, since < 0.5 ? Math.sin(since * 25) * 0.2 * (i ? -1 : 1) : 0)));
}
const tmpS = new THREE.Vector3();
// click (not drag) on the chair or the dog
const picker = new THREE.Raycaster(), ndc = new THREE.Vector2(), pickables = [chair, dog].filter(Boolean);
const hit = (e) => {
  ndc.set(e.clientX / innerWidth * 2 - 1, -e.clientY / innerHeight * 2 + 1);
  picker.setFromCamera(ndc, camera);
  const h = picker.intersectObjects(pickables, true)[0];
  if (!h) return null;
  let o = h.object; while (o && o !== chair && o !== dog) o = o.parent;
  return o;
};
let downAt = null;
renderer.domElement.addEventListener('pointerdown', (e) => { downAt = [e.clientX, e.clientY]; });
renderer.domElement.addEventListener('pointerup', (e) => {
  if (!downAt || Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 6 || finale.on) return;
  const o = hit(e);
  if (o === chair) rock.w += (rock.th >= 0 ? 1 : -1) * 0.9;  // a push in the direction it is already going
  if (o === dog) dogParts.pet = performance.now();
});
renderer.domElement.addEventListener('pointermove', (e) => {
  if (e.buttons || !pickables.length) return;
  renderer.domElement.style.cursor = hit(e) ? 'pointer' : '';
});

// ------------------------------------------------------------------ loop
const clock = new THREE.Clock();
const noise1 = (t) => Math.sin(t * 7.1) * 0.5 + Math.sin(t * 13.7 + 1.3) * 0.3 + Math.sin(t * 23.3 + 0.7) * 0.2;
function frame() {
  const now = performance.now();
  const t = clock.getElapsedTime();
  uTime.value = t;
  win.tick(t);
  // fire light flicker; fairy lights breathe very gently
  fireLight.intensity = reduceMotion ? 4 : 4 + 1.1 * noise1(t);
  for (let i = 0; i < bulbMats.length; i++) bulbMats[i].emissiveIntensity = bulbBase[i] * (reduceMotion ? 1 : 0.9 + 0.1 * Math.sin(t * 0.8 + i * 2.1));
  const yaw = Math.atan2(camera.position.x - flames.position.x, camera.position.z - flames.position.z);
  flames.rotation.y = yaw;
  candleFlames.forEach(c => { c.rotation.y = yaw; });
  for (let i = flights.length - 1; i >= 0; i--) {
    const f = flights[i], k = Math.min(1, (now - f.t0) / f.dur);
    f.step(k);
    if (k >= 1) { f.end(); flights.splice(i, 1); }
  }
  if (camMove) {
    const k = Math.min(1, (now - camMove.start) / camMove.dur), e = 1 - Math.pow(1 - k, 3);
    camera.position.lerpVectors(camMove.p0, camMove.p1, e);
    controls.target.lerpVectors(camMove.t0v, camMove.t1, e);
    if (k >= 1) { const then = camMove.then; camMove = null; then?.(); }
  }
  if (!controls.autoRotate && !finale.on && !reduceMotion && now - idleAt > 12000 && !camMove && !holding) controls.autoRotate = true;
  if (controls.autoRotate) {  // gentle back-and-forth sway inside the azimuth limits
    const az = controls.getAzimuthalAngle();
    // positive speed decreases the azimuth: turn back whenever we reach either side
    if (az > 0.45) controls.autoRotateSpeed = Math.abs(controls.autoRotateSpeed);
    if (az < -0.45) controls.autoRotateSpeed = -Math.abs(controls.autoRotateSpeed);
  }
  if (turn) {
    const k = Math.min(1, (now - turn.t0) / turn.dur), e = k < .5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2;
    tree.rotation.y = turn.from + (turn.to - turn.from) * e;
    if (k >= 1) turn = null;
  }
  starNode.rotation.y = starYaw - tree.rotation.y;  // the topper always faces the room
  if (!finale.on && !reduceMotion) {  // the light inside the star breathes very slightly
    const sh = 1 + 0.06 * Math.sin(t * 1.1) + 0.04 * Math.sin(t * 2.9 + 1.7);
    starMats.forEach((m, i) => { m.emissiveIntensity = starBase[i] * sh; });
  }
  const dt = Math.min(0.05, (now - (frame.last || now)) / 1000); frame.last = now;
  stepChair(dt);
  stepDog(t, now);
  if (finale.on) stepFinale(now);
  if (!camMove || finale.on) controls.update(); else camera.lookAt(controls.target);
  composer.render();
}

if (import.meta.env.DEV) {  // QC hooks: ?cam=x,y,z&target=x,y,z and window.__qc in the console
  window.__qc = { THREE, scene, camera, controls, renderer, tree, cabin, variants, startFinale, bloom, composer, finale };
  if (qs.get('cam')) { camera.position.fromArray(qs.get('cam').split(',').map(Number)); controls.autoRotate = false; }
  if (qs.get('target')) controls.target.fromArray(qs.get('target').split(',').map(Number));
}

// warm up shaders before the curtain lifts, then go
for (const m of wishMats) m.userData.e0 = m.emissiveIntensity;
await renderer.compileAsync(scene, camera);
renderer.setAnimationLoop(frame);
loader.progress(1, 'ready');
await loader.finish();
markReady();
win.load();  // Santa only appears in the finale: fetch him after the room is up
if (qs.has('finale')) setTimeout(() => startFinale(+qs.get('finale') || 0), 1500);
