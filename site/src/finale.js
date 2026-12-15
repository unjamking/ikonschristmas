// The finale beyond the window: Santa walks up, knocks on the glass and waves, wanders off into the night,
// his sleigh crosses the moon, and the clouds part where the greeting appears.
import * as THREE from 'three';

const sstep = (x) => (x <= 0 ? 0 : x >= 1 ? 1 : x * x * (3 - 2 * x));
const seg = (t, a, b) => sstep((t - a) / (b - a));
const pulse = (t, a, d) => (t > a && t < a + d ? Math.sin(Math.PI * (t - a) / d) : 0);
const dirAt = (azDeg, elDeg) => {  // az: 0 = straight out of the window, negative = left
  const a = THREE.MathUtils.degToRad(azDeg), e = THREE.MathUtils.degToRad(elDeg);
  return new THREE.Vector3(Math.sin(a) * Math.cos(e), Math.sin(e), -Math.cos(a) * Math.cos(e));
};

// timeline, seconds after the countdown hits zero
export const T = { santa: 9.5, sky: 21, sleigh: 21.8, open: 23.2, card: 28.5 };
const HOLE = dirAt(2, 31);  // where the clouds open: high in the centre pane

export function createWindowFinale({ scene, cabin, loader, WIN, reduceMotion }) {
  const sky = cabin.getObjectByName('Outside_Sky');
  const ground = cabin.getObjectByName('Outside_Ground');

  // ---------------------------------------------------------------- clouds, drawn into the sky backdrop
  // The painted backdrop stops ~33 deg up; a dome continues its gradient above (only the finale looks that high).
  const U = { uOpen: { value: reduceMotion ? 1 : 0 }, uCloudT: { value: 0 }, uHole: { value: HOLE }, uO: { value: WIN.clone() } };
  const SKY_GLSL = `varying vec3 vWP; uniform float uOpen, uCloudT; uniform vec3 uHole, uO;
    float h2(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
    float vn(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f);
      return mix(mix(h2(i), h2(i + vec2(1, 0)), f.x), mix(h2(i + vec2(0, 1)), h2(i + vec2(1, 1)), f.x), f.y); }
    float fbm(vec2 p) { float a = .5, s = 0.; for (int i = 0; i < 5; i++) { s += a * vn(p); p = p * 2.03 + 17.1; a *= .5; } return s; }
    vec3 domeCol(float el) { return mix(vec3(.0030, .0048, .0105), vec3(.0016, .0024, .0058), smoothstep(.55, 1.3, el)); }
    vec3 clouds(vec3 base) {
      vec3 d = normalize(vWP - uO);
      float el = asin(clamp(d.y, -1., 1.)), az = atan(d.x, -d.z);
      vec2 q = vec2(az * 3., el * 6.) + vec2(uCloudT * .005, 0.);
      float n = fbm(q + vec2(fbm(q * .6 + 3.1), fbm(q * .6 - 1.7)) * 1.1);
      float c = smoothstep(.44, .7, n) * smoothstep(.06, .24, el);
      float ang = acos(clamp(dot(d, uHole), -1., 1.));
      float rr = uOpen * .30 + (fbm(q * 2.3) - .5) * .1 * uOpen;
      float hole = 1. - smoothstep(rr - .07, rr + .03, ang);
      float rim = smoothstep(rr + .12, rr, ang) * uOpen;
      c *= 1. - hole;
      vec3 col = vec3(.006, .007, .011) + vec3(.022, .025, .034) * smoothstep(.5, .85, n);   // moonlit tops, dark bellies
      col += vec3(1., .58, .25) * .2 * rim * rim * smoothstep(.4, .8, n);                         // edges gilded from beyond
      vec3 o = mix(base, col, c * .92);
      float core = 1. - .7 * clamp(ang / max(rr, .01), 0., 1.);
      return o + vec3(1., .66, .34) * (.075 * hole * core + .02 * rim) * uOpen * (1. - c);
    }
  `;
  const inject = (mat, baseExpr) => {
    mat.onBeforeCompile = (sh) => {
      Object.assign(sh.uniforms, U);
      sh.vertexShader = 'varying vec3 vWP;\n' + sh.vertexShader.replace('#include <project_vertex>',
        '#include <project_vertex>\n vWP = (modelMatrix * vec4(transformed, 1.)).xyz;');
      sh.fragmentShader = SKY_GLSL + sh.fragmentShader.replace('#include <opaque_fragment>',
        `outgoingLight = clouds(${baseExpr});\n#include <opaque_fragment>`);
    };
    mat.needsUpdate = true;
  };
  if (sky) {
    const top = new THREE.Box3().setFromObject(sky).max.y;
    inject(sky.material, `mix(outgoingLight, domeCol(asin(normalize(vWP - uO).y)), smoothstep(${(top - 7).toFixed(2)}, ${(top - 0.5).toFixed(2)}, vWP.y))`);
    const dome = new THREE.Mesh(new THREE.SphereGeometry(52, 48, 24, 0, Math.PI * 2, 0, Math.PI / 2),
      new THREE.MeshBasicMaterial({ side: THREE.BackSide, fog: false, depthWrite: false }));
    dome.position.copy(WIN);
    dome.renderOrder = -1;
    inject(dome.material, 'domeCol(asin(normalize(vWP - uO).y))');
    scene.add(dome);
  }

  // ---------------------------------------------------------------- Santa
  const ray = new THREE.Raycaster();
  const groundAt = (x, z) => {
    ray.set(new THREE.Vector3(x, 6, z), new THREE.Vector3(0, -1, 0));
    return (ground && ray.intersectObject(ground)[0]?.point.y) ?? 0.4;
  };
  const Z0 = WIN.z - 0.5;            // where he stands, just outside the glass
  const X0 = WIN.x + 0.05;
  const G0 = groundAt(X0, Z0);
  let santa = null;
  const J = {}, mats = [];
  const spill = new THREE.SpotLight(0xffb070, 0, 4, 0.55, 0.6, 1.5);  // warm light from the room onto him
  spill.position.set(WIN.x + 0.2, WIN.y + 0.5, WIN.z + 1.3);
  scene.add(spill, spill.target);
  const load = () => loader.loadAsync('/models/santa.glb').then((g) => {
    santa = g.scene.getObjectByName('Santa');
    santa.traverse((o) => {
      if (!o.isMesh) return;
      const m = o.material;
      if (!mats.includes(m)) mats.push(m);
      if (m.alphaTest > 0) m.alphaToCoverage = true;
      if (m.name === 'Santa_Eye') m.envMapIntensity = 3;  // a twinkle
    });
    for (const n of ['Santa_Body', 'Santa_Head', 'Santa_ArmR', 'Santa_ForearmR', 'Santa_ArmL', 'Santa_ForearmL', 'Santa_LegL', 'Santa_LegR']) J[n] = santa.getObjectByName(n);
    santa.visible = false;
    scene.add(santa);
    spill.target = santa;
  }).catch(() => null);

  const faceY = G0 + 1.64;
  const CLOSE = { pos: new THREE.Vector3(X0 - 0.02, Math.min(faceY - 0.25, 1.75), WIN.z + 1.3), target: new THREE.Vector3(X0, faceY - 0.12, Z0) };
  const SKY = { pos: new THREE.Vector3(WIN.x + 0.07, 1.7, WIN.z + 0.55) };  // close to the glass, gazing up
  SKY.target = SKY.pos.clone().addScaledVector(HOLE, 5);  // inside the orbit controls' max distance

  // knocking you can hear (only if the visitor has interacted with the page: browsers keep audio locked otherwise)
  let ac = null;
  const knock = (when) => {
    if (!ac) return;
    const t = ac.currentTime + when;
    const o = ac.createOscillator(), g = ac.createGain();
    o.frequency.setValueAtTime(330, t); o.frequency.exponentialRampToValueAtTime(120, t + 0.07);
    g.gain.setValueAtTime(0.0001, t); g.gain.exponentialRampToValueAtTime(0.35, t + 0.003); g.gain.exponentialRampToValueAtTime(0.0001, t + 0.11);
    o.connect(g).connect(ac.destination); o.start(t); o.stop(t + 0.13);
    const b = ac.createBuffer(1, ac.sampleRate * 0.025, ac.sampleRate), ch = b.getChannelData(0);
    for (let i = 0; i < ch.length; i++) ch[i] = (Math.random() * 2 - 1) * (1 - i / ch.length) ** 4;
    const src = ac.createBufferSource(), f = ac.createBiquadFilter(), g2 = ac.createGain();
    src.buffer = b; f.type = 'bandpass'; f.frequency.value = 2200; f.Q.value = 1.4; g2.gain.value = 0.25;
    src.connect(f).connect(g2).connect(ac.destination); src.start(t);
  };

  const qTw = new THREE.Quaternion(), qB = new THREE.Quaternion(), eB = new THREE.Euler();
  const FORE_AXIS = new THREE.Vector3(0.02, -0.95, 0.3).normalize();  // forearm rest direction (local)
  const KNOCKS = [3.6, 3.92, 4.24];
  let knocked = false;
  function poseSanta(s) {
    const walkIn = seg(s, 0, 2.1), turnIn = seg(s, 1.8, 2.6);
    const lean = seg(s, 2.3, 3.0) * (1 - seg(s, 8.0, 8.8));
    const kUp = seg(s, 2.9, 3.45) * (1 - seg(s, 4.55, 5.1));
    const wUp = seg(s, 5.1, 5.7) * (1 - seg(s, 7.9, 8.6));
    const turnOut = seg(s, 8.6, 9.5), walkOut = seg(s, 9.3, 14);
    const x = X0 + 1.25 * (1 - walkIn) - 1.3 * walkOut;
    const z = Z0 - 4.2 * walkOut;
    const moving = (s < 2.1) || (s > 9.3);
    santa.position.set(x, groundAt(x, z) + (moving ? Math.abs(Math.sin(s * 5.4)) * 0.018 : 0), z);
    santa.rotation.y = -Math.PI / 2 * (1 - turnIn) - (Math.PI - 0.3) * turnOut;
    const stride = moving ? Math.sin(s * 5.4) * 0.38 * (s < 2.1 ? 1 - seg(s, 1.6, 2.1) : seg(s, 9.3, 9.8)) : 0;
    J.Santa_LegL.rotation.x = stride; J.Santa_LegR.rotation.x = -stride;
    const laugh = s > 4.6 && s < 5.4 ? Math.sin((s - 4.6) * 24) * 0.012 * (1 - seg(s, 5, 5.4)) : 0;  // ho ho ho
    J.Santa_Body.rotation.set(0.07 * lean + laugh, 0, 0.03 * Math.sin(s * 1.3) * lean);
    J.Santa_Body.position.y = 0.9 + laugh * 0.6;
    J.Santa_Head.rotation.set(-0.12 * lean + 0.08 * pulse(s, 4.6, 0.8), 0.06 * Math.sin(s * 0.9) * lean, 0.12 * lean * (1 - wUp) + 0.08 * wUp * Math.sin(s * 2));
    // right arm: knock (forward), then wave (out and up)
    let tap = 0;
    for (const k of KNOCKS) tap += pulse(s, k - 0.08, 0.16);
    J.Santa_ArmR.rotation.set(-1.3 * kUp - 0.3 * wUp, 0, -1.05 * wUp + 0.1 * kUp);
    eB.set(-0.95 * kUp + 0.3 * tap, 0, -1.75 * wUp + 0.38 * wUp * Math.sin((s - 5.7) * 2.3 * Math.PI * 2));
    J.Santa_ForearmR.quaternion.setFromEuler(eB).multiply(qTw.setFromAxisAngle(FORE_AXIS, 1.4 * wUp - 0.9 * kUp));
    // left hand rests on the belly while he waves
    const belly = Math.max(kUp, wUp) * 0.8;
    J.Santa_ArmL.rotation.set(-0.35 * belly, 0, 0.15 * belly);
    J.Santa_ForearmL.quaternion.setFromEuler(eB.set(-1.0 * belly, 0, -0.4 * belly)).multiply(qB.identity());
    if (!knocked && s > KNOCKS[0] - 0.1) { knocked = true; KNOCKS.forEach((k) => k >= s && knock(k - s)); }
    const fade = 1 - seg(s, 10.2, 13.6);
    for (const m of mats) { m.transparent = fade < 1; m.opacity = fade; m.depthWrite = fade > 0.5; }
    spill.intensity = 2.2 * seg(s, 0, 1) * (1 - seg(s, 9.5, 12));
    santa.visible = fade > 0.005;
  }

  // ---------------------------------------------------------------- the sleigh: a silhouette across the moon
  // Blender-rendered silhouette (tree/build_props.py --only sleigh): 8 gallop frames stacked top to bottom
  const tex = new THREE.TextureLoader().load('/textures/sleigh_sheet.png');
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.repeat.set(1, 1 / 8);
  const sleigh = new THREE.Mesh(new THREE.PlaneGeometry(6, 1.5),
    new THREE.MeshBasicMaterial({ map: tex, color: 0x05060a, transparent: true, depthWrite: false, fog: false, toneMapped: false }));
  sleigh.visible = false;
  sleigh.renderOrder = 1;
  scene.add(sleigh);
  const nose = new THREE.Sprite(new THREE.SpriteMaterial({ map: glowTex(), color: 0xff3020, blending: THREE.AdditiveBlending, depthWrite: false, fog: false, toneMapped: false }));
  nose.scale.setScalar(0.22);
  nose.position.set(-3 + 6 * 0.0148, 0.75 - 1.5 * 0.285, 0.01);
  nose.renderOrder = 2;  // over the silhouette
  sleigh.add(nose);
  const PATH = [dirAt(36, 12), dirAt(14, 25), dirAt(-8, 36), dirAt(-46, 41)];  // up from behind the trees, across the opening
  const D = 12;
  // a sparkle trail behind the sleigh
  const TRAIL = 140;
  const tPos = new Float32Array(TRAIL * 3), tAge = new Float32Array(TRAIL).fill(9);
  const tg = new THREE.BufferGeometry();
  tg.setAttribute('position', new THREE.BufferAttribute(tPos, 3));
  tg.setAttribute('aAge', new THREE.BufferAttribute(tAge, 1));
  const trail = new THREE.Points(tg, new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, fog: false,
    vertexShader: `attribute float aAge; varying float vA; void main(){ vec4 mv = modelViewMatrix * vec4(position, 1.);
      vA = clamp(1. - aAge / 2.2, 0., 1.); gl_PointSize = (2. + 5. * vA) * (12. / -mv.z) * 2.; gl_Position = projectionMatrix * mv; }`,
    fragmentShader: `varying float vA; void main(){ float d = length(gl_PointCoord - .5); if (d > .5) discard;
      gl_FragColor = vec4(vec3(1., .8, .45) * 2.2 * vA * vA * pow(1. - d * 2., 2.), 1.); }`,
  }));
  trail.frustumCulled = false;
  scene.add(trail);
  let tHead = 0, tLast = 0;
  const P = new THREE.Vector3(), Q = new THREE.Vector3();
  const along = (u, out) => {  // cubic Bezier through the path directions, at distance D from the window
    const v = 1 - u;
    return out.set(0, 0, 0).addScaledVector(PATH[0], v * v * v).addScaledVector(PATH[1], 3 * v * v * u)
      .addScaledVector(PATH[2], 3 * v * u * u).addScaledVector(PATH[3], u * u * u).normalize().multiplyScalar(D).add(WIN);
  };
  function stepSleigh(t) {
    const u = (t - T.sleigh) / 6.5;
    sleigh.visible = u > 0 && u < 1;
    if (sleigh.visible) {
      along(u, P); along(Math.min(1, u + 0.01), Q);
      sleigh.position.copy(P);
      sleigh.lookAt(WIN);
      const dir = Q.sub(P).normalize();  // tilt with the climb, in the plane facing the window
      const right = new THREE.Vector3(1, 0, 0).applyQuaternion(sleigh.quaternion), up = new THREE.Vector3(0, 1, 0).applyQuaternion(sleigh.quaternion);
      sleigh.rotateZ(-Math.atan2(dir.dot(up), -dir.dot(right)));
      const s = 1 + 0.25 * Math.sin(u * Math.PI);
      sleigh.scale.setScalar(s * (0.75 + 0.25 * u));
      tex.offset.y = 1 - (Math.floor(t * 11) % 8 + 1) / 8;  // gallop
      if (t - tLast > 0.02) {  // drop sparkles from the runners
        tLast = t;
        const back = new THREE.Vector3(2.75, -0.5, 0).multiplyScalar(sleigh.scale.x).applyQuaternion(sleigh.quaternion);
        for (let k = 0; k < 2; k++) {
          const i = tHead++ % TRAIL;
          tPos[i * 3] = P.x + back.x + (Math.random() - 0.5) * 0.3; tPos[i * 3 + 1] = P.y + back.y + (Math.random() - 0.5) * 0.2; tPos[i * 3 + 2] = P.z + back.z;
          tAge[i] = 0;
        }
      }
    }
    for (let i = 0; i < TRAIL; i++) { tAge[i] += 1 / 60; tPos[i * 3 + 1] -= 0.002 * (tAge[i] < 9 ? 1 : 0); }
    tg.attributes.position.needsUpdate = true; tg.attributes.aAge.needsUpdate = true;
  }

  return {
    load, CLOSE, SKY, HOLE,
    // where the wishes settle as stars: scattered round the opening
    starAt() {
      const a = Math.random() * Math.PI * 2, r = 0.05 + Math.random() * 0.3;
      const side = new THREE.Vector3().crossVectors(HOLE, new THREE.Vector3(0, 1, 0)).normalize();
      const up = new THREE.Vector3().crossVectors(side, HOLE);
      return WIN.clone().addScaledVector(HOLE.clone().addScaledVector(side, Math.cos(a) * r).addScaledVector(up, Math.sin(a) * r * 0.8).normalize(), 11);
    },
    start() {
      try { ac = new AudioContext(); ac.resume(); if (ac.state !== 'running' && !navigator.userActivation?.hasBeenActive) ac = null; } catch { ac = null; }
    },
    step(t) {
      if (reduceMotion) return;
      if (santa) {
        const s = t - T.santa;
        if (s > 0 && s < 14.5) { santa.visible = true; poseSanta(s); } else santa.visible = false;
      }
      stepSleigh(t);
      U.uOpen.value = seg(t, T.open, T.open + 4.5);
    },
    tick(t) { U.uCloudT.value = t; },  // clouds drift every frame
  };
}

function glowTex() {
  const c = document.createElement('canvas');
  c.width = c.height = 64;
  const g = c.getContext('2d'), r = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  r.addColorStop(0, 'rgba(255,255,255,1)'); r.addColorStop(0.25, 'rgba(255,255,255,.5)'); r.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = r; g.fillRect(0, 0, 64, 64);
  return new THREE.CanvasTexture(c);
}
