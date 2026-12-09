// IKONS Christmas 2026 — loading screen as a live "ASCII video".
//
// A small cinematic shot (snow falling past a Christmas tree on a night clearing, a slow camera push, the tree turning,
// fairy lights switching on with the real load progress, the >IKONS mark condensing out of light) is rendered
// procedurally on the GPU into a low-res buffer, then converted to characters every frame:
//   1. scene pass  -> RGBA8 buffer at 4x6 (or 3x4) samples per character cell
//   2. cell pass   -> per cell, 6 staggered sampling regions give a 6-D "shape vector"; contrast-sharpened, it is
//                     matched against the shape vectors of every glyph in the set (nearest neighbour), so edges and
//                     thin strokes become / \ | _ - ( ) etc. instead of a brightness ramp; a hysteresis against the
//                     previous frame's glyph keeps still areas from flickering. Colour = the cell's mean colour.
//   3. glyph pass  -> each screen pixel looks up its cell and the glyph atlas (Martian Mono, drawn at device pixels).
// No frame data is fetched (the only asset is the 190x90 logo PNG the page already uses as its favicon).
// Public API: createLoader(root) -> { progress(p, label), finish() }.
import './loader.css';

const STALL_MS = 12000;
const NL = 44;                       // fairy lights; they switch on bottom-to-top with the load progress
// the first RAMP.length glyphs are the brightness ramp (re-sorted by measured ink coverage); the rest only win
// through shape matching, where a cell has real internal structure (an edge, a thin stroke, a flake).
const RAMP = ' .:-=+*#%@';
const GLYPHS = RAMP + ",;'`\"^~_<>/\\|()[]{}!o";
if (GLYPHS.length > 31) throw new Error('loader: glyph set must fit in 5 bits');
const SNOWG = ["'", '.', '*', 'o'].map((c) => GLYPHS.indexOf(c));
const FONT = '"Martian Mono Variable", ui-monospace, "SF Mono", Menlo, Consolas, monospace';
// six staggered sampling regions per cell (x right, y down, in cell units), shared by glyph analysis and the shader
const CIRC = [[0.28, 0.17], [0.72, 0.23], [0.28, 0.47], [0.72, 0.53], [0.28, 0.77], [0.72, 0.83]];
const CR = [0.22, 0.14];             // region radii (fraction of cell width / height)

const PHRASES = {
  tree: 'raising the tree', cabin: 'building the cabin', ornaments: 'unpacking ornaments', wishes: 'gathering wishes',
  lights: 'stringing the lights', fire: 'lighting the fire', snow: 'shaking out the snow', textures: 'sanding the logs',
  fonts: 'warming up', scene: 'setting the scene', ready: 'opening the door',
};
const READY_TEXT = 'ready — come in, it’s warm';
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
function phrase(label) {
  if (label == null || label === '') return null;
  const s = String(label).toLowerCase().replace(/[^a-z0-9 '’-]/g, '').trim().slice(0, 32);
  return PHRASES[s] || s || null;
}

// ------------------------------------------------------------------ shaders

const VS = `#version 300 es
in vec2 aP; void main(){ gl_Position = vec4(aP, 0.0, 1.0); }`;

const SCENE_FS = `#version 300 es
precision highp float;
out vec4 o;
uniform vec2 uRes;
uniform float uA, uT, uLit, uStar, uLogo, uCH, uCW, uCols, uZoom, uRot, uHz, uStill;
uniform vec2 uCam;
uniform vec3 uTree;     // x, base y, height (screen units: frame height = 1)
uniform vec4 uLogoR;    // centre, size
uniform sampler2D uLogoTex;
uniform float uHasLogo;

const vec3 INK = vec3(.044,.024,.017), SNOW = vec3(.95,.93,.90), GOLD = vec3(.90,.75,.43),
  EMBER = vec3(.95,.56,.26), PINE = vec3(.146,.348,.25), BERRY = vec3(.80,.22,.22), HAZE = vec3(.33,.36,.44);
#define NL ${NL}
#define TAU 6.2831853

float h11(float n){ return fract(sin(n*127.1)*43758.5453); }
float h21(vec2 p){ p = fract(p*vec2(123.34,456.21)); p += dot(p, p+45.32); return fract(p.x*p.y); }
float vn(vec2 p){ vec2 i = floor(p), f = fract(p); f = f*f*(3.-2.*f);
  return mix(mix(h21(i), h21(i+vec2(1,0)), f.x), mix(h21(i+vec2(0,1)), h21(i+vec2(1,1)), f.x), f.y); }
float fbm(vec2 p){ float s = 0., a = .5; for (int i = 0; i < 4; i++){ s += a*vn(p); p = p*2.03 + 7.1; a *= .5; } return s; }

float coneW(float hf){ return 0.33*(1.0-hf) + 0.014; }

// falling snow, layers k0..k1 (0 = nearest, 5 = farthest); depth-of-field: near flakes are big soft discs
vec3 snow(vec2 p, int k0, int k1, vec2 tree){
  vec3 acc = vec3(0);
  for (int k = 0; k < 6; k++){
    if (k < k0 || k > k1) continue;
    float fk = float(k)/5.0;
    float g = mix(0.30, 0.045, fk), spd = mix(0.17, 0.035, fk), rad = mix(0.017, 0.0026, fk);
    float par = mix(1.0, 0.12, fk);
    float sc = 1.0/(1.0 + (uZoom-1.0)*(0.4 + 2.2*par));
    vec2 o = -uCam*par*2.5 + vec2(uT*0.010 + 0.03*sin(uT*0.23 + fk*4.0), uT*spd);
    vec2 sp = p*sc + o;
    vec2 id = floor(sp/g);
    float r1 = h21(id + float(k)*13.7), r2 = h21(id + float(k)*29.1 + 3.3);
    if (r1 > 0.62) continue;
    vec2 off = vec2(r1/0.62 - 0.5, r2 - 0.5)*0.55;
    off.x += 0.12*sin(uT*(0.6 + r2) + r1*TAU);
    vec2 pc = ((id + 0.5 + off)*g - o)/sc;          // flake centre on screen
    // small flakes ride the character columns, so they fall through a cell as ' then * then .
    if (rad/sc < uCW*0.9){
      float x0 = (pc.x + uCam.x)*uZoom;                // camera space -> frame space, where the grid lives
      pc.x = (floor(x0/uCW + 0.5*uCols) + 0.5 - 0.5*uCols)*uCW/uZoom - uCam.x;
    }
    float d = length(p - pc)*sc;
    float soft = mix(0.85, 0.25, fk);
    float disc = 1.0 - smoothstep(rad*(1.0-soft), rad, d);
    float b = mix(0.85, 0.40, fk) * (0.6 + 0.4*r2);
    vec2 dv = (p - tree)*vec2(1.0, 0.8);
    float warm = exp(-dot(dv,dv)*3.0);
    acc += mix(SNOW, GOLD*1.15, warm*0.65) * b * disc * (1.0 + warm*0.8);
  }
  return acc;
}

void main(){
  vec2 uv = gl_FragCoord.xy/uRes;
  vec2 p0 = (uv - 0.5)*vec2(uA, 1.0);
  vec2 p = p0/uZoom - uCam;                       // camera: push-in + drift
  float th = uTree.z;
  vec2 tb = uTree.xy;
  float litF = clamp(uLit/float(NL), 0.0, 1.0);
  vec3 col;
  float tmask = 0.0;

  // ---- sky: falloff from a hazy horizon glow up into deep night
  float hz = uHz;
  vec2 pb = p0/(1.0 + (uZoom-1.0)*0.3) - uCam*0.3;   // background parallax
  float up = pb.y - hz;
  col = INK + HAZE*0.07*exp(-max(up,0.0)*7.0) + GOLD*0.035*exp(-dot((pb - vec2(tb.x, hz))*vec2(0.9,1.6), (pb - vec2(tb.x, hz))*vec2(0.9,1.6))*5.0);
  // stars
  vec2 sg = pb/(uCH*1.7); vec2 sid = floor(sg); float sr = h21(sid + 71.0);
  if (sr > 0.93 && up > 0.05){
    vec2 sf = fract(sg) - 0.5 - (vec2(h21(sid+3.), h21(sid+9.)) - 0.5)*0.5;
    float tw = 0.55 + 0.45*sin(uT*(1.0 + sr*3.0) + sr*80.0);
    col += SNOW*0.55*tw*smoothstep(0.32, 0.05, length(sf*vec2(1.0, 1.7)))*smoothstep(0.05, 0.25, up);
  }
  // distant forest: two rows of pine silhouettes with moonlit snowy tips
  for (int L = 0; L < 2; L++){
    float fl = float(L);
    float dens = mix(9.0, 5.0, fl), hmax = mix(0.07, 0.12, fl);
    float xx = pb.x*(1.0 + fl*0.25) + fl*3.7 - uCam.x*fl*0.6;
    float xi = xx*dens, id = floor(xi), fx = fract(xi) - 0.5;
    float hh = hmax*(0.45 + 0.55*h11(id*1.3 + fl*7.0));
    float tri = hh*max(0.0, 1.0 - abs(fx)*2.0);
    float base = hz - 0.01*fl;
    float top = base + max(tri, 0.18*hmax*(0.6 + 0.4*sin(xx*2.0 + fl)));
    if (pb.y < top && pb.y > base - 0.2){
      float rim = smoothstep(top - 0.012, top, pb.y) * (fx < 0.0 ? 1.0 : 0.45);
      vec3 sil = mix(HAZE*0.12, INK*0.8, fl) + SNOW*0.16*rim*(1.0 - fl*0.4);
      col = sil;
    }
  }

  // ---- snowfield in perspective, lit by the tree
  if (p.y < hz){
    float dy = hz - p.y;
    float per = 1.0/(dy + 0.035);
    vec2 gp = vec2(p.x*per*0.35, per*0.5);
    float drift = fbm(vec2(gp.x*1.3, gp.y*0.7));
    float ridges = 0.5 + 0.5*sin(gp.y*2.4 + drift*5.0);
    float alb = 0.07 + 0.20*smoothstep(0.3, 0.85, drift) + 0.07*ridges*drift;
    alb *= mix(0.55, 1.0, smoothstep(0.0, 0.12, dy));        // haze at the horizon
    vec2 dv = (p - tb)*vec2(1.0, 3.4);
    float pool = exp(-dot(dv,dv)/(th*th*0.10));
    col = SNOW*alb*0.9 + GOLD*pool*(0.16 + 0.55*litF) + EMBER*pool*pool*0.15*litF;
    // tree shadow cast by the moon (upper left) onto the snow
    vec2 sd = (p - tb)*vec2(1.0, 3.4); float sx = sd.x + sd.y*0.9;
    col *= 1.0 - 0.45*smoothstep(0.08, 0.0, abs(sx - (-sd.y)*0.15) - (-sd.y)*0.25)*step(p.y, tb.y)*smoothstep(1.4*th, 0.2*th, length(sd));
    // glitter: sparse sparkles in the snow crust that wink as the camera moves
    vec2 gg = p/(uCH*0.9); vec2 gid = floor(gg); float gh = h21(gid + 5.0);
    if (gh > 0.975) col += SNOW*0.8*pow(max(0.0, sin(uT*2.0 + gh*500.0 + p.x*20.0)), 12.0)*smoothstep(0.32, 0.1, length(fract(gg)-0.5));
  }

  // far snow (behind the tree)
  vec3 sfar = snow(p, 3, 5, tb + vec2(0.0, th*0.5));
  col += sfar;

  // ---- the tree (2.5D cone of drooping tiers; texture coordinates turn with uRot so the tree rotates)
  vec2 q = (p - tb)/th;
  float r0 = uCH*0.95/th;                         // one character cell, in tree units
  if (q.y > -0.02 && q.y < 1.1 && abs(q.x) < 0.5){
    float hf = (q.y - 0.07)/0.86;
    if (hf < 0.0 && abs(q.x) < 0.028 && q.y > 0.0){
      col = vec3(.30,.17,.09)*(0.35 + 0.5*smoothstep(0.028, -0.01, q.x)) + GOLD*0.15*litF;
    } else if (hf >= 0.0 && hf <= 1.0){
      float wc = coneW(hf);
      float nx0 = clamp(q.x/wc, -1.5, 1.5);
      float tz = (1.0 - hf)*6.0*(1.0 - 0.1*hf) + 0.30*nx0*nx0;
      float f = fract(tz), ti = floor(tz);
      float w = wc*(0.42 + 0.58*pow(f, 0.7));
      float ang = asin(clamp(q.x/max(w, 1e-3), -1.0, 1.0));
      float fr = vn(vec2((ang + uRot)*7.0, tz*6.0)) + 0.5*vn(vec2((ang + uRot)*19.0, tz*13.0));
      w *= 0.90 + 0.1*fr;
      float m = smoothstep(w, w - 0.008, abs(q.x));
      if (m > 0.0){
        float nx = clamp(q.x/w, -1.0, 1.0), nz = sqrt(1.0 - nx*nx);
        vec3 n = normalize(vec3(nx, 0.25 + 0.55*f, nz));
        float u = asin(nx) + uRot;
        float side = sign(nx);
        float strands = smoothstep(0.25, 0.8, vn(vec2(u*9.0 + side*f*2.2, ti*3.1)));
        float needles = vn(vec2(u*28.0 + side*f*7.0, (f + ti)*6.0));
        float dif = max(dot(n, normalize(vec3(-0.6, 0.55, 0.6))), 0.0);
        float shade = (0.22 + 0.78*pow(f, 1.4)) * (0.30 + 0.80*dif) * (0.45 + 0.75*strands) * (0.7 + 0.45*needles);
        vec3 tc = PINE*2.4*shade + PINE*0.06;
        // rim light: cool moon on the left flank, warm bounce from the lights on the right
        tc += SNOW*0.30*smoothstep(0.6, 1.0, -nx)*(0.3 + 0.7*f) + GOLD*0.28*litF*smoothstep(0.65, 1.0, nx)*f;
        // inner glow of the switched-on lights
        tc += GOLD*0.10*litF*(0.4 + 0.6*f)*nz*strands;
        // snow resting on the tips of each tier
        float sn = smoothstep(0.78, 0.97, f) * smoothstep(0.35, 0.75, vn(vec2(u*9.0, ti*5.0))) * (0.35 + 0.65*dif);
        tc = mix(tc, SNOW*0.8, sn*0.85);
        col = mix(col, tc, m); tmask = m;
        // baubles (front hemisphere only)
        for (int b = 0; b < 10; b++){
          float fb = float(b);
          float bh = 0.10 + 0.78*(fb + 0.5)/10.0;
          float ba = bh*2.6*TAU + 1.7 + uRot + h11(fb*3.3)*1.4;
          float bz = cos(ba);
          if (bz < 0.15) continue;
          vec2 bp = vec2(sin(ba)*coneW(bh)*0.78, 0.07 + bh*0.86);
          float rb = max(0.017, r0*1.2);
          vec2 d = (q - bp)/rb; float dd = dot(d,d);
          if (dd < 1.0){
            float z = sqrt(1.0 - dd);
            vec3 bn = vec3(d.x, -d.y, z);
            vec3 bc = (b % 3 == 0) ? BERRY : (b % 3 == 1) ? GOLD : SNOW*0.85;
            float spec = pow(max(dot(bn, normalize(vec3(-0.5, -0.6, 0.8))), 0.0), 18.0);
            col = mix(col, bc*(0.18 + 0.55*z) + SNOW*spec*0.9 + GOLD*0.25*litF*z, smoothstep(1.0, 0.8, dd)*smoothstep(0.15, 0.4, bz));
          }
        }
      }
    }
    // fairy lights on a helix; they turn with the tree and hide behind it
    if (abs(q.x) < 0.45 && q.y < 1.0){
      vec3 acc = vec3(0);
      for (int i = 0; i < NL; i++){
        float fi = float(i);
        float lh = 0.04 + 0.90*(fi + 0.5)/float(NL);
        float a = lh*5.0*TAU + uRot + h11(fi)*0.6;
        float z = cos(a);
        vec2 lp = vec2(sin(a)*coneW(lh)*0.86, 0.07 + lh*0.86);
        vec2 d = q - lp; float dd = dot(d,d);
        if (dd > r0*r0*40.0) continue;
        float on = clamp(uLit - fi, 0.0, 1.0);
        float vis = smoothstep(-0.30, 0.30, z);
        float tw = 0.78 + 0.22*sin(uT*(1.1 + h11(fi + 3.0)*2.2) + fi*1.7);
        vec3 lc = (i % 4 == 0) ? GOLD : (i % 4 == 1) ? EMBER : (i % 4 == 2) ? SNOW : BERRY*1.2;
        float core = exp(-dd/(r0*r0*0.8)), halo = exp(-dd/(r0*r0*6.0));
        acc += lc*on*tw*(vis*core*3.2 + (0.3 + 0.7*vis)*halo*0.28);
        acc += SNOW*0.07*(1.0 - on)*vis*core;    // unlit bulbs: barely there
      }
      col += acc;
    }
    // the star: a hot core and eight thin rays (the ASCII reads them as \\ | / - ); it ignites when the cabin is ready
    vec2 sd = (p - (tb + vec2(0.0, 0.968*th)));
    float I = uStar, cr = uCH*0.55;
    float sd2 = dot(sd, sd);
    col += GOLD*(0.9 + 1.2*I)*exp(-sd2/(cr*cr)) + EMBER*I*0.35*exp(-sd2/(cr*cr*30.0));
    for (int k = 0; k < 8; k++){
      float ak = float(k)*0.7853982 + 1.5707963;
      vec2 dir = vec2(cos(ak), sin(ak));
      float a = dot(sd, dir), pr = abs(sd.x*dir.y - sd.y*dir.x);
      float len = uCH*((k % 2 == 0) ? 2.6 : 1.5)*(1.0 + 1.8*I)*((k == 6) ? 0.7 : 1.0);
      float ray = exp(-pr*pr/(uCH*uCH*0.02))*smoothstep(len, 0.0, a)*step(uCH*0.35, a);
      col += mix(GOLD, SNOW, 0.4)*(1.5 + 0.9*I)*ray;
    }
  }

  // near snow (in front of everything)
  vec3 snear = snow(p, 0, 2, tb + vec2(0.0, th*0.5));
  col += snear;

  // ---- the >IKONS mark, condensing out of light (screen-fixed title)
  if (uHasLogo > 0.5){
    vec2 lu = (p0 - uLogoR.xy)/uLogoR.zw + 0.5; lu.y = 1.0 - lu.y;
    if (all(greaterThan(lu, vec2(-0.08))) && all(lessThan(lu, vec2(1.08)))){
      vec2 lc = clamp(lu, 0.0, 1.0);
      float inb = step(0.0, lu.x)*step(lu.x, 1.0)*step(0.0, lu.y)*step(lu.y, 1.0);
      float a = textureLod(uLogoTex, lc, 0.0).a*inb;
      float th2 = smoothstep(0.05, 0.30, textureLod(uLogoTex, lc, 1.6).a)*inb;
      float halo = textureLod(uLogoTex, lc, 3.2).a*inb;
      float n = vn(lu*vec2(26.0, 12.0))*0.5 + lu.x*0.5;
      float ft = uLogo*1.3 - 0.12;
      float vis = smoothstep(n - 0.05, n + 0.03, ft);
      float front = exp(-pow((ft - n)/0.05, 2.0))*(1.0 - smoothstep(0.95, 1.0, uLogo));
      float glint = exp(-pow((lu.x - lu.y*0.35 - fract(uT*0.11)*2.6 + 0.6)/0.06, 2.0))*(1.0 - uStill);
      float stroke = max(a, th2*0.9);
      col = mix(col, col*0.35, clamp(halo*1.6, 0.0, 1.0)*vis);              // a little night behind the letters
      col += SNOW*1.25*stroke*vis + GOLD*0.22*halo*vis + GOLD*1.2*glint*stroke*vis;
      col += GOLD*2.2*front*(halo*1.5 + stroke);                              // sparks where the letters condense
    }
  }

  // ---- lens: vignette and a darker floor for the status line
  vec2 vq = p0/vec2(uA, 1.0);
  col *= mix(0.45, 1.0, smoothstep(0.95, 0.30, length(vq*vec2(1.25, 1.15))));
  col *= mix(0.30, 1.0, smoothstep(-0.50, -0.40, p0.y));
  // alpha = how much of this pixel's light is snow; the cell pass draws snow-dominated cells with snow glyphs
  float Ls = dot(sfar*(1.0 - tmask) + snear, vec3(.3,.59,.11)), Lt = dot(col, vec3(.3,.59,.11));
  o = vec4(1.0 - exp(-col*1.25), clamp(Ls/max(Lt - 0.05, 1e-4), 0.0, 1.0));
}`;

const CELL_FS = `#version 300 es
precision highp float;
out vec4 o;
uniform sampler2D uScene, uPrev, uGV;
uniform vec2 uGrid;
uniform float uA, uE, uHC, uFresh;
uniform int uNG;
uniform int uRamp[${RAMP.length}];
uniform int uSnow[4];
uniform vec4 uExit;     // star centre, wave radius, band width
const vec2 C[6] = vec2[6](${CIRC.map(([x, y]) => `vec2(${x},${(1 - y).toFixed(2)})`).join(',')});
const vec2 R = vec2(${CR[0]}, ${CR[1]});
const vec2 T[4] = vec2[4](vec2(-.5,-.5), vec2(.5,-.5), vec2(-.5,.5), vec2(.5,.5));
float lum(vec3 c){ return max(max(c.r, c.g), c.b)*0.55 + dot(c, vec3(.3,.59,.11))*0.45; }
float h21(vec2 p){ p = fract(p*vec2(123.34,456.21)); p += dot(p, p+45.32); return fract(p.x*p.y); }
void main(){
  ivec2 cell = ivec2(gl_FragCoord.xy);
  vec2 cs = 1.0/uGrid;
  float v[6]; vec3 sum = vec3(0); float snowA = 0.0;
  for (int i = 0; i < 6; i++){
    float a = 0.0;
    for (int j = 0; j < 4; j++){
      vec4 s4 = texture(uScene, (vec2(cell) + C[i] + T[j]*R)*cs); vec3 s = s4.rgb;
      sum += s; a += lum(s); snowA += s4.a*lum(s);
    }
    v[i] = max(a*0.25 - 0.07, 0.0)/0.93;      // black point: ambient night stays empty
  }
  vec3 avg = sum/24.0;
  // exit: a wave of light runs out from the star; behind it the cells open onto the cabin
  vec2 pc = ((vec2(cell) + 0.5)*cs - 0.5)*vec2(uA, 1.0);
  float front = 0.0;
  if (uExit.z > 0.0){
    float d = length(pc - uExit.xy) + (h21(vec2(cell)) - 0.5)*uExit.w*0.6;
    if (d < uExit.z - uExit.w){ o = vec4(1.0, 0.0, 0.0, 0.0); return; }
    if (d < uExit.z) front = 1.0 - (uExit.z - d)/uExit.w;
  }
  if (front > 0.0) for (int i = 0; i < 6; i++) v[i] = mix(v[i], 0.55 + 0.45*front, front);
  float m = max(max(max(v[0], v[1]), max(v[2], v[3])), max(v[4], v[5]));
  float n = min(min(min(v[0], v[1]), min(v[2], v[3])), min(v[4], v[5]));
  float mean = (v[0] + v[1] + v[2] + v[3] + v[4] + v[5])/6.0;
  int pg = int(texelFetch(uPrev, cell, 0).r*255.0 + 0.5) & 31;
  bool keep = uFresh < 0.5;
  int bi = 0;
  float sw = snowA/max(dot(sum, vec3(.3,.59,.11))*0.45 + max(max(sum.r, sum.g), sum.b)*0.55, 1e-4);
  if (sw > 0.6 && m > 0.06 && front == 0.0){
    // a snowflake: ' high in the cell, . low in it, * or o when it is big and close
    float top = v[0] + v[1], bot = v[4] + v[5];
    float pos = (bot - top)/max(top + bot + v[2] + v[3], 1e-4);
    bi = mean > 0.55 ? uSnow[3] : mean > 0.28 ? uSnow[2] : pos > 0.12 ? uSnow[1] : pos < -0.12 ? uSnow[0] : (mean > 0.16 ? uSnow[2] : uSnow[1]);
  } else if (m - n < 0.20 + 0.35*mean || m < 0.30){
    // flat cell: brightness ramp, with a dead band around the previous step against flicker
    float x = pow(clamp(mean, 0.0, 1.0), 0.85)*float(${RAMP.length}) - 0.15;
    int ri = clamp(int(x), 0, ${RAMP.length - 1});
    bi = uRamp[ri];
    if (keep && pg != bi) for (int r = 0; r < ${RAMP.length}; r++)
      if (uRamp[r] == pg && abs(x - (float(r) + 0.5)) < 0.85) bi = pg;
  } else {
    // structured cell: contrast-sharpen the 6-D shape vector, then the nearest glyph by shape
    if (m > 0.002) for (int i = 0; i < 6; i++) v[i] = pow(v[i]/m, uE)*m;
    float best = 1e9;
    for (int g = 0; g < 64; g++){
      if (g >= uNG) break;
      vec4 a = texelFetch(uGV, ivec2(g, 0), 0); vec2 b = texelFetch(uGV, ivec2(g, 1), 0).xy;
      vec4 da = vec4(v[0], v[1], v[2], v[3]) - a; vec2 db = vec2(v[4], v[5]) - b;
      float d = dot(da, da) + dot(db, db);
      if (d < best){ best = d; bi = g; }
    }
    // temporal hysteresis: keep last frame's glyph unless the new one is clearly better
    if (keep && pg < uNG && pg != bi){
      vec4 a = texelFetch(uGV, ivec2(pg, 0), 0); vec2 b = texelFetch(uGV, ivec2(pg, 1), 0).xy;
      vec4 da = vec4(v[0], v[1], v[2], v[3]) - a; vec2 db = vec2(v[4], v[5]) - b;
      if (dot(da, da) + dot(db, db) < best*1.15 + 0.006) bi = pg;
    }
  }
  float mx = max(max(avg.r, avg.g), avg.b);
  vec3 col = avg/max(mx, 1e-3) * clamp(mix(0.40, 0.72, uHC) + mix(0.85, 0.5, uHC)*sqrt(mx), 0.0, 1.0);
  col = mix(col, vec3(1.0, 0.93, 0.74), front*0.85);
  // r = glyph (5 bits) + how far the cell's night background has burnt away (3 bits); 255 = fully open
  int bgFade = int(clamp((1.0 - front)*1.6, 0.0, 1.0)*7.0 + 0.5)*int(front > 0.0);
  o = vec4(float(bi + 32*bgFade)/255.0, col);
}`;

const OUT_FS = `#version 300 es
precision highp float;
out vec4 o;
uniform sampler2D uCells, uAtlas;
uniform ivec2 uCellPx;
uniform int uAtlasCols;
uniform vec3 uBg;
void main(){
  ivec2 px = ivec2(gl_FragCoord.xy);
  ivec2 cell = px/uCellPx;
  vec4 c = texelFetch(uCells, cell, 0);
  int raw = int(c.r*255.0 + 0.5);
  if (raw == 255){ o = vec4(0.0); return; }
  int gi = raw & 31;
  float bgA = 1.0 - float(raw >> 5)/7.0;
  ivec2 lp = px - cell*uCellPx;
  ivec2 tile = ivec2(gi % uAtlasCols, gi / uAtlasCols);
  float cov = texelFetch(uAtlas, tile*uCellPx + ivec2(lp.x, uCellPx.y - 1 - lp.y), 0).r;
  float a = cov + bgA*(1.0 - cov);
  o = vec4(c.gba*cov + uBg*bgA*(1.0 - cov), a);      // premultiplied
}`;

// ------------------------------------------------------------------ glyphs: atlas + shape vectors

function fontMetrics(fsD) {
  const c = document.createElement('canvas').getContext('2d');
  c.font = `400 ${fsD}px ${FONT}`;
  const adv = c.measureText('M').width / fsD;
  const H = c.measureText('H'), g = c.measureText('g|');
  const asc = H.actualBoundingBoxAscent / fsD || 0.72, desc = g.actualBoundingBoxDescent / fsD || 0.2;
  return { adv: adv || 0.62, asc, desc };
}

function drawGlyphs(cw, ch, fs, met, cols) {
  const rows = Math.ceil(GLYPHS.length / cols);
  const cv = document.createElement('canvas');
  cv.width = cw * cols; cv.height = ch * rows;
  const c = cv.getContext('2d', { willReadFrequently: true });
  c.fillStyle = '#fff';
  c.font = `400 ${fs}px ${FONT}`;
  c.textBaseline = 'alphabetic';
  const base = (ch - (met.asc + met.desc) * fs) / 2 + met.asc * fs;
  [...GLYPHS].forEach((g, i) => {
    const w = c.measureText(g).width;
    c.fillText(g, (i % cols) * cw + (cw - w) / 2, Math.floor(i / cols) * ch + base);
  });
  return c.getImageData(0, 0, cv.width, cv.height);
}

function buildGlyphs(cwD, chD, fsD) {
  const met = fontMetrics(fsD);
  const ATC = 16;
  const atlas = drawGlyphs(cwD, chD, fsD, met, ATC);
  const a8 = new Uint8Array(atlas.width * atlas.height);
  for (let i = 0; i < a8.length; i++) a8[i] = atlas.data[i * 4 + 3];
  // shape vectors from a large render with identical proportions
  const S = 64 / cwD, hw = 64, hh = Math.round(chD * S);
  const hi = drawGlyphs(hw, hh, fsD * S, met, ATC);
  const n = GLYPHS.length, vec = new Float32Array(n * 6);
  for (let gi = 0; gi < n; gi++) {
    const ox = (gi % ATC) * hw, oy = Math.floor(gi / ATC) * hh;
    CIRC.forEach(([cx, cy], k) => {
      let s = 0, cnt = 0;
      const rx = CR[0] * hw, ry = CR[1] * hh, x0 = cx * hw, y0 = cy * hh;
      for (let y = Math.floor(y0 - ry); y <= y0 + ry; y++) for (let x = Math.floor(x0 - rx); x <= x0 + rx; x++) {
        const dx = (x + 0.5 - x0) / rx, dy = (y + 0.5 - y0) / ry;
        if (dx * dx + dy * dy > 1 || x < 0 || y < 0 || x >= hw || y >= hh) continue;
        s += hi.data[((oy + y) * hi.width + ox + x) * 4 + 3] / 255; cnt++;
      }
      vec[gi * 6 + k] = cnt ? s / cnt : 0;
    });
  }
  const raw = vec.slice();
  // normalise each component by its maximum over the set, so a fully lit cell maps to the densest glyph
  for (let k = 0; k < 6; k++) {
    let mx = 1e-6;
    for (let gi = 0; gi < n; gi++) mx = Math.max(mx, vec[gi * 6 + k]);
    for (let gi = 0; gi < n; gi++) vec[gi * 6 + k] /= mx;
  }
  const gv = new Float32Array(n * 2 * 4);
  for (let gi = 0; gi < n; gi++) {
    for (let k = 0; k < 4; k++) gv[gi * 4 + k] = vec[gi * 6 + k];
    gv[(n + gi) * 4] = vec[gi * 6 + 4]; gv[(n + gi) * 4 + 1] = vec[gi * 6 + 5];
  }
  // the ramp, ordered by how much ink each glyph really puts down in this font
  const ink = (gi) => { let s = 0; for (let k = 0; k < 6; k++) s += raw[gi * 6 + k]; return s; };
  const ramp = [...RAMP].map((_, i) => i).sort((a, b) => ink(a) - ink(b));
  return { a8, aw: atlas.width, ah: atlas.height, atc: ATC, gv, n, adv: met.adv, ramp };
}

// ------------------------------------------------------------------ the GPU pipeline

function createRenderer(canvas) {
  const gl = canvas.getContext('webgl2', { alpha: true, premultipliedAlpha: true, antialias: false, depth: false, stencil: false, powerPreference: 'low-power' });
  if (!gl) return null;
  const sh = (type, src) => {
    const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(gl.getShaderInfoLog(s));
    return s;
  };
  const vs = sh(gl.VERTEX_SHADER, VS);
  const prog = (fs) => {
    const p = gl.createProgram();
    gl.attachShader(p, vs); gl.attachShader(p, sh(gl.FRAGMENT_SHADER, fs));
    gl.bindAttribLocation(p, 0, 'aP'); gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS) && !gl.isContextLost()) throw new Error(gl.getProgramInfoLog(p));
    const u = {}, n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < n; i++) { const name = gl.getActiveUniform(p, i).name.replace(/\[0\]$/, ''); u[name] = gl.getUniformLocation(p, name); }
    return { p, u };
  };
  const P = { scene: prog(SCENE_FS), cell: prog(CELL_FS), out: prog(OUT_FS) };
  const buf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);

  const tex = (w, h, ifmt, fmt, type, data, filter = gl.NEAREST, mip = false) => {
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, ifmt, w, h, 0, fmt, type, data);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, mip ? gl.LINEAR_MIPMAP_LINEAR : filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    if (mip) gl.generateMipmap(gl.TEXTURE_2D);
    return t;
  };
  const target = (w, h, filter) => {
    const t = tex(w, h, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, null, filter);
    const f = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, f);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
    return { t, f, w, h };
  };
  const bind = (unit, t, loc) => { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, t); gl.uniform1i(loc, unit); };

  let G = null, scene = null, cells = [null, null], ping = 0, fresh = true, glyphT = null, atlasT = null;
  let logoT = tex(1, 1, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4)), hasLogo = 0;
  const own = [];
  const drop = () => { for (const o of own.splice(0)) o.f ? (gl.deleteFramebuffer(o.f), gl.deleteTexture(o.t)) : gl.deleteTexture(o); };

  return {
    gl,
    setLogo(img) {
      gl.deleteTexture(logoT);
      logoT = tex(img.width, img.height, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, img, gl.LINEAR, true);
      hasLogo = 1;
    },
    setup(g) {                         // g: { cols, rows, cwD, chD, sx, sy, glyphs }
      drop();
      G = g;
      scene = target(g.cols * g.sx, g.rows * g.sy, gl.LINEAR);
      cells = [target(g.cols, g.rows, gl.NEAREST), target(g.cols, g.rows, gl.NEAREST)];
      atlasT = tex(g.glyphs.aw, g.glyphs.ah, gl.R8, gl.RED, gl.UNSIGNED_BYTE, g.glyphs.a8);
      glyphT = tex(g.glyphs.n, 2, gl.RGBA32F, gl.RGBA, gl.FLOAT, g.glyphs.gv);
      own.push(scene, cells[0], cells[1], atlasT, glyphT);
      fresh = true;
    },
    draw(s) {                          // s: per-frame scene state
      const { scene: SP, cell: CP, out: OP } = P;
      gl.bindFramebuffer(gl.FRAMEBUFFER, scene.f); gl.viewport(0, 0, scene.w, scene.h);
      gl.useProgram(SP.p);
      const u = SP.u;
      gl.uniform2f(u.uRes, scene.w, scene.h); gl.uniform1f(u.uA, G.A);
      gl.uniform1f(u.uT, s.t); gl.uniform1f(u.uLit, s.lit); gl.uniform1f(u.uStar, s.star); gl.uniform1f(u.uLogo, s.logo);
      gl.uniform1f(u.uCH, 1 / G.rows); gl.uniform1f(u.uCW, G.A / G.cols); gl.uniform1f(u.uCols, G.cols); gl.uniform1f(u.uZoom, s.zoom); gl.uniform1f(u.uRot, s.rot); gl.uniform1f(u.uHz, G.L.hz);
      gl.uniform1f(u.uStill, s.still ? 1 : 0);
      gl.uniform2f(u.uCam, s.cam[0], s.cam[1]);
      gl.uniform3f(u.uTree, ...G.L.tree); gl.uniform4f(u.uLogoR, ...G.L.logo);
      gl.uniform1f(u.uHasLogo, hasLogo); bind(0, logoT, u.uLogoTex);
      gl.drawArrays(gl.TRIANGLES, 0, 3);

      const dst = cells[ping ^ 1], src = cells[ping];
      gl.bindFramebuffer(gl.FRAMEBUFFER, dst.f); gl.viewport(0, 0, G.cols, G.rows);
      gl.useProgram(CP.p);
      bind(0, scene.t, CP.u.uScene); bind(1, src.t, CP.u.uPrev); bind(2, glyphT, CP.u.uGV);
      gl.uniform2f(CP.u.uGrid, G.cols, G.rows); gl.uniform1f(CP.u.uA, G.A); gl.uniform1f(CP.u.uE, 1.8);
      gl.uniform1f(CP.u.uHC, s.hc ? 1 : 0); gl.uniform1f(CP.u.uFresh, fresh ? 1 : 0); gl.uniform1i(CP.u.uNG, G.glyphs.n);
      gl.uniform1iv(CP.u.uRamp, G.glyphs.ramp);
      gl.uniform1iv(CP.u.uSnow, SNOWG);
      gl.uniform4f(CP.u.uExit, ...s.exit);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      ping ^= 1; fresh = false;

      gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight);
      gl.useProgram(OP.p);
      bind(0, dst.t, OP.u.uCells); bind(1, atlasT, OP.u.uAtlas);
      gl.uniform2i(OP.u.uCellPx, G.cwD, G.chD); gl.uniform1i(OP.u.uAtlasCols, G.glyphs.atc);
      gl.uniform3f(OP.u.uBg, ...(s.hc ? [0.02, 0.012, 0.008] : [0.044, 0.024, 0.017]));
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    },
    destroy() {
      try { drop(); gl.deleteTexture(logoT); gl.getExtension('WEBGL_lose_context')?.loseContext(); } catch { /* already gone */ }
    },
  };
}

// composition in screen units (frame height = 1, width = A, origin at the centre, y up)
function compose(A) {
  if (A >= 1.15) {
    const th = A > 2 ? 0.80 : 0.76;
    // tree left of centre, where the cabin's real tree stands, so the exit's light wave starts from its star
    const lw = Math.min(0.42 * A, 0.95);
    const tree = [-Math.min(0.15 * A, 0.34), -0.42, th];
    return { tree, logo: [A / 2 - lw / 2 - Math.min(0.07 * A, 0.16), 0.07, lw, lw * 90 / 190], hz: tree[1] + th * 0.2, portrait: false };
  }
  const th = Math.min(0.5, (0.8 * A) / 0.7);
  const lw = Math.min(0.92 * A, 0.75);
  const tree = [0, -0.40, th];
  return { tree, logo: [0, 0.335, lw, lw * 90 / 190], hz: tree[1] + th * 0.2, portrait: true };
}

// ------------------------------------------------------------------ loader

export function createLoader(root) {
  if (!root) { root = document.createElement('div'); root.id = 'loader'; document.body.prepend(root); }
  const mq = (q) => typeof matchMedia === 'function' && matchMedia(q).matches;
  const reduced = () => mq('(prefers-reduced-motion: reduce)');
  const hc = () => mq('(prefers-contrast: more)');

  // a11y: one polite status region. All art is aria-hidden; the region only ever holds a short sentence,
  // updated at 25% steps, then "Ready".
  root.classList.add('ikl');
  root.setAttribute('role', 'status');
  root.setAttribute('aria-live', 'polite');
  root.setAttribute('aria-atomic', 'true');
  root.removeAttribute('hidden');
  root.removeAttribute('aria-hidden');
  root.innerHTML = `
    <canvas class="ikl-cv" aria-hidden="true"></canvas>
    <div class="ikl-hud" aria-hidden="true">
      <p class="ikl-line"><span class="ikl-prompt">&gt;</span> <span class="ikl-text">warming up… 0%</span><span class="ikl-cursor"></span></p>
      <p class="ikl-line ikl-stall"><span class="ikl-prompt">&gt;</span> still loading — slow connection?</p>
    </div>
    <p class="ikl-sr"></p>`;
  const $ = (s) => root.querySelector(s);
  const canvas = $('.ikl-cv'), hud = $('.ikl-hud'), textEl = $('.ikl-text'), stallEl = $('.ikl-stall'), srEl = $('.ikl-sr');

  let target = 0, shown = 0, label = null, done = false, finishing = null;
  let announced = 0, stallTold = false, stallTimer = 0, statusKey = '';
  let raf = 0, lastNow = 0, lastDraw = 0, t = 0, R = null, G = null, glyphKey = '', exitT0 = 0, onExit = null, resizeTimer = 0;
  let drawn = false;
  const timers = new Set();
  const later = (fn, ms) => { const id = setTimeout(() => { timers.delete(id); fn(); }, ms); timers.add(id); return id; };
  const say = (msg) => { srEl.textContent = msg; };
  later(() => { if (!announced && !done) say('Loading the IKONS Christmas cabin…'); }, 500);

  // -------------------------------------------------- renderer (falls back to the plain logo + status line)
  try { R = createRenderer(canvas); } catch (e) { R = null; console.warn('[loader] ASCII renderer unavailable:', e.message); }
  if (!R) fallback();
  function fallback() {
    if (R) { R.destroy(); R = null; }
    cancelAnimationFrame(raf); raf = 0;
    canvas.remove();
    if (!root.querySelector('.ikl-logo')) {
      const img = new Image(); img.className = 'ikl-logo'; img.alt = ''; img.src = '/ikons-logo.png';
      img.setAttribute('aria-hidden', 'true');
      root.insertBefore(img, hud);
    }
    root.classList.add('is-plain');
  }
  if (R) {
    canvas.addEventListener('webglcontextlost', (e) => { e.preventDefault(); if (!done) fallback(); }, { once: true });
    const img = new Image();
    img.onload = () => { if (R && !done) { R.setLogo(img); if (reduced()) still(); } };
    img.src = '/ikons-logo.png';
  }

  // -------------------------------------------------- grid from the viewport: ~5–9 css px wide cells (≈64–285 columns, like an ASCII video)
  function fit() {
    if (!R) return;
    const vw = root.clientWidth || innerWidth, vh = root.clientHeight || innerHeight;
    const dpr = Math.min(2, Math.max(1, devicePixelRatio || 1));
    let cwCss = Math.min(9, Math.max(vw < 480 ? 5 : 6, vw / 190));
    if ((vw / cwCss) * (vh / (cwCss * 1.75)) > 30000) cwCss = Math.sqrt((vw * vh) / (30000 * 1.75));
    const cwD = Math.max(5, Math.round(cwCss * dpr));
    const key = cwD + '|' + (document.fonts?.check?.(`16px "Martian Mono Variable"`) ? 'm' : 'f');
    if (key !== glyphKey || !G) {
      const adv = fontMetrics(40).adv;
      const fsD = cwD / adv;
      const chD = Math.round(fsD * 1.12);
      G = { cwD, chD, glyphs: buildGlyphs(cwD, chD, fsD), fsCss: fsD / dpr };
      glyphKey = key;
    }
    const W = Math.round(vw * dpr), H = Math.round(vh * dpr);
    canvas.width = W; canvas.height = H;
    canvas.style.width = vw + 'px'; canvas.style.height = vh + 'px';
    const cols = Math.ceil(W / G.cwD), rows = Math.ceil(H / G.chD);
    const many = cols * rows > 16000;
    Object.assign(G, { cols, rows, sx: many ? 3 : 4, sy: many ? 4 : 6, A: (cols * G.cwD) / (rows * G.chD), dpr });
    G.L = compose(G.A);
    R.setup(G);
    placeHud(vw, vh);
    drawn = false;
  }

  // the status line sits under the mark (left-aligned in landscape, centred in portrait), snapped to the grid rows
  function placeHud(vw, vh) {
    const gw = (G.cols * G.cwD) / G.dpr, gh = (G.rows * G.chD) / G.dpr, cut = gh - vh, ch = G.chD / G.dpr;
    const toX = (x) => (x / G.A + 0.5) * gw, toY = (y) => (0.5 - y) * gh - cut;
    const [lx, ly, lw, lh] = G.L.logo;
    hud.style.fontSize = Math.max(12, Math.min(15, G.fsCss * 1.15)) + 'px';
    hud.dataset.pos = G.L.portrait ? 'center' : 'logo';
    hud.style.left = G.L.portrait ? '50%' : Math.round(toX(lx - lw / 2) + G.cwD / G.dpr) + 'px';
    hud.style.top = Math.round(Math.ceil(toY(ly - lh / 2) / ch + (G.L.portrait ? 1 : 1.5)) * ch) + 'px';
  }

  // -------------------------------------------------- per-frame state
  function state(now) {
    const ex = exitT0 ? (now - exitT0) / 1000 : 0;
    const lit = Math.min(NL, shown * NL * 1.02);
    let star = 0.3 + 0.3 * Math.max(0, (shown - 0.9) / 0.1);
    let exit = [0, 0, 0, 0];
    if (exitT0 && G) {
      star = 0.6 + 1.2 * Math.min(1, ex / 0.3);
      const [tx, by, th] = G.L.tree, sx = tx, sy = by + th * 0.968;
      const band = 0.16, far = Math.hypot(G.A / 2 + Math.abs(sx), 0.5 + Math.abs(sy)) + band;
      const w = Math.min(1, Math.max(0, (ex - 0.16) / 0.74));
      exit = [sx, sy, (w * w * (3 - 2 * w)) * far, band];
    }
    return {
      t, lit, star, exit, hc: hc(),
      logo: Math.min(1, Math.max(0, (t - 0.25) / 2.0)),
      zoom: 1 + 0.07 * (1 - Math.exp(-t / 7)) + 0.008 * Math.sin(t * 0.31),
      rot: t * 0.22,
      cam: [0.014 * Math.sin(t * 0.21), 0.008 * Math.sin(t * 0.17 + 1)],
      still: false,
    };
  }

  function render(s) {
    if (!R || !G) return;
    R.draw(s);
    if (!drawn) { drawn = true; root.classList.add('is-on'); }
  }

  function frame(now) {
    raf = 0;
    if (done || !R) return;
    if (document.hidden) return;                       // resumes on visibilitychange
    raf = requestAnimationFrame(frame);
    const dt = Math.min(0.1, Math.max(0, (now - lastNow) / 1000)); lastNow = now;
    if (!exitT0 && now - lastDraw < 32) return;        // 30 fps is plenty for "video"; 60 during the exit
    const step = Math.min(0.1, (now - (lastDraw || now)) / 1000); lastDraw = now;
    t += step || dt;
    if (shown < target) shown = Math.min(target, shown + Math.max(0.03 * step, (target - shown) * (1 - Math.exp(-3 * step))));
    if (exitT0) shown = Math.min(1, shown + step * 3);
    status();
    render(state(now));
    if (exitT0 && (now - exitT0) > 940 && onExit) { const f = onExit; onExit = null; f(); }
  }
  function kick() { if (!raf && !done && R && !reduced() && !document.hidden) { lastNow = performance.now(); raf = requestAnimationFrame(frame); } }

  // reduced motion: one still frame, re-rendered only when the lights (progress) change
  let stillTimer = 0;
  function still() {
    if (!R || done || stillTimer) return;
    stillTimer = later(() => {
      stillTimer = 0;
      shown = target; status();
      const s = state(performance.now());
      Object.assign(s, { t: 7, logo: 1, zoom: 1.05, rot: 1.4, cam: [0, 0], still: true });
      render(s);
    }, drawn ? 250 : 0);
  }

  function status() {
    const pct = Math.round(shown * 100);
    const text = finishing ? READY_TEXT : `${phrase(label) || 'warming up'}… ${pct}%`;
    if (text !== statusKey) { statusKey = text; textEl.textContent = text; }
  }

  function armStall() {
    clearTimeout(stallTimer); timers.delete(stallTimer);
    stallEl.classList.remove('is-on');
    if (done || finishing) return;
    stallTimer = later(() => {
      stallEl.classList.add('is-on');
      if (!stallTold) { stallTold = true; say('Still loading. The connection seems slow.'); }
    }, STALL_MS);
  }
  armStall();

  const onResize = () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(() => { if (!done) { fit(); reduced() ? still() : kick(); } }, 120); };
  const onVis = () => { if (!document.hidden) { lastDraw = 0; kick(); } };
  const onMotion = () => { if (reduced()) { cancelAnimationFrame(raf); raf = 0; still(); } else kick(); };
  const motionMq = typeof matchMedia === 'function' ? matchMedia('(prefers-reduced-motion: reduce)') : null;
  addEventListener('resize', onResize);
  document.addEventListener('visibilitychange', onVis);
  motionMq?.addEventListener?.('change', onMotion);

  // start immediately with whatever monospace is there; rebuild the glyphs once Martian Mono arrives
  // first frame as soon as Martian Mono is in, or after 180 ms with the fallback mono (then rebuilt once it lands)
  if (R) {
    const start = () => { if (!done && R) { fit(); reduced() ? still() : kick(); } };
    const face = document.fonts?.load ? document.fonts.load(`400 16px "Martian Mono Variable"`, GLYPHS) : Promise.resolve();
    let started = false;
    Promise.race([face, wait(180)]).then(() => { started = true; start(); }, () => { started = true; start(); });
    face.then(() => { if (started && G && !glyphKey.endsWith('m')) start(); }, () => {});
  }
  status();

  function teardown() {
    done = true;
    cancelAnimationFrame(raf); raf = 0;
    for (const id of timers) clearTimeout(id);
    timers.clear(); clearTimeout(resizeTimer);
    removeEventListener('resize', onResize);
    document.removeEventListener('visibilitychange', onVis);
    motionMq?.removeEventListener?.('change', onMotion);
    if (R) { R.destroy(); R = null; }
    root.hidden = true;                         // out of the a11y tree and the layout
    root.setAttribute('aria-hidden', 'true');
    root.classList.remove('is-leaving');
    canvas.remove(); hud.remove();
  }

  const fade = (el, ms, delay = 0) => el.animate
    ? el.animate([{ opacity: getComputedStyle(el).opacity }, { opacity: 0 }], { duration: ms, delay, easing: 'ease-in', fill: 'forwards' }).finished.catch(() => {})
    : Promise.resolve();

  return {
    progress(p, lbl) {
      if (done || finishing) return;
      const v = Math.min(1, Math.max(0, Number(p) || 0));
      if (lbl != null && lbl !== '') label = lbl;
      if (v > target) {
        target = v;
        armStall();
        const step = Math.floor(v * 4) / 4;
        if (step > announced && step < 1) { announced = step; say(`Loading, ${Math.round(step * 100)} percent`); }
      }
      if (reduced() || !R) { shown = target; status(); if (R) still(); } else kick();
    },
    finish() {
      if (finishing) return finishing;
      root.style.pointerEvents = 'none';         // the cabin is usable while the curtain lifts
      finishing = (async () => {
        target = 1;
        clearTimeout(stallTimer); timers.delete(stallTimer);
        stallEl.classList.remove('is-on');
        say('Ready');
        status();
        if (done) return;
        if (!R || reduced() || document.hidden) {
          // reduced motion: everything lit, one 300 ms crossfade (WAAPI: the global reduced-motion rule clips CSS transitions)
          if (R) { clearTimeout(stillTimer); timers.delete(stillTimer); stillTimer = 0; shown = 1; still(); await wait(30); }
          if (root.animate && !document.hidden) await Promise.race([fade(root, 300), wait(700)]);
        } else {
          // the star ignites, a wave of light runs out from it and the characters open onto the cabin
          root.classList.add('is-leaving');
          exitT0 = performance.now(); lastDraw = 0;
          fade(hud, 260);
          kick();
          await Promise.race([new Promise((r) => { onExit = r; }), wait(1600)]);
          await Promise.race([fade(root, 140), wait(300)]);
        }
        teardown();
      })();
      return finishing;
    },
  };
}
