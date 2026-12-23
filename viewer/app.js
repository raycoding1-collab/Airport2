// Cloudwater viewer. World units are metres, Z is up, matching the Blender scene.
import * as THREE from 'three';
import { OrbitControls } from 'controls';

const $ = id => document.getElementById(id);
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;

/* ---------- Gallery and facts: work even without WebGL ---------- */
const shots = [
  ['edge', 'The plateau at sunrise'], ['sunward', 'Sunbeams through the eastern gap'], ['hall', 'The hall, beneath the fall'],
  ['canyon', 'Between two arms'], ['halo', 'Level with the Halo'], ['dusk', 'Blue hour'],
  ['concourse', 'A garden arm'], ['ring', 'The runway on the crest'], ['gates', 'Gates on the lake'], ['night', 'The dam by lamplight'],
].filter(([k]) => $('shots').dataset.ready.split(' ').includes(k));
const facts = [
  ['470 MWh', 'released when the lake drops 2 m'], ['128 m', 'from the river to the crest of the dam'],
  ['9.4 km', 'around the runway centreline'], ['17.6°', 'steepest bank, at the outer edge'],
  ['141 m', 'fall of the water veil under the Halo'], ['91', 'spillways, each dropping about 85 m'],
  ['0.51 km²', 'of ground covered by one continuous roof'], ['1.6 km²', 'of water terraces between runway and lake'],
];
$('facts').innerHTML = facts.map(([n, t]) => `<div><strong>${n}</strong>${t}</div>`).join('');
$('shots').innerHTML = shots.map(([k, t]) => `<button data-k="${k}"><img loading="lazy" src="img/${k}-1600.jpg" alt="${t}"><span>${t}</span></button>`).join('');
const big = $('big'), bigImg = big.querySelector('img');
$('shots').onclick = e => {
  const b = e.target.closest('button'); if (!b) return;
  const t = shots.find(s => s[0] === b.dataset.k)[1];
  bigImg.src = `img/${b.dataset.k}-4k.jpg`; bigImg.alt = t; big.querySelector('p').textContent = t;
  big.classList.remove('full'); big.showModal();
};
bigImg.onclick = () => big.classList.toggle('full');
$('shut').onclick = () => big.close();
big.onclose = () => bigImg.removeAttribute('src');

/* ---------- Shaders ---------- */
const COMMON = `
uniform float time, night, flow; uniform vec3 sun; uniform sampler2D sky, dusk;
const float PI = 3.14159265;
float hash(vec2 p){ p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float vn(vec2 p){ vec2 i = floor(p), f = fract(p); f = f*f*(3.-2.*f);
  return mix(mix(hash(i), hash(i+vec2(1,0)), f.x), mix(hash(i+vec2(0,1)), hash(i+vec2(1,1)), f.x), f.y); }
float fbm(vec2 p){ float a = .5, s = 0.; for(int i=0;i<4;i++){ s += a*vn(p); p = p*2.03+17.1; a *= .5; } return s/.9375; }
vec3 rawSky(vec3 d, float lod){ float u = .5 - atan(d.y, d.x) / (2.*PI), v = (90. - degrees(asin(clamp(d.z,-1.,1.)))) / 92.8125;
  vec2 q = vec2(u, 1. - min(v, .985)); return mix(textureLod(sky, q, lod).rgb, textureLod(dusk, q, lod).rgb, night); }
vec3 skyLight(vec3 d, float lod){ vec3 c = rawSky(d, lod); return c*c*mix(1.35, .55, night); }
vec3 sunCol(){ return vec3(3.9, 2.75, 1.75) * (1. - night); }
vec3 ambient(vec3 n){ return mix(mix(vec3(.20,.18,.15), vec3(.36,.45,.60), n.z*.5+.5), mix(vec3(.045,.050,.06), vec3(.10,.13,.20), n.z*.5+.5), night); }
vec3 tone(vec3 x){ x *= mix(.92, 1.25, night); x = (x*(2.51*x+.03))/(x*(2.43*x+.59)+.14); return pow(clamp(x,0.,1.), vec3(1./2.2)); }
vec3 mistCol(vec3 v){ float s = pow(max(dot(v, sun), 0.), 5.); return mix(mix(vec3(.50,.58,.66), vec3(1.10,.84,.56), s), vec3(.13,.17,.25), night); }
vec3 air(vec3 c, vec3 p){ vec3 d = p - cameraPosition; float L = length(d); vec3 v = d / L;
  float H = 21., a = max(cameraPosition.z + 90., 0.) / H, b = max(p.z + 90., 0.) / H, k = b - a;
  float m = abs(k) < .001 ? exp(-a) : (exp(-a) - exp(-b)) / k;
  float t = m * L * .0040 + L * 1.5e-5; return mix(mistCol(v), c, exp(-t)); }
`;
const VERT = `
attribute vec4 tint; attribute vec2 flowUV; varying vec3 P, N, C; varying float S; varying vec2 F;
void main(){ vec4 w = modelMatrix * vec4(position, 1.); P = w.xyz; N = mat3(modelMatrix) * normal; C = tint.rgb*tint.rgb; S = tint.a; F = flowUV; gl_Position = projectionMatrix * viewMatrix * w; }`;
const HEAD = COMMON + `varying vec3 P, N, C; varying float S; varying vec2 F;
vec3 nrm(){
#ifdef FLAT
  vec3 n = normalize(cross(dFdx(P), dFdy(P)));
#else
  vec3 n = normalize(N);
#endif
  return dot(n, cameraPosition - P) < 0. ? -n : n; }
vec3 lit(vec3 c, vec3 n){
#ifdef INDOOR
  float r = length(P.xy), room = smoothstep(236., 226., r);                     // lantern light, strongest around the fall
#ifdef ARM
  room = 1.; r = min(r, 60.); n = vec3(n.xy*.2, n.z);
#endif
#ifdef SHELL
  if (n.z > 0.) return vec3(.70,.69,.65) * (ambient(n) + sunCol() * S * max(dot(n, sun), 0.));     // the pearl top, seen from outside
  room = 1.; r = min(r, 190.); n.z = mix(n.z, .35, smoothstep(180., 240., length(P.xy)));
#endif
  vec3 warm = vec3(1.05,.66,.36) * (.20 + .75*exp(-r/120.)) * (.62 + .38*n.z + .25*max(dot(n.xy, -P.xy)/max(r,1.), 0.)) * mix(.62, 1., night);
  vec3 day = skyLight(vec3(0.,0.,1.), 6.) * exp(-r/95.) * (.35 + .65*max(n.z,0.)) * .9;
  return c * mix(ambient(n) + sunCol()*S*max(dot(n,sun),0.), warm + day + sunCol()*S*max(dot(n,sun),0.)*.5, room);
#else
  return c * (ambient(n) + sunCol() * S * max(dot(n, sun), 0.));
#endif
}
`;
const FRAG = {
  solid: `void main(){ vec3 n = nrm(), c = C; float L = distance(P, cameraPosition);
#ifdef INDOOR
    c *= .80 + .40*fbm(P.xy*.35 + P.z*.6);
#endif
#ifdef SHELL
    float an = atan(P.y, P.x)*63./(2.*PI), rr = length(P.xy)*.085, near = 1./(1. + L*.012);                     // beams, drawn rather than modelled in the arms
    float bm = max(smoothstep(.40, .47, abs(fract(an + rr) - .5)), smoothstep(.40, .47, abs(fract(an - rr) - .5)));
    c = mix(c, vec3(.95,.90,.80), bm*(.35 + .65*near)*smoothstep(228., 240., length(P.xy)));
#endif
#ifdef WALLS
    float leaf = vn(vec2(dot(P.xy, vec2(-n.y,n.x))*2.6, P.z*1.5))*.5 + vn(P.xy*4. + P.z*5.)*.5, hang = vn(vec2(dot(P.xy, vec2(-n.y,n.x))*.45, 3.));
    c = mix(c, vec3(.035,.075,.014)*(.5+1.6*leaf), step(abs(n.z),.5) * smoothstep(.36,.50, leaf*.42 + hang*.55));
#endif
    vec3 o = lit(c, n);
#ifdef ARCADE
    float u = abs(fract(atan(P.y,P.x)/(2.*PI)*180.) - .5), head = 25. + 8.*sqrt(max(1. - pow(u/.33, 2.), 0.)), stain = vn(vec2(atan(P.y,P.x)*1600., P.z*.05));
    o *= .7 + .6*stain; o += vec3(1.,.52,.20) * step(u,.33) * step(1.,P.z) * step(P.z,head) * smoothstep(-12., 31., P.z) * mix(.10, .72, night);
#endif
    gl_FragColor = vec4(tone(air(o, P)), 1.); }`,
  land: `void main(){ vec3 n = nrm(); float g = vn(P.xy*.35)*.5 + vn(P.xy*.09)*.5, fade = 1./(1. + distance(P, cameraPosition)*.0006), q = mix(.5, vn(vec2(atan(P.y,P.x)*420., P.z*.035)), fade + .15);
    float up = smoothstep(.45, .8, n.z); vec3 c = C * mix(vec3(1.22,1.08,.90)*(.55 + .9*q), vec3(.95,.92,.9)*(.6 + .8*g), up); gl_FragColor = vec4(tone(air(lit(c, n), P)), 1.); }`,
  gloss: `void main(){ vec3 n = nrm(), v = normalize(P - cameraPosition), r = reflect(v, n); float f = .05 + .95*pow(1. - max(dot(n,-v),0.), 5.);
    r.z = abs(r.z); vec3 c = lit(C, n) + skyLight(r, 3.) * f * .8 + sunCol() * S * pow(max(dot(r, sun),0.), 180.) * 1.5; gl_FragColor = vec4(tone(air(c, P)), 1.); }`,
  glass: `void main(){ vec3 n = nrm(), v = normalize(P - cameraPosition), r = reflect(v, n); r.z = abs(r.z); float f = .10 + .9*pow(1. - max(dot(n,-v),0.), 4.);
    vec3 c = skyLight(r, 2.) + sunCol() * S * pow(max(dot(r, sun),0.), 220.) * 3.; gl_FragColor = vec4(tone(air(c, P)), clamp(f, .16, .85)); }`,
  water: `void main(){ vec3 v = P - cameraPosition; float L = length(v); v /= L; vec2 q = P.xy; float k = 1. / (1. + L*.0016);
    float a = vn(q*.10 + time*.12) + .5*vn(q*.31 - time*.2), ax = vn((q+vec2(1.5,0))*.10 + time*.12) + .5*vn((q+vec2(1.5,0))*.31 - time*.2), ay = vn((q+vec2(0,1.5))*.10 + time*.12) + .5*vn((q+vec2(0,1.5))*.31 - time*.2);
    vec3 n = normalize(vec3((a-ax)*.075*k, (a-ay)*.075*k, 1.)), r = reflect(v, n); r.z = abs(r.z) + .002;
    float f = .03 + .97*pow(1. - max(dot(n,-v),0.), 5.), az = atan(r.y, r.x), h = .05 + .20*pow(vn(vec2(az*7.+3., 1.)), 1.5) + .05*vn(vec2(az*31., 2.));
    vec3 hill = mix(vec3(.13,.12,.10), vec3(.020,.024,.032), night), s = mix(hill, skyLight(r, 1.5), smoothstep(h-.015, h+.015, r.z));
#ifdef ARM
    s = mix(vec3(.05,.085,.09), vec3(.60,.46,.30)*mix(.7, 1., night), smoothstep(.42,.75, vn(vec2(az*9., r.z*5.)))*.8);
#endif
   
    vec3 c = C*(ambient(vec3(0,0,1)) + sunCol()*S*.25) + s*f + sunCol()*S*pow(max(dot(r,sun),0.), 420.)*2.; gl_FragColor = vec4(tone(air(c, P)), 1.); }`,
  fall: `uniform float gate; void main(){ float t = time, speed = 9.;
    float a = vn(vec2(F.x*1.5, F.y*.07 - t*speed*.07))*.55 + vn(vec2(F.x*3.9+7., F.y*.17 - t*speed*.17))*.30 + vn(vec2(F.x*.33, F.y*.05 - t*speed*.05))*.30;
    float on = mix(1., smoothstep(0., 12., flow*100. - F.y), gate), w = smoothstep(.30, .82, a);
    vec3 n = nrm(), c = vec3(.86,.93,.96) * (ambient(vec3(0,0,1)) + sunCol()*S*(.35 + .4*abs(dot(n,sun)))) + vec3(.40,.24,.11)*night*(1.-gate);
    gl_FragColor = vec4(tone(air(c, P)), (.16 + .80*w) * on); }`,
  foam: `void main(){ float e = 1. - pow(abs(F.x), 2.2), o = pow(1. - F.y, 1.5), b = e*o, n = fbm(P.xy*.11 - normalize(P.xy)*time*.5)*.7 + vn(P.xy*.5)*.3;
    float a = clamp((n + b*.62 - .72)*3.2, 0., 1.) * min(b*6., 1.) * smoothstep(.6, 1., flow); gl_FragColor = vec4(tone(air(vec3(.84,.89,.91)*(ambient(vec3(0,0,1)) + sunCol()*S*.35), P)), a); }`,
  glow: `void main(){ gl_FragColor = vec4(tone(air(C * mix(1.5, 3.2, night), P)), 1.); }`,
};
const U = { time: { value: 0 }, night: { value: 0 }, flow: { value: 1 }, sun: { value: new THREE.Vector3(...[Math.cos, Math.sin].map(f => f(Math.PI / 3) * Math.cos(.2269)), Math.sin(.2269)) }, sky: { value: null }, dusk: { value: null } };
const see = new Set(['glass', 'fall', 'foam']);
const indoor = new Set(['Terraces', 'Moss', 'Lattice', 'Columns', 'Walkways', 'Pit', 'Deck', 'Handrail', 'Roof shell']), arm = new Set(['Arm floor', 'Arm stone', 'Arm streams', 'Arm moss', 'Arm benches', 'Floors']);
const material = (kind, flat, gate = 0, tags = []) => new THREE.ShaderMaterial({ uniforms: { ...U, gate: { value: gate } }, defines: Object.fromEntries([flat && 'FLAT', ...tags].filter(Boolean).map(k => [k, 1])), vertexShader: VERT, fragmentShader: HEAD + FRAG[kind],
  side: THREE.DoubleSide, transparent: see.has(kind), depthWrite: !see.has(kind) });

/* ---------- Scene ---------- */
const views = [   // name, camera, target, vertical field of view
  ['Plateau', [2420, -980, 430], [0, 40, 10], 40], ['Sunrise gap', [-1120, -2380, 210], [-40, 0, 60], 37], ['Halo', [-265, -330, 262], [10, 20, 120], 46],
  ['Gates', [-318, -560, 24], [-130, -330, 20], 46], ['Lake', [372, -196, 1], [70, -24, 74], 58], ['Hall', [-47, -101, 7.5], [0, 0, 15], 62],
  ['Garden arm', [301.6, -283.6, 3.1], [221, -245, 6.5], 62],
  ['Waterfalls', [1790, -760, -30], [1480, -560, -28], 44], ['Runway', [-1180, -1105, 47], [-560, -1405, 24], 46],
];
const route = [[2420, -980, 430, 0, 40, 10], [1960, -1010, 60, 1400, -300, -10], [1500, -1330, 10, 700, -1300, -20], [420, -2050, 120, 0, -200, 20], [-1000, -2250, 220, -40, 0, 60], [-1160, -1190, 90, -300, -200, 40],
  [-430, -640, 40, -100, -200, 30], [60, -520, 30, 40, 0, 90], [300, -170, 60, 0, 0, 120], [250, 210, 190, 0, 0, 140], [-160, 330, 270, 0, 0, 130], [-420, -200, 300, 0, 0, 90], [0, -1100, 520, 0, 0, 20], [1500, -1500, 520, 0, 0, 0]];
const names = [['Ring runway', 1290, -765, 45], ['Halo', 0, 0, 222], ['Water veil', 42, -30, 130], ['Lake promenade', 860, -380, 0], ['Water terraces', 1050, -300, 14], ['Spillways', 1470, -650, 0], ['Solar roof', -150, -270, 48], ['Maglev viaduct', -900, -2100, 0], ['Gates', -330, -440, 12]];

let renderer;
try { renderer = new THREE.WebGLRenderer({ canvas: $('view'), antialias: true, powerPreference: 'high-performance' }); }
catch { $('load').querySelector('span').textContent = 'This browser cannot show 3D. The renders are below.'; $('panel').hidden = true; }

if (renderer) {
  renderer.outputColorSpace = THREE.LinearSRGBColorSpace;      // shaders do their own tone mapping
  const small = Math.min(screen.width, screen.height) < 600;
  renderer.setPixelRatio(Math.min(devicePixelRatio, small ? 1.6 : 2));
  const scene = new THREE.Scene(), cam = new THREE.PerspectiveCamera(40, 1, 2, 24000), stage = $('stage'), cv = $('view');
  cam.up.set(0, 0, 1); cam.position.set(...views[0][1]);
  const ctl = new OrbitControls(cam, cv); ctl.target.set(...views[0][2]); ctl.enableDamping = !calm; ctl.dampingFactor = .06; ctl.maxDistance = 5200; ctl.minDistance = 6; ctl.maxPolarAngle = Math.PI * .56; ctl.enablePan = !small;
  cv.style.touchAction = 'pan-y'; ctl.enableZoom = false;        // the wheel scrolls the page until the model is clicked
  cv.addEventListener('pointerdown', () => { ctl.enableZoom = true; stopTour(); fly = null; mark(-1); });
  cv.addEventListener('pointerleave', e => { if (e.pointerType === 'mouse') ctl.enableZoom = false; });
  let fov = 40, fly = null, tour = null, dirty = true;
  const size = () => { const w = stage.clientWidth, h = stage.clientHeight; renderer.setSize(w, h, false); cam.aspect = w / h; lens(); };
  const lens = () => { const a = cam.aspect; cam.fov = a >= 1.5 ? fov : Math.min(78, 2 * Math.atan(Math.tan(fov * Math.PI / 360) * Math.min(1.5 / a, 1.9)) * 180 / Math.PI); cam.updateProjectionMatrix(); };
  const sizer = new ResizeObserver(size); sizer.observe(stage); size();

  const smooth = t => t * t * (3 - 2 * t);
  function go(i) { stopTour(); mark(i); const [, p, q, f] = views[i];
    const a = { p: cam.position.clone(), q: ctl.target.clone(), f: fov, t: 0 }, b = { p: new THREE.Vector3(...p), q: new THREE.Vector3(...q), f };
    if (calm) { cam.position.copy(b.p); ctl.target.copy(b.q); fov = f; lens(); return; }
    const near = a.p.distanceTo(b.p); fly = { a, b, T: Math.min(4.5, 1.6 + near / 900), lift: near > 300 ? near * .16 + (i === 5 || i === 6 || inside() ? 160 : 0) : 0 }; }
  const inside = () => Math.hypot(cam.position.x, cam.position.y) < 225 && cam.position.z < 30;
  const mark = i => [...$('places').children].forEach((b, k) => b.setAttribute('aria-current', k === i));
  $('places').innerHTML = views.map(v => `<button>${v[0]}</button>`).join('');
  [...$('places').children].forEach((b, i) => { b.onclick = () => go(i); }); mark(0);
  const path = new THREE.CatmullRomCurve3(route.map(r => new THREE.Vector3(...r.slice(0, 3))), true, 'centripetal'), look = new THREE.CatmullRomCurve3(route.map(r => new THREE.Vector3(...r.slice(3))), true, 'centripetal');
  function stopTour() { tour = null; $('tour').setAttribute('aria-pressed', false); $('tour').textContent = 'Take the tour'; }
  $('tour').onclick = () => { if (tour) return stopTour(); fly = null; mark(-1); fov = 44; lens(); tour = { t: 0, p: cam.position.clone(), q: ctl.target.clone() }; $('tour').setAttribute('aria-pressed', true); $('tour').textContent = 'Stop the tour'; };
  let flowTo = 1; $('falls').onclick = () => { flowTo = 1 - flowTo; $('falls').setAttribute('aria-pressed', !!flowTo); $('falls').textContent = flowTo ? 'Dam falls on' : 'Dam falls off'; };
  $('hour').oninput = e => { U.night.value = smooth(+e.target.value); };
  const tags = names.map(([t]) => { const b = document.createElement('b'); b.textContent = t; b.style.display = 'none'; $('labels').append(b); return b; }); let showNames = false;
  $('names').onclick = () => { showNames = !showNames; $('names').setAttribute('aria-pressed', showNames); tags.forEach(b => b.style.display = 'none'); };

  /* loading */
  const progress = p => $('load').querySelector('i').style.setProperty('--p', p + '%');
  const tex = (url, o = {}) => new THREE.TextureLoader().loadAsync(url).then(t => Object.assign(t, { wrapS: THREE.RepeatWrapping, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter, anisotropy: 4 }, o));
  async function load() {
    const [info, sky, dusk, leaf, folk] = await Promise.all([fetch('scene.json').then(r => { if (!r.ok) throw Error('scene.json ' + r.status); return r.json(); }), tex('sky.jpg'), tex('dusk.jpg'), tex('trees.webp', { wrapS: THREE.ClampToEdgeWrapping }), tex('people.webp', { wrapS: THREE.ClampToEdgeWrapping })]);
    U.sky.value = sky; U.dusk.value = dusk;
    const r = await fetch(info.file || 'scene.bin'); if (!r.ok) throw Error('model ' + r.status);
    const parts = [], rd = r.body.getReader(); let got = 0;
    for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); got += value.length; progress(Math.min(98, got / info.packed * 98)); }
    let blob = new Blob(parts); if (info.file) blob = new Blob([unpack(new Uint8Array(await blob.arrayBuffer()))]);
    const head = new Uint8Array(await blob.slice(0, 2).arrayBuffer());
    const buf = head[0] === 31 && head[1] === 139 ? await new Response(blob.stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer() : await blob.arrayBuffer();
    build(info, buf, leaf, folk); progress(100); document.getElementById('stage').classList.add('ready');
  }
  function unpack(t) {                                                // base64 inside a JSON string, to bytes
    const n = t.length - 2, key = new Uint8Array(128), out = new Uint8Array(n / 4 * 3 - (t[n] === 61) - (t[n - 1] === 61));
    [...'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/'].forEach((c, i) => { key[c.charCodeAt(0)] = i; });
    for (let i = 1, o = 0; i <= n; i += 4) { const v = key[t[i]] << 18 | key[t[i + 1]] << 12 | key[t[i + 2]] << 6 | key[t[i + 3]]; out[o++] = v >> 16; out[o++] = v >> 8; out[o++] = v; }
    return out;
  }
  const models = {}, planes = [];
  function build(info, buf, leaf, folk) {
    const mats = {}, dome = new THREE.Mesh(new THREE.SphereGeometry(15000, 48, 32), new THREE.ShaderMaterial({ uniforms: U, side: THREE.BackSide, depthWrite: false,
      vertexShader: 'varying vec3 D; void main(){ D = position; vec4 p = projectionMatrix * viewMatrix * vec4(position + cameraPosition, 1.); gl_Position = p.xyww; }',
      fragmentShader: COMMON + 'varying vec3 D; void main(){ vec3 d = normalize(D), c = rawSky(d, 0.); float h = smoothstep(.10, -.01, d.z); gl_FragColor = vec4(mix(c, tone(mistCol(d)), h*.8), 1.); }' }));
    dome.frustumCulled = false; dome.renderOrder = -10; scene.add(dome);
    for (const m of info.meshes) {
      const g = new THREE.BufferGeometry(), q = new Uint16Array(buf, m.pos, m.nv * 3), p = new Float32Array(m.nv * 3);
      for (let i = 0; i < q.length; i++) p[i] = m.lo[i % 3] + q[i] * m.s[i % 3];
      g.setAttribute('position', new THREE.BufferAttribute(p, 3)); g.setAttribute('tint', new THREE.BufferAttribute(new Uint8Array(buf, m.col, m.nv * 4), 4, true));
      g.setIndex(new THREE.BufferAttribute(new Uint32Array(buf, m.idx, m.nf * 3), 1));
      if (m.uv !== undefined) g.setAttribute('flowUV', new THREE.BufferAttribute(new Float32Array(buf, m.uv, m.nv * 2), 2));
      if (!m.flat) g.computeVertexNormals();
      const model = m.name.startsWith('model '), gate = m.name === 'Dam falls' ? 1 : 0, tags = [(indoor.has(m.name) || arm.has(m.name)) && 'INDOOR', arm.has(m.name) && 'ARM', m.name === 'Terraces' && 'WALLS', m.name === 'Roof shell' && 'SHELL', m.name === 'Dam' && 'ARCADE'].filter(Boolean), key = m.mat + m.flat + gate + model + tags;
      mats[key] ||= material(m.mat, m.flat || model, gate, tags);
      if (model) { models[m.name.slice(6)] = [g, mats[key]]; continue; }
      const o = new THREE.Mesh(g, mats[key]); o.matrixAutoUpdate = false; o.renderOrder = { foam: 1, glass: 3, fall: 4 }[m.mat] || 0; scene.add(o);
    }
    info.aircraft.forEach(([name, x, y, z, h, roll, pitch], i) => {
      const o = new THREE.Mesh(...models[name]); o.position.set(x, y, z); o.rotation.set(roll, -pitch, h, 'ZYX'); scene.add(o);
      const k = info.aircraft.length - i; if (k <= 4 || (k > 6 && k <= 10)) planes.push({ o, r: Math.hypot(x, y), a: Math.atan2(y, x), v: k <= 4 ? 68 : 9 });
    });
    trees(info.trees, buf, leaf); people(info.people, buf, folk); lamps(info.lamps, buf); mist();
  }
  function trees(t, buf, leaf) {
    const n = Math.round(t.n * (small ? .55 : 1)), g = new THREE.InstancedBufferGeometry(), v = [], u = [], ix = [];
    const quad = (f, uv) => { const b = v.length / 3; for (const [a, c] of [[-1, 0], [1, 0], [1, 1], [-1, 1]]) { v.push(...f(a, c)); u.push(...uv(a, c)); } ix.push(b, b + 1, b + 2, b, b + 2, b + 3); };
    quad((a, c) => [a * 10, 0, c * 20], (a, c) => [a * .5 + .5, .5 + c * .5, 0]); quad((a, c) => [0, a * 10, c * 20], (a, c) => [a * .5 + .5, .5 + c * .5, 0]); quad((a, c) => [a * 9, c * 18 - 9, 10.5], (a, c) => [a * .45 + .5, c * .45, 1]);
    g.setAttribute('position', new THREE.Float32BufferAttribute(v, 3)); g.setAttribute('uw', new THREE.Float32BufferAttribute(u, 3)); g.setIndex(ix); g.instanceCount = n;
    g.setAttribute('at', new THREE.InstancedBufferAttribute(new Float32Array(buf, t.at, t.n * 4), 4)); g.setAttribute('tag', new THREE.InstancedBufferAttribute(new Uint8Array(buf, t.tag, t.n * 4), 4));
    const m = new THREE.ShaderMaterial({ uniforms: { ...U, leaf: { value: leaf } }, side: THREE.DoubleSide,
      vertexShader: `attribute vec4 at, tag; attribute vec3 uw; varying vec3 P; varying vec2 Q; varying float S, T, H, I;
        void main(){ I = tag.z/255.; float a = fract(at.x*.137 + at.y*.311)*6.283, c = cos(a), s = sin(a); vec3 p = position*at.w; p.xy = mat2(c,s,-s,c)*p.xy; P = p + at.xyz; vec3 v = normalize(cameraPosition - at.xyz);
          T = uw.z > .5 ? smoothstep(.25, .5, abs(v.z)) : 1.; H = position.z/20.; Q = vec2((uw.x + tag.x)/4., uw.y); S = tag.y/255.; gl_Position = projectionMatrix*viewMatrix*vec4(P,1.); }`,
      fragmentShader: COMMON + `uniform sampler2D leaf; varying vec3 P; varying vec2 Q; varying float S, T, H, I;
        void main(){ vec4 t = texture2D(leaf, Q); if (t.a*T < .32) discard; vec3 c = t.rgb*t.rgb*mix(vec3(1.15), vec3(.80,.62,.55), smoothstep(150., 120., length(P.xy))*step(P.z, 60.)); gl_FragColor = vec4(tone(air(c*mix(ambient(vec3(0,0,1))*(.45+.7*H) + sunCol()*S*(.25+.55*H), vec3(1.0,.74,.48)*(1.05-.75*H) + skyLight(vec3(0,0,1),6.)*.5*H, I), P)), 1.); }` });
    const o = new THREE.Mesh(g, m); o.frustumCulled = false; scene.add(o);
  }
  function people(t, buf, folk) {                                  // billboards that turn about the vertical to face the viewer
    const g = new THREE.InstancedBufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute([-.5, 0, 0, .5, 0, 0, .5, 0, 2, -.5, 0, 2], 3)); g.setIndex([0, 1, 2, 0, 2, 3]); g.instanceCount = t.n;
    g.setAttribute('at', new THREE.InstancedBufferAttribute(new Float32Array(buf, t.at, t.n * 4), 4)); g.setAttribute('tag', new THREE.InstancedBufferAttribute(new Uint8Array(buf, t.tag, t.n * 4), 4));
    const o = new THREE.Mesh(g, new THREE.ShaderMaterial({ uniforms: { ...U, folk: { value: folk } }, side: THREE.DoubleSide,
      vertexShader: `attribute vec4 at, tag; varying vec3 P; varying vec2 Q; varying float S, I; void main(){ I = tag.z/255.; vec2 d = normalize(cameraPosition.xy - at.xy + .001); vec3 p = vec3(vec2(-d.y, d.x)*position.x, position.z)*at.w; P = p + at.xyz;
        Q = vec2((tag.x + .5 + position.x)/14., position.z/2.); S = tag.y/255.; gl_Position = projectionMatrix*viewMatrix*vec4(P, 1.); }`,
      fragmentShader: COMMON + `uniform sampler2D folk; varying vec3 P; varying vec2 Q; varying float S, I; void main(){ vec4 t = texture2D(folk, Q); if (t.a < .4) discard; float room = max(smoothstep(236., 226., length(P.xy)), I) * step(P.z, 60.);
        vec3 l = mix(ambient(vec3(0,0,1)) + sunCol()*S*.35, vec3(.85,.62,.42), room); gl_FragColor = vec4(tone(air(t.rgb*t.rgb*l*1.2, P)), 1.); }` }));
    o.frustumCulled = false; scene.add(o);
  }
  function lamps(list, buf) {
    list.forEach((l, i) => { const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(buf, l.at, l.n * 3), 3));
      const o = new THREE.Points(g, new THREE.ShaderMaterial({ uniforms: { ...U, c: { value: new THREE.Vector3(...l.col) }, z: { value: l.size }, day: { value: i ? .18 : .7 }, hp: PX }, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
        vertexShader: 'uniform float z, hp; varying float K; void main(){ vec4 p = viewMatrix*vec4(position,1.); float s = z*hp/-p.z; K = min(s/2.5, 1.); gl_PointSize = clamp(s, 2.5, 64.); gl_Position = projectionMatrix*p; }',
        fragmentShader: COMMON + 'uniform vec3 c; uniform float day; varying float K; void main(){ float r = length(gl_PointCoord-.5)*2., a = exp(-r*r*7.) - .001; gl_FragColor = vec4(c*a*K*mix(day, 1.15, night), 1.); }' }));
      o.frustumCulled = false; o.renderOrder = 6; scene.add(o); });
  }
  const PX = { value: 800 };
  function mist() {
    const m = new THREE.ShaderMaterial({ uniforms: U, transparent: true, depthWrite: false, side: THREE.DoubleSide, vertexShader: 'varying vec3 P; void main(){ vec4 w = modelMatrix*vec4(position,1.); P = w.xyz; gl_Position = projectionMatrix*viewMatrix*w; }',
      fragmentShader: COMMON + `varying vec3 P; void main(){ float r = length(P.xy), k = P.z*.013, n = fbm(P.xy*.0016 + vec2(k, time*.0035)), d = vn(P.xy*.011 + vec2(time*.02, k*3.)); vec3 v = normalize(P - cameraPosition);
        float a = smoothstep(.40, .74, n + .22*(d-.5) - (P.z+70.)*.0042) * smoothstep(1660., 1980., r) * smoothstep(9000., 5000., r) * smoothstep(8., 90., distance(P, cameraPosition));
        gl_FragColor = vec4(tone(mistCol(v)*(.92 + .25*d)), a*.62); }` });
    for (const z of [-80, -64, -48, -32, -14]) { const o = new THREE.Mesh(new THREE.RingGeometry(1640, 9000, 96, 1), m); o.position.z = z; o.renderOrder = 5; scene.add(o); }
  }

  /* frame loop, paused when off screen */
  let on = true, last = 0; const V = new THREE.Vector3(); const seen = new IntersectionObserver(e => { on = e[0].isIntersecting; }); seen.observe(stage);
  function step(now) {
    requestAnimationFrame(step); const dt = Math.min(.05, (now - last) / 1000 || 0); last = now; if (!on || document.hidden) return;
    U.time.value += calm ? 0 : dt; U.flow.value += (flowTo - U.flow.value) * Math.min(1, dt * 1.1);
    for (const p of planes) { if (calm) break; p.a += p.v / p.r * dt; p.o.position.x = p.r * Math.cos(p.a); p.o.position.y = p.r * Math.sin(p.a); p.o.rotation.z = p.a + Math.PI / 2; }
    if (fly) { fly.a.t += dt / fly.T; const t = Math.min(fly.a.t, 1), e = smooth(t); cam.position.lerpVectors(fly.a.p, fly.b.p, e); cam.position.z += Math.sin(Math.PI * e) * fly.lift; ctl.target.lerpVectors(fly.a.q, fly.b.q, e); fov = fly.a.f + (fly.b.f - fly.a.f) * e; lens(); if (t >= 1) fly = null; }
    else if (tour) { tour.t += dt / 95; const e = smooth(Math.min(tour.t * 95 / 3, 1)); path.getPointAt(tour.t % 1, V); cam.position.lerpVectors(tour.p, V, e); look.getPoint(path.getUtoTmapping(tour.t % 1), V); ctl.target.lerpVectors(tour.q, V, e); }
    ctl.update();
    const p = cam.position, r = Math.hypot(p.x, p.y), floor = r < 40 ? -16 : r < 240 ? 2 : r < 1575 ? (r > 1400 ? 19 : -3.5) : -86; if (p.z < floor && !fly) p.z = floor;
    cam.near = p.z > 120 ? 8 : inside() ? .4 : 1.6; cam.updateProjectionMatrix(); PX.value = renderer.domElement.height / (2 * Math.tan(cam.fov * Math.PI / 360));
    renderer.render(scene, cam);
    if (showNames) { const put = []; names.forEach(([t, x, y, z], i) => { V.set(x, y, z).project(cam); let ok = V.z < 1 && Math.abs(V.x) < .92 && Math.abs(V.y) < .8;
      const sx = (V.x * .5 + .5) * stage.clientWidth, sy = (.5 - V.y * .5) * stage.clientHeight, w = t.length * 4.6 + 12;      // half width
      if (ok && put.some(o => Math.abs(o[0] - sx) < o[2] + w && Math.abs(o[1] - sy) < 32)) ok = false;                         // earlier names win
      if (ok) { put.push([sx, sy, w]); tags[i].style.transform = `translate(${sx}px,${sy}px) translate(-50%,calc(-100% - 22px))`; } tags[i].style.display = ok ? '' : 'none'; }); }
  }
  load().then(() => requestAnimationFrame(step)).catch(e => { console.error(e); $('load').querySelector('span').textContent = 'The model did not load. Reload the page to try again.'; });
  window.cloudwater = { go, cam, ctl, U, renderer, tourAt: t => { stopTour(); fly = null; fov = 44; lens(); path.getPointAt(t, cam.position); look.getPoint(path.getUtoTmapping(t), ctl.target); } };
}
