// Ночной режим: горящие окна, фонари, заградительные огни. Всё в шейдерах существующих материалов
// и двух облаках точек — ни второй версии домов, ни источников света three.js (их цена растёт с числом).
//
// Окна. У процедурных фасадов маска стёкол лежит в альфа-канале текстуры (tools/textures.py), окно —
// ячейка текстуры (пролёт x этаж): номер ячейки из UV + номер здания (_bid) + сторона стены дают хеш,
// окно горит, если хеш меньше доли горящих окон для этого часа. Доля убывает — гаснут отдельные окна.
// У моделей (стекло ориентиров, хрущёвка) окно — клетка сетки ~2.6 x 3 м по поверхности стены.
// Фонари: светящиеся точки + пятна света на земле (текстура, нарисованная один раз при загрузке).
import * as THREE from 'three';

const U = {
  uNight: { value: 0 },        // 0 день ... 1 ночь (окна)
  uLamp: { value: 0 },         // фонари включены
  uWinI: { value: 1.3 },       // яркость окна
};
// доля горящих окон по часам (оценка, не статистика): жильё — постепенно с вечера до 15 % к 22 ч,
// к 3 ч ночи ~4 %; офисы днём ~20 %, ночью ~3 %
const CURVES = {
  res: [[0, .12], [1, .09], [3, .04], [5, .04], [6, .08], [7.5, .08], [9, .03], [16, .03], [18, .05], [20, .09], [22, .15], [23, .14], [24, .12]],
  office: [[0, .03], [6, .03], [8, .2], [18, .2], [20, .1], [22, .05], [24, .03]],
  shop: [[0, .08], [7, .1], [9, .45], [21, .45], [22.5, .15], [24, .08]],
  stair: [[0, .4], [24, .4]],
};
const FRAC = Object.fromEntries(Object.keys(CURVES).map((k) => [k, { value: 0.15 }]));
const curve = (pts, h) => {
  for (let i = 1; i < pts.length; i++) if (h <= pts[i][0]) {
    const [a, va] = pts[i - 1], [b, vb] = pts[i];
    return va + (vb - va) * (h - a) / (b - a);
  }
  return pts[pts.length - 1][1];
};

const HASH = /* glsl */`
uniform float uNight; uniform float uWinI; uniform float uWinFrac;
float nHash(vec3 p) { p = fract(p * vec3(.1031, .1030, .0973)); p += dot(p, p.yxz + 33.33); return fract((p.x + p.y) * p.z); }
// свет окна в ячейке cell (cf — непрерывная координата ячеек: издалека ячейка меньше пикселя,
// и вместо мерцающего выбора берётся средняя доля горящих)
vec3 nWindow(vec2 cf, float seed, float frac) {
  vec2 cell = floor(cf);
  float h = nHash(vec3(cell, seed));
  float h2 = nHash(vec3(cell.yx + 17.0, seed * 0.37 + 5.0));
  float on = step(h, frac);
  float fw = max(fwidth(cf.x), fwidth(cf.y));
  on = mix(on, frac, smoothstep(0.35, 1.2, fw));
  vec3 c = h2 < 0.62 ? vec3(1.0, 0.52, 0.20) : (h2 < 0.88 ? vec3(1.0, 0.72, 0.42) : vec3(0.62, 0.74, 1.0));
  return c * on * (0.6 + 0.8 * fract(h2 * 7.31));
}
`;

// сетка окон по поверхности стены для моделей без ячеек в UV (объектные координаты, до instanceMatrix)
const WORLD_VERT = /* glsl */`
{
  vec3 wn = normal, wp = position;
  float seed = uWinSeed;
#ifdef USE_INSTANCING
  seed += mod(floor(abs(instanceMatrix[3].x * 3.1 + instanceMatrix[3].z * 1.7)), 4099.0) * 64.0;
#endif
  if (abs(wn.y) < 0.75) {
    vec2 t = normalize(vec2(-wn.z, wn.x) + 1e-6);
    vWinCell = vec3(dot(wp.xz, t) / uWinStep.x, wp.y / uWinStep.y, seed + floor(dot(wp.xz, normalize(wn.xz + 1e-6)) * 0.5 + 0.5));
  } else vWinCell = vec3(wp.x / uWinStep.x, wp.z / uWinStep.x, seed + floor(wp.y * 0.3));
}
`;

function patch(mat, key, fn) {
  if (mat.userData.night) return;
  mat.userData.night = key;
  mat.customProgramCacheKey = () => 'night-' + key;
  mat.onBeforeCompile = (sh) => { Object.assign(sh.uniforms, U); fn(sh); };
  mat.needsUpdate = true;
}

// процедурный фасад: окно = ячейка текстуры, маска стекла — альфа карты
export function windowsUV(mat, win) {
  if (win.world) return windowsWorld(mat, win.kind, [2.6, 2.8]);
  const cells = new THREE.Vector2(...win.cells);
  patch(mat, 'uv', (sh) => {
    sh.uniforms.uCells = { value: cells };
    sh.uniforms.uWinFrac = FRAC[win.kind] || FRAC.res;
    sh.vertexShader = sh.vertexShader
      .replace('#include <common>', '#include <common>\nattribute float _bid;\nvarying float vWinSeed;')
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nvWinSeed = _bid * 1.618 + dot(floor(normal * 2.0 + 0.5), vec3(17.0, 31.0, 57.0));');
    sh.fragmentShader = sh.fragmentShader
      .replace('#include <common>', '#include <common>\nuniform vec2 uCells;\nvarying float vWinSeed;' + HASH)
      .replace('#include <emissivemap_fragment>', `#include <emissivemap_fragment>
#ifdef USE_MAP
  if (uNight > 0.0) {
    float glass = clamp((0.96 - sampledDiffuseColor.a) * 2.4, 0.0, 1.0);
    totalEmissiveRadiance += uNight * uWinI * glass * nWindow(vMapUv * uCells, vWinSeed, uWinFrac);
  }
#endif`);
  });
}

// стекло моделей: весь материал — окна, сетка по стене
let seedN = 1;
export function windowsWorld(mat, kind = 'res', step = [2.6, 3.0]) {
  const seed = (seedN++ * 97) % 1009;
  patch(mat, 'world', (sh) => {
    sh.uniforms.uWinFrac = FRAC[kind] || FRAC.res;
    sh.uniforms.uWinStep = { value: new THREE.Vector2(...step) };
    sh.uniforms.uWinSeed = { value: seed };
    sh.vertexShader = sh.vertexShader
      .replace('#include <common>', '#include <common>\nuniform vec2 uWinStep; uniform float uWinSeed;\nvarying vec3 vWinCell;')
      .replace('#include <begin_vertex>', '#include <begin_vertex>\n' + WORLD_VERT);
    sh.fragmentShader = sh.fragmentShader
      .replace('#include <common>', '#include <common>\nvarying vec3 vWinCell;' + HASH)
      .replace('#include <emissivemap_fragment>', `#include <emissivemap_fragment>
  if (uNight > 0.0) totalEmissiveRadiance += uNight * uWinI * nWindow(vWinCell.xy, floor(vWinCell.z + 0.5), uWinFrac);`);
  });
}

// хрущёвка: окна — плитки атласа (прямоугольники UV из scene.json), светлые рамы и шторы не светятся
// opts.lum — не светить светлые пиксели плитки (рамы, шторы); opts.kind — кривая доли; opts.step — сетка окон, м;
// opts.attr — номер окна берётся из атрибута вершин _winseed (генератор модели пишет его на каждую клетку фасада:
// окно горит целиком, без сетки, которая может разрезать его пополам)
export function windowsAtlas(mat, rects, { kind = 'res', lum = true, step = [1.5, 2.8], attr = false } = {}) {
  const n = rects.length;
  const R = rects.map((r) => new THREE.Vector4(r[0], r[1], r[2], r[3]));
  const stair = rects.find((r) => r[4]) || [0, 0, 0, 0];
  patch(mat, 'atlas' + n + (lum ? 'L' : '') + (attr ? 'A' : ''), (sh) => {
    sh.uniforms.uWinFrac = FRAC[kind] || FRAC.res;
    sh.uniforms.uStairFrac = FRAC.stair;
    sh.uniforms.uRects = { value: R };
    sh.uniforms.uStair = { value: new THREE.Vector4(stair[0], stair[1], stair[2], stair[3]) };
    sh.uniforms.uWinStep = { value: new THREE.Vector2(...step) };
    sh.uniforms.uWinSeed = { value: (seedN++ * 97) % 1009 };
    sh.vertexShader = sh.vertexShader
      .replace('#include <common>', '#include <common>\nuniform vec2 uWinStep; uniform float uWinSeed;\nvarying vec3 vWinCell;' +
        (attr ? '\nattribute float _winseed;' : ''))
      .replace('#include <begin_vertex>', '#include <begin_vertex>\n' +
        (attr ? 'vWinCell = vec3(mod(_winseed, 251.0) + 0.5, floor(_winseed / 251.0) + 0.5, uWinSeed);' : WORLD_VERT));
    sh.fragmentShader = sh.fragmentShader
      .replace('#include <common>', `#include <common>\nvarying vec3 vWinCell;\nuniform vec4 uRects[${n}]; uniform vec4 uStair; uniform float uStairFrac;` + HASH)
      .replace('#include <emissivemap_fragment>', `#include <emissivemap_fragment>
#ifdef USE_MAP
  if (uNight > 0.0) {
    float inWin = 0.0;
    for (int i = 0; i < ${n}; i++) { vec4 r = uRects[i]; if (all(greaterThanEqual(vMapUv, r.xy)) && all(lessThan(vMapUv, r.zw))) inWin = 1.0; }
    bool st = all(greaterThanEqual(vMapUv, uStair.xy)) && all(lessThan(vMapUv, uStair.zw));
    float glass = inWin${lum ? ' * (1.0 - smoothstep(0.5, 0.75, dot(sampledDiffuseColor.rgb, vec3(0.3, 0.59, 0.11))))' : ''};
    totalEmissiveRadiance += uNight * uWinI * glass * nWindow(vWinCell.xy, floor(vWinCell.z + 0.5), st ? uStairFrac : uWinFrac);
  }
#endif`);
  });
}

// архитектурная подсветка (материал led модели): днём обычный металл, с закатом светится цветом col
export function led(mat, col = [0.25, 0.85, 1.0]) {
  const c = new THREE.Color(...col);
  patch(mat, 'led', (sh) => {
    sh.uniforms.uLedCol = { value: c };
    sh.fragmentShader = sh.fragmentShader
      .replace('#include <common>', '#include <common>\nuniform vec3 uLedCol; uniform float uLamp;')
      .replace('#include <emissivemap_fragment>', '#include <emissivemap_fragment>\n  totalEmissiveRadiance += uLamp * 1.1 * uLedCol;');
  });
}

// ---------------------------------------------------------------- фонари
const LAMP_RES = 2.5, LAMP_R = 15;   // м на пиксель карты света; радиус пятна под фонарём
const lampU = { uLampTex: { value: null }, uLampBox: { value: new THREE.Vector4() }, uLampCol: { value: new THREE.Color(1.0, 0.72, 0.42) } };

// карта пятен света: рисуется один раз на canvas (аддитивно), в шейдере земли — одна выборка
export function buildLampMap(lamps, boundary) {
  let x0 = Infinity, z0 = Infinity, x1 = -Infinity, z1 = -Infinity;
  for (const [x, y] of boundary) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); z0 = Math.min(z0, -y); z1 = Math.max(z1, -y); }
  x0 -= 50; z0 -= 50; x1 += 50; z1 += 50;
  const W = Math.ceil((x1 - x0) / LAMP_RES), H = Math.ceil((z1 - z0) / LAMP_RES);
  const c = document.createElement('canvas'); c.width = W; c.height = H;
  const ctx = c.getContext('2d');
  ctx.fillStyle = '#000'; ctx.fillRect(0, 0, W, H);
  ctx.globalCompositeOperation = 'lighter';
  const r = LAMP_R / LAMP_RES;
  for (const [x, , z] of lamps) {
    const px = (x - x0) / LAMP_RES, py = (z - z0) / LAMP_RES;
    const g = ctx.createRadialGradient(px, py, 0, px, py, r);
    g.addColorStop(0, 'rgba(255,255,255,0.75)'); g.addColorStop(0.35, 'rgba(255,255,255,0.4)');
    g.addColorStop(0.7, 'rgba(255,255,255,0.1)'); g.addColorStop(1, 'rgba(255,255,255,0)');
    ctx.fillStyle = g; ctx.fillRect(px - r, py - r, 2 * r, 2 * r);
  }
  const t = new THREE.CanvasTexture(c);
  t.flipY = false; t.colorSpace = THREE.NoColorSpace;
  t.minFilter = THREE.LinearMipmapLinearFilter; t.magFilter = THREE.LinearFilter;
  lampU.uLampTex.value = t;
  lampU.uLampBox.value.set(x0, z0, 1 / (x1 - x0), 1 / (z1 - z0));
}

// земля: пятна света фонарей поверх обычного освещения
export function lampPools(mat) {
  if (mat.userData.night) return;
  mat.userData.night = 'ground';
  mat.customProgramCacheKey = () => 'night-ground';
  mat.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, U, lampU);
    sh.vertexShader = sh.vertexShader
      .replace('#include <common>', '#include <common>\nuniform vec4 uLampBox;\nvarying vec2 vLampUv;')
      .replace('#include <project_vertex>', '#include <project_vertex>\n{ vec4 lw = modelMatrix * vec4(transformed, 1.0); vLampUv = (lw.xz - uLampBox.xy) * uLampBox.zw; }');
    sh.fragmentShader = sh.fragmentShader
      .replace('#include <common>', '#include <common>\nuniform sampler2D uLampTex; uniform vec3 uLampCol; uniform float uLamp;\nvarying vec2 vLampUv;')
      .replace('#include <lights_fragment_end>', `#include <lights_fragment_end>
  if (uLamp > 0.0) reflectedLight.directDiffuse += diffuseColor.rgb * uLamp * 1.1 * uLampCol * texture2D(uLampTex, vLampUv).r;`);
  };
  mat.needsUpdate = true;
}

// светящиеся точки: размер в метрах с пределами в пикселях, аддитивно, закрываются зданиями
// minK — яркость самой мелкой (далёкой) точки; gain — яркость ядра
function glowPoints(pts, color, sizeM, minPx, maxPx, onU, minK = 0.35, gain = 1) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pts.flat(), 3));
  const m = new THREE.ShaderMaterial({
    uniforms: { uCol: { value: new THREE.Color(color) }, uSize: { value: sizeM }, uMin: { value: minPx }, uMax: { value: maxPx },
      uScale: { value: 800 }, uOn: onU, uMinK: { value: minK }, uGain: { value: gain } },
    vertexShader: `uniform float uSize, uMin, uMax, uScale, uMinK; varying float vK;
      void main() { vec4 mv = modelViewMatrix * vec4(position, 1.0); gl_Position = projectionMatrix * mv;
        float s = uSize * uScale / max(1.0, -mv.z); gl_PointSize = clamp(s, uMin, uMax); vK = clamp(s / uMin, uMinK, 1.0); }`,
    fragmentShader: `uniform vec3 uCol; uniform float uOn, uGain; varying float vK;
      void main() { vec2 d = gl_PointCoord * 2.0 - 1.0; float r = dot(d, d); if (r > 1.0) discard;
        float a = (exp(-r * 5.0) * 0.55 + exp(-r * 40.0 / uGain)) * vK * uOn * uGain; gl_FragColor = vec4(uCol * a, 1.0); }`,
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, fog: false,
  });
  const p = new THREE.Points(g, m);
  p.frustumCulled = false;
  p.renderOrder = 5;
  return p;
}

export const uniforms = U;
export const root = new THREE.Group();
root.visible = false;

export function buildLamps(lamps) {
  if (lamps?.length) root.add(glowPoints(lamps, '#ffd9a0', 2.2, 1.5, 28, U.uLamp));
}

// заградительные огни: красные, постоянные (условно, не по реестру): на зданиях выше BEACON_H и на extra
// (ЖК «Баку» — огни есть по словам пользователя). Ставятся по настоящей геометрии — вершинам чанков (_bid)
// и моделей: берётся верхний ярус (ниже высшей точки на 5 % высоты, не меньше 2.5 м — чтобы у косых крыш
// попал верх ската) и его крайние точки по четырём диагоналям.
// Так огни не висят в воздухе по контуру OSM, который у отношений и моделей бывает шире самого здания.
const BEACON_H = 60;
export function buildBeacons(roots, buildings, extra = [], homeBid = null) {
  const cand = new Set(buildings.filter((b) => (b.height_m ?? 0) >= BEACON_H).map((b) => b.bid));
  for (const b of extra) cand.add(b);
  const verts = new Map();   // bid -> [x, y, z, ...] в координатах сцены
  const v = new THREE.Vector3();
  for (const r of roots) {
    r.updateMatrixWorld(true);
    r.traverse((o) => {
      if (!o.isMesh || o.isInstancedMesh || !o.visible) return;
      const pos = o.geometry.attributes.position, ab = o.geometry.attributes._bid;
      const fixed = ab ? null : (o.userData.pick === 'home' ? homeBid : o.userData.bid);
      if (!ab && !cand.has(fixed)) return;
      for (let i = 0; i < pos.count; i++) {
        const bid = ab ? Math.round(ab.getX(i)) : fixed;
        if (!cand.has(bid)) continue;
        v.fromBufferAttribute(pos, i).applyMatrix4(o.matrixWorld);
        if (!verts.has(bid)) verts.set(bid, []);
        verts.get(bid).push(v.x, v.y, v.z);
      }
    });
  }
  const groups = [...verts.values()].map((a) => {
    let top = -Infinity, bot = Infinity;
    for (let i = 1; i < a.length; i += 3) { top = Math.max(top, a[i]); bot = Math.min(bot, a[i]); }
    return { a, top, band: Math.max(2.5, 0.05 * (top - bot)) };
  }).sort((p, q) => q.top - p.top);
  const pts = [];
  for (const { a, top, band } of groups) {
    for (const [sx, sz] of [[1, 1], [1, -1], [-1, 1], [-1, -1]]) {
      let best = null, bv = -Infinity;
      for (let i = 0; i < a.length; i += 3) {
        if (a[i + 1] < top - band) continue;
        const k = sx * a[i] + sz * a[i + 2];
        if (k > bv) { bv = k; best = [a[i], a[i + 1] + 0.5, a[i + 2]]; }
      }
      if (best && !pts.some((p) => Math.hypot(p[0] - best[0], p[2] - best[2]) < 6)) pts.push(best);
    }
  }
  if (pts.length) root.add(glowPoints(pts, '#ff2a1a', 6.0, 5.0, 30, { value: 1 }, 1.0, 1.6));
  return pts.length;
}

// проекционный масштаб для размеров точек (px на метр на расстоянии 1 м)
export function resize(camera, renderer) {
  const s = renderer.domElement.height / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)));
  for (const p of root.children) p.material.uniforms.uScale.value = s;
}

const smooth = (x) => { x = Math.min(1, Math.max(0, x)); return x * x * (3 - 2 * x); };
// высота солнца (°) и час -> параметры ночи; возвращает { night, lamp }
export function update(altDeg, hour) {
  const night = smooth((2 - altDeg) / 10);      // окна загораются с +2°, полностью к −8°
  const lamp = smooth((1 - altDeg) / 4);        // фонари включаются около заката
  U.uNight.value = night;
  U.uLamp.value = lamp;
  for (const k in CURVES) FRAC[k].value = curve(CURVES[k], hour);
  root.visible = lamp > 0.01;
  return { night, lamp };
}
