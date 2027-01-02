// Просмотрщик локальной 3D-сцены. Все данные читаются из ../processed и ../buildings — без сетевых запросов наружу.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { DDSLoader } from 'three/addons/loaders/DDSLoader.js';
import * as night from './night.js';

const DATA = '../processed/';
const app = document.getElementById('app');
const $ = (id) => document.getElementById(id);

// ---------------------------------------------------------------- renderer / scene
const renderer = new THREE.WebGLRenderer({ antialias: true, logarithmicDepthBuffer: false });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFShadowMap;
// Сцена статична: карта теней перерисовывается только когда меняется солнце, область теней или видимость слоёв.
// Картинка та же, но при вращении камеры вокруг точки и в покое теневой проход (половина draw calls) не выполняется.
renderer.shadowMap.autoUpdate = false;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.0;
app.appendChild(renderer.domElement);
const maxAniso = renderer.capabilities.getMaxAnisotropy();

const scene = new THREE.Scene();
const SKY_TOP = new THREE.Color('#7fa7d6'), SKY_HOR = new THREE.Color('#dfe8ef');
// цвета неба днём, в сумерках и ночью (небо и дымка меняются вместе с часом; карта окружения — дневная, ночью гаснет)
const SKY = { dayTop: SKY_TOP.clone(), dayHor: SKY_HOR.clone(), duskTop: new THREE.Color('#34456f'), duskHor: new THREE.Color('#e09a6a'),
  nightTop: new THREE.Color('#070b17'), nightHor: new THREE.Color('#262a38') };
const skyTop = new THREE.Color(), skyHor = new THREE.Color();
scene.fog = new THREE.Fog(SKY_HOR, 700, 2600);
{
  const g = new THREE.SphereGeometry(4000, 32, 16);
  const m = new THREE.ShaderMaterial({
    side: THREE.BackSide, depthWrite: false, fog: false,
    uniforms: { top: { value: skyTop.copy(SKY_TOP) }, hor: { value: skyHor.copy(SKY_HOR) } },
    vertexShader: 'varying vec3 vP; void main(){ vP = normalize(position); gl_Position = projectionMatrix*modelViewMatrix*vec4(position,1.0); }',
    fragmentShader: 'uniform vec3 top; uniform vec3 hor; varying vec3 vP; void main(){ float t = pow(max(vP.y,0.0),0.55); gl_FragColor = vec4(mix(hor, top, t),1.0); }',
  });
  const sky = new THREE.Mesh(g, m);
  sky.renderOrder = -1;
  scene.add(sky);
  scene.userData.sky = sky;
}

// карта окружения из того же градиентного неба (+ «земля» снизу): нужна для отражений стекла/металла
{
  const envScene = new THREE.Scene();
  envScene.add(new THREE.Mesh(new THREE.SphereGeometry(100, 32, 16), new THREE.ShaderMaterial({
    side: THREE.BackSide,
    uniforms: { top: { value: SKY_TOP }, hor: { value: SKY_HOR }, gnd: { value: new THREE.Color('#7a7466') } },
    vertexShader: 'varying vec3 vP; void main(){ vP = normalize(position); gl_Position = projectionMatrix*modelViewMatrix*vec4(position,1.0); }',
    fragmentShader: 'uniform vec3 top; uniform vec3 hor; uniform vec3 gnd; varying vec3 vP; void main(){ vec3 c = vP.y > 0.0 ? mix(hor, top, pow(vP.y,0.55)) : mix(hor, gnd, min(1.0, -vP.y*6.0)); gl_FragColor = vec4(c,1.0); }',
  })));
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(envScene, 0.02).texture;
  scene.environmentIntensity = 0.55;
}

// дальняя плоскость и предел отдаления — под область ~6 x 4,5 км (вид сверху на всю карту ~5 км над центром)
const camera = new THREE.PerspectiveCamera(50, window.innerWidth / window.innerHeight, 0.5, 16000);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.screenSpacePanning = false;
controls.maxPolarAngle = Math.PI * 0.495;
controls.minDistance = 4;
controls.maxDistance = 6500;
controls.zoomToCursor = true;
// ЛКМ — сдвиг карты, ПКМ — вращение
controls.mouseButtons = { LEFT: THREE.MOUSE.PAN, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.ROTATE };
controls.touches = { ONE: THREE.TOUCH.PAN, TWO: THREE.TOUCH.DOLLY_ROTATE };

const hemi = new THREE.HemisphereLight('#d6e6ff', '#6d6650', 0.7);
scene.add(hemi);
const sun = new THREE.DirectionalLight('#fff4e2', 2.7);
sun.castShadow = true;
sun.shadow.mapSize.set(4096, 4096);
sun.shadow.bias = -0.0005;
sun.shadow.normalBias = 0.05;
scene.add(sun, sun.target);
scene.add(night.root);

// ---------------------------------------------------------------- helpers
const texLoader = new THREE.TextureLoader(), ddsLoader = new DDSLoader();
// Кадр рисуется только когда что-то изменилось (камера, солнце, слои, догрузка текстур, затухание подписей).
let redraw = 2, shadowDirty = true;
const invalidate = (shadows = false) => { redraw = Math.max(redraw, 2); if (shadows) shadowDirty = true; };
function tex(url, srgb = true, repeat = true) {
  // .dds — сжатые BC1 (земля): в видеопамяти в 8 раз меньше, чем JPG/PNG
  const t = (url.endsWith('.dds') ? ddsLoader : texLoader).load(DATA + url, () => invalidate());
  t.flipY = false;                       // UV записаны по соглашению glTF
  if (srgb) t.colorSpace = THREE.SRGBColorSpace;
  if (repeat) t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.anisotropy = maxAniso;
  return t;
}
// стекло окон в моделях (по имени материала; ограждения балконов и машины — не окна)
const isWindowGlass = (m) => !Array.isArray(m) && /glass|glassy/i.test(m?.name || '') && !/rail|car_/i.test(m.name);
const fmt = (v, d = 1) => (v === null || v === undefined) ? '—' : Number(v).toFixed(d);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

// ---------------------------------------------------------------- sun position
const LAT = 48.4686;
function sunDir(month, hour) {
  const N = [0, 15, 46, 75, 105, 135, 162, 198, 228, 258, 288, 318, 344][month];
  const decl = THREE.MathUtils.degToRad(23.44) * Math.sin(2 * Math.PI * (284 + N) / 365);
  // местное время: летом UTC+3, зимой UTC+2; долгота 35.02° -> поправка к солнечному времени
  const dst = month >= 4 && month <= 10;
  const solar = hour - (dst ? 3 : 2) + 35.02 / 15;
  const H = THREE.MathUtils.degToRad(15 * (solar - 12));
  const phi = THREE.MathUtils.degToRad(LAT);
  const alt = Math.asin(Math.sin(phi) * Math.sin(decl) + Math.cos(phi) * Math.cos(decl) * Math.cos(H));
  const az = Math.atan2(Math.sin(H), Math.cos(H) * Math.sin(phi) - Math.tan(decl) * Math.cos(phi)) + Math.PI;
  return { alt, az, v: new THREE.Vector3(Math.cos(alt) * Math.sin(az), Math.sin(alt), -Math.cos(alt) * Math.cos(az)) };
}
let sunInfo = null;
function updateSun() {
  const m = +$('selMonth').value, h = +$('rngHour').value;
  $('lblHour').textContent = `${Math.floor(h)}:${String(Math.round((h % 1) * 60)).padStart(2, '0')}`;
  sunInfo = sunDir(m, h);
  const altDeg = THREE.MathUtils.radToDeg(sunInfo.alt);
  const up = Math.max(0, Math.sin(sunInfo.alt));
  const { night: N } = night.update(altDeg, h);
  if (sunInfo.alt > 0) {
    sun.intensity = 0.6 + 2.4 * Math.min(1, up * 2.2);
    const warm = 1 - Math.min(1, up * 3);
    sun.color.setRGB(1, 0.95 - 0.25 * warm, 0.88 - 0.4 * warm);
    sun.shadow.intensity = 1;
  } else {
    // ночь: вместо солнца слабый голубоватый «лунный» свет без теней (карта теней не перерисовывается)
    sunInfo.v.set(-0.35, 0.6, 0.72).normalize();
    sun.intensity = 0.35 * N;
    sun.color.set('#9db2e6');
    sun.shadow.intensity = 0;
  }
  hemi.intensity = THREE.MathUtils.lerp(0.25 + 0.5 * Math.min(1, up * 3 + 0.1), 0.22, N);
  hemi.color.set('#d6e6ff').lerp(new THREE.Color('#7f93c4'), N);
  hemi.groundColor.set('#6d6650').lerp(new THREE.Color('#2a2622'), N);
  scene.environmentIntensity = 0.55 * (1 - 0.8 * N);
  renderer.toneMappingExposure = 1.0;
  // небо: день -> сумерки (солнце около горизонта) -> ночь
  const dusk = Math.max(0, 1 - Math.abs(altDeg + 1.5) / 7.5);
  skyTop.copy(SKY.dayTop).lerp(SKY.duskTop, dusk * 0.6).lerp(SKY.nightTop, N);
  skyHor.copy(SKY.dayHor).lerp(SKY.duskHor, dusk * 0.55).lerp(SKY.nightHor, N);
  scene.fog.color.copy(skyHor);
  tintTrees(m);
  invalidate(true);
}

// ---------------------------------------------------------------- state
let SCENE, BUILDINGS = [], HOME_META = null;
const tileRoot = new THREE.Group(), treeRoot = new THREE.Group(), homeRoot = new THREE.Group(), barrierRoot = new THREE.Group();
const streetRoot = new THREE.Group(), labelRoot = new THREE.Group();
scene.add(streetRoot, labelRoot);
let terrainMeshes = [], highlight = null;
scene.add(tileRoot, treeRoot, homeRoot, barrierRoot);

async function main() {
  SCENE = await (await fetch(DATA + 'scene.json')).json();
  BUILDINGS = await (await fetch(DATA + SCENE.buildings)).json();
  const loader = new GLTFLoader();
  const loadGLB = loader.loadAsync.bind(loader);
  loader.loadAsync = async (url, ...args) => {
    try { return await loadGLB(url, ...args); }
    catch (error) { throw new Error(`${url}: ${error.message}`, { cause: error }); }
  };

  // материалы фасадов/крыш: общие на все чанки
  const mats = {};
  for (const [name, def] of Object.entries(SCENE.materials)) {
    mats[name] = new THREE.MeshStandardMaterial({
      name, map: tex(def.map), vertexColors: def.vertexColors ?? true, roughness: def.roughness ?? 0.88, metalness: def.metalness ?? 0.0,
      side: (def.alpha || def.doubleSide) ? THREE.DoubleSide : THREE.FrontSide,
      alphaTest: def.alpha ? 0.2 : 0, transparent: false, alphaToCoverage: !!def.alpha,
    });
    if (def.win) night.windowsUV(mats[name], def.win);
  }

  // рельеф
  const tg = await loader.loadAsync(DATA + SCENE.terrain.file);
  // текстура земли разбита на тайлы: у каждого куска рельефа свой материал ground_i_j
  const soilMat = new THREE.MeshStandardMaterial({ color: '#6b5642', roughness: 1.0 });
  tg.scene.traverse((o) => {
    if (!o.isMesh) return;
    const t = SCENE.terrain.textures?.[o.material.name];
    if (t) {
      o.material = new THREE.MeshStandardMaterial({ map: tex(t, true, false), roughness: 1.0 });
      night.lampPools(o.material);
      o.receiveShadow = true;
      terrainMeshes.push(o);
    } else o.material = soilMat;
  });
  scene.add(tg.scene);
  // «стол» под диорамой
  const A = areaC();
  const table = new THREE.Mesh(new THREE.CircleGeometry(A.r + 1500, 96), new THREE.MeshStandardMaterial({ color: '#cfccc2', roughness: 1 }));
  table.rotation.x = -Math.PI / 2;
  table.position.set(A.c.x, SCENE.terrain.min - 8.05, A.c.z);
  table.receiveShadow = true;
  scene.add(table);

  // здания (чанки). Ограничиваем параллелизм: локальный HTTP-сервер Windows
  // иначе иногда роняет один из 76 одновременных fetch-запросов.
  for (let i = 0; i < SCENE.tiles.length; i += 8) {
    const batch = SCENE.tiles.slice(i, i + 8);
    await Promise.all(batch.map(async (t) => {
      const g = await loader.loadAsync(DATA + t.file);
      g.scene.traverse((o) => {
        if (!o.isMesh) return;
        const m = mats[o.material.name];
        if (m) o.material = m;
        o.castShadow = o.receiveShadow = true;
        o.userData.pick = 'tile';
      });
      tileRoot.add(g.scene);
    }));
  }

  // типовые модели (хрущёвки и т.п.): один GLB с вариантами, экземпляры по scene.json
  // Экземпляры одного варианта рисуются одним InstancedMesh (один draw call на вариант и зону вместо одного на дом);
  // контекстные отдельно, чтобы их скрывал флажок «контекст». Номер здания для клика — userData.bids[instanceId].
  if (SCENE.models?.instances?.length) {
    const mg = await loader.loadAsync(DATA + SCENE.models.file);
    const groups = new Map();
    for (const it of SCENE.models.instances) {
      const key = `${it.tier === 'context' ? 'context' : 'near'}_model_${it.mesh}`;
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(it);
    }
    const o = new THREE.Object3D();
    for (const [key, list] of groups) {
      const src = mg.scene.getObjectByName(list[0].mesh);
      if (!src?.isMesh) { console.warn('нет меша', list[0].mesh); continue; }
      src.material.roughness = 0.9; src.material.metalness = 0;
      if (SCENE.models.window_uv?.length) night.windowsAtlas(src.material, SCENE.models.window_uv);
      const im = new THREE.InstancedMesh(src.geometry, src.material, list.length);
      list.forEach((it, i) => {
        o.position.fromArray(it.pos); o.rotation.set(0, it.yaw, 0); o.scale.fromArray(it.scale);
        o.updateMatrix(); im.setMatrixAt(i, o.matrix);
      });
      im.computeBoundingSphere();
      im.name = key;
      im.castShadow = im.receiveShadow = true;
      im.userData = { pick: 'tile', bids: list.map((it) => it.bid) };
      tileRoot.add(im);
    }
  }

  // уникальные здания отдельными моделями (театр «Мушля» и т.п.): ставятся вместо контура OSM
  await Promise.all((SCENE.landmarks || []).map(async (lm) => {
    try {
      const g = await loader.loadAsync(DATA + lm.file);
      const root = lm.node ? g.scene.getObjectByName(lm.node) : g.scene;
      for (const n of lm.hide || []) { const h = root.getObjectByName(n); if (h) h.removeFromParent(); }
      root.position.fromArray(lm.pos);
      root.rotation.set(0, lm.yaw, 0);
      root.name = `${lm.tier}_landmark_${lm.bid}`;
      // узлы-соседи, входящие в модель (lm.parts: имя узла -> bid), показывают карточку своего здания
      const partBid = (o) => { for (let p = o; p && p !== root; p = p.parent) if (lm.parts?.[p.name] !== undefined) return lm.parts[p.name]; return lm.bid; };
      // ночь: стекло окон по имени материала; у моделей с extras.night — окна в атласе фасада и подсветка led
      const nx = root.userData.night;
      root.traverse((o) => {
        if (!o.isMesh) return;
        o.castShadow = o.receiveShadow = true;
        o.userData = { pick: 'tile', bid: partBid(o) };
        const mn = o.material?.name;
        const wr = nx?.window_uv?.[mn];   // стёкла в атласе материала mn: { facade: [[u0, v0, u1, v1, 0], ...] }
        if (wr?.length) night.windowsAtlas(o.material, wr, { kind: nx.window_kind, lum: false, attr: !!nx.window_attr });
        else if (mn === 'led') night.led(o.material, nx?.led);
        else if (isWindowGlass(o.material)) night.windowsWorld(o.material, /athlant|novodvor|mayak/.test(lm.file) ? 'res' : 'office');
      });
      tileRoot.add(root);
    } catch (e) { console.warn('landmark', lm.file, e); }
  }));

  // заборы и стены из OSM
  if (SCENE.barriers) {
    const bg = await loader.loadAsync(DATA + SCENE.barriers);
    bg.scene.traverse((o) => {
      if (!o.isMesh) return;
      const m = mats[o.material.name];
      if (m) o.material = m;
      o.castShadow = true; o.receiveShadow = true;
    });
    barrierRoot.add(bg.scene);
  }

  // фонари, опоры и контактный провод трамвая
  if (SCENE.street) {
    const sg = await loader.loadAsync(DATA + SCENE.street);
    sg.scene.traverse((o) => {
      if (!o.isMesh) return;
      const m = mats[o.material.name];
      if (m) o.material = m;
      o.castShadow = true;
    });
    barrierRoot.add(sg.scene);
  }
  if (SCENE.wires?.length) {
    const seg = [];
    for (const w of SCENE.wires) for (let i = 1; i < w.length; i++) seg.push(...w[i - 1], ...w[i]);
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(seg, 3));
    barrierRoot.add(new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: '#2a2c2e' })));
  }
  if (SCENE.labels) buildLabels(SCENE.labels);
  // ночь: фонари (точки + пятна света на земле) и заградительные огни высоток
  if (SCENE.lamps?.length) { night.buildLampMap(SCENE.lamps, SCENE.boundary.load); night.buildLamps(SCENE.lamps); }
  night.resize(camera, renderer);

  // дом — отдельная детальная модель
  try {
    const hg = await loader.loadAsync(SCENE.home.model.replace('../', '../'));
    hg.scene.position.fromArray(SCENE.home.position);
    // отдельные здания внутри модели дома (SCENE.home.parts: имя узла -> bid) показывают свою карточку
    const hp = SCENE.home.parts || {};
    const homePart = (o) => { for (let p = o; p; p = p.parent) if (hp[p.name] !== undefined) return hp[p.name]; };
    hg.scene.traverse((o) => {
      if (!o.isMesh) return;
      o.castShadow = o.receiveShadow = true;
      if (isWindowGlass(o.material)) night.windowsWorld(o.material, 'res', [1.6, 3.0]);
      const bid = homePart(o);
      if (bid !== undefined) o.userData = { pick: 'tile', bid };
      else o.userData.pick = 'home';
    });
    homeRoot.add(hg.scene);
    HOME_META = await (await fetch(SCENE.home.metadata)).json();
  } catch (e) { console.warn('home model', e); }

  // деревья
  const tr = await (await fetch(DATA + SCENE.trees)).json();
  buildTrees(tr.trees);
  // заградительные огни — по готовой геометрии (чанки, ориентиры, дом); на ЖК «Баку» они есть
  const homeBids = BUILDINGS.filter((b) => b.tier === 'home').map((b) => b.bid);
  night.buildBeacons([tileRoot, homeRoot], BUILDINGS, homeBids, homeBids[0] ?? null);

  updateSun();
  view('home', true);
  // Ссылка на конкретное здание: удобно сверять индивидуальные модели в полной сцене.
  const focusId = new URLSearchParams(location.search).get('focus');
  const focus = BUILDINGS.find((b) => b.id === focusId);
  if (focus?.footprint?.length) {
    const xs = focus.footprint.map((p) => p[0]), ys = focus.footprint.map((p) => p[1]);
    const cx = (Math.min(...xs) + Math.max(...xs)) / 2;
    const cy = (Math.min(...ys) + Math.max(...ys)) / 2;
    const d = Math.max(50, Math.hypot(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)));
    anim = null;
    controls.target.set(cx, (focus.base_z ?? 0) + (focus.height_m ?? 10) / 2, -cy);
    camera.position.copy(controls.target).add(new THREE.Vector3(d * .85, d * .85, -d));
    controls.update(); invalidate(true);
  }
  $('loading').remove();
}

// ---------------------------------------------------------------- labels
const LABEL_STYLE = {
  street: { bg: 'rgba(40,44,52,0.78)', fg: '#ffffff', size: 26, h: 0.032 },
  stop: { bg: 'rgba(196,38,44,0.9)', fg: '#ffffff', size: 22, h: 0.027, prefix: 'Т  ' },
  poi: { bg: 'rgba(255,255,255,0.9)', fg: '#1d2430', size: 24, h: 0.03 },
  area: { bg: 'rgba(232,245,224,0.9)', fg: '#2c5a26', size: 24, h: 0.03 },
  home: { bg: 'rgba(200,38,44,0.92)', fg: '#ffffff', size: 28, h: 0.036 },
  todo: { bg: 'rgba(120,60,170,0.9)', fg: '#ffffff', size: 24, h: 0.03 },   // особый объект: нужна отдельная модель
};
function buildLabels(list) {
  for (const l of list) {
    const st = LABEL_STYLE[l.kind] || LABEL_STYLE.poi;
    const text = (st.prefix || '') + l.text;
    const c = document.createElement('canvas'), ctx = c.getContext('2d');
    const font = `600 ${st.size * 2}px system-ui, "Segoe UI", sans-serif`;
    ctx.font = font;
    const w = Math.ceil(ctx.measureText(text).width) + st.size * 2, h = st.size * 3;
    c.width = w; c.height = h;
    ctx.font = font;
    ctx.fillStyle = st.bg;
    ctx.beginPath(); ctx.roundRect(0, 0, w, h, h / 2); ctx.fill();
    ctx.fillStyle = st.fg; ctx.textBaseline = 'middle';
    ctx.fillText(text, st.size, h / 2 + 2);
    const t = new THREE.CanvasTexture(c);
    t.colorSpace = THREE.SRGBColorSpace;
    t.anisotropy = 4;
    // поверх сцены (здания и деревья не закрывают подпись); наложения убирает updateLabels
    const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: t, sizeAttenuation: false, depthTest: false, depthWrite: false, transparent: true, opacity: 0 }));
    sp.scale.set(st.h * w / h, st.h, 1);
    sp.center.set(0.5, 0);
    sp.position.fromArray(l.pos);
    sp.renderOrder = 20;
    sp.userData.kind = l.kind;
    labelRoot.add(sp);
  }
}
const LABEL_PRI = { home: 0, todo: 1, poi: 2, stop: 3, area: 4, street: 5 };
const LABEL_FAR = { home: 1e9, todo: 2500, poi: 1300, stop: 750, area: 1600, street: 1500 };
const _lv = new THREE.Vector3();
function updateLabels(dt) {
  // Подписи рисуются поверх сцены. Чтобы не было каши: дальние гасим, а из перекрывающихся на экране
  // оставляем более важную (дом > ориентир > остановка > парк > улица), при равной — ближнюю.
  const W = renderer.domElement.clientWidth, H = renderer.domElement.clientHeight;
  const k = camera.projectionMatrix.elements[5] * H / 2;      // px на единицу масштаба спрайта
  const farK = Math.max(1, camera.position.distanceTo(controls.target) / 800);   // издалека/сверху — дальше
  const items = [];
  for (const sp of labelRoot.children) {
    const d = sp.position.distanceTo(camera.position);
    _lv.copy(sp.position).project(camera);
    const on = _lv.z < 1 && Math.abs(_lv.x) < 1.1 && Math.abs(_lv.y) < 1.1 && d < LABEL_FAR[sp.userData.kind] * farK;
    items.push({ sp, d, on, x: (_lv.x + 1) / 2 * W, y: (1 - _lv.y) / 2 * H });
  }
  items.sort((a, b) => (LABEL_PRI[a.sp.userData.kind] - LABEL_PRI[b.sp.userData.kind]) || (a.d - b.d));
  const placed = [];
  let fading = false;
  for (const it of items) {
    let show = it.on;
    if (show) {
      const w = it.sp.scale.x * k, h = it.sp.scale.y * k;
      const r = [it.x - w / 2 - 4, it.y - h - 3, it.x + w / 2 + 4, it.y + 3];
      show = !placed.some((q) => r[0] < q[2] && r[2] > q[0] && r[1] < q[3] && r[3] > q[1]);
      if (show) placed.push(r);
    }
    const far = LABEL_FAR[it.sp.userData.kind] * farK;
    const target = show ? Math.min(1, (far - it.d) / 250) : 0;
    const m = it.sp.material;
    m.opacity += (target - m.opacity) * Math.min(1, dt * 8);
    if (Math.abs(target - m.opacity) > 0.005) fading = true;
    else m.opacity = target;
    it.sp.visible = m.opacity > 0.02;
  }
  return fading;
}

// ---------------------------------------------------------------- trees
let crownMeshes = [];
const TREE_COL = {
  3: ['#8fae5a', '#9cb866', '#7fa04c'], 6: ['#4f7a35', '#5d8a3c', '#46702f', '#6a9445'],
  9: ['#8a9a3c', '#b09a3a', '#6f8a36', '#a8823a'], 12: ['#7d7266', '#6e655b', '#857a6c'],
};
function buildTrees(list) {
  const n = list.length;
  const trunkGeo = new THREE.CylinderGeometry(0.12, 0.2, 1, 6).translate(0, 0.5, 0);
  const crownGeo = new THREE.IcosahedronGeometry(1, 1);
  const coneGeo = new THREE.ConeGeometry(1, 1, 7).translate(0, 0.5, 0);
  const trunk = new THREE.InstancedMesh(trunkGeo, new THREE.MeshStandardMaterial({ color: '#5a4636', roughness: 1 }), n);
  const dec = list.filter((t) => t[5] === 0), con = list.filter((t) => t[5] === 1);
  const crowns = new THREE.InstancedMesh(crownGeo, new THREE.MeshStandardMaterial({ roughness: 0.95, flatShading: true }), dec.length);
  const cones = new THREE.InstancedMesh(coneGeo, new THREE.MeshStandardMaterial({ roughness: 0.95, flatShading: true }), Math.max(1, con.length));
  const m = new THREE.Matrix4(), q = new THREE.Quaternion(), s = new THREE.Vector3(), p = new THREE.Vector3();
  list.forEach(([x, y, z, h, r], i) => {
    m.compose(p.set(x, z - 0.2, -y), q.identity(), s.set(1, h * 0.5, 1));
    trunk.setMatrixAt(i, m);
  });
  dec.forEach(([x, y, z, h, r], i) => {
    q.setFromAxisAngle(new THREE.Vector3(0, 1, 0), (x * 13.7 + y * 7.1) % 6.28);
    m.compose(p.set(x, z + h * 0.62, -y), q, s.set(r, h * 0.42, r));
    crowns.setMatrixAt(i, m);
  });
  con.forEach(([x, y, z, h, r], i) => {
    m.compose(p.set(x, z + h * 0.18, -y), q.identity(), s.set(r * 0.75, h * 0.85, r * 0.75));
    cones.setMatrixAt(i, m);
  });
  for (const im of [trunk, crowns, cones]) { im.castShadow = true; im.receiveShadow = true; treeRoot.add(im); }
  if (!con.length) cones.count = 0;
  crownMeshes = [crowns, cones];
}
function tintTrees(month) {
  const pal = TREE_COL[month] || TREE_COL[6];
  const c = new THREE.Color();
  for (const im of crownMeshes) {
    for (let i = 0; i < im.count; i++) {
      const k = (i * 2654435761) >>> 0;
      c.set(im === crownMeshes[1] ? '#2f5a34' : pal[k % pal.length]);
      c.offsetHSL(0, 0, ((k >>> 8) % 100) / 100 * 0.08 - 0.04);
      im.setColorAt(i, c);
    }
    if (im.instanceColor) im.instanceColor.needsUpdate = true;
  }
}

// ---------------------------------------------------------------- camera presets
const homeC = () => new THREE.Vector3(SCENE.home.center[0], 25, -SCENE.home.center[1]);
// центр и размеры области загрузки (по охватывающему прямоугольнику контура)
function areaC() {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const [x, y] of SCENE.boundary.load) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
  return { c: new THREE.Vector3((x0 + x1) / 2, 0, -(y0 + y1) / 2), w: x1 - x0, h: y1 - y0, r: Math.hypot(x1 - x0, y1 - y0) / 2 };
}
const coreC = () => areaC().c;
let anim = null;
// Ориентация видов: «север» — север вверху экрана; «по улицам» — сетка главных улиц (ул. Степана Бандеры
// и параллельные) встаёт вертикально, карта повёрнута чуть против часовой стрелки.
let orient = localStorage.getItem('citymap.orient') || 'north';
const heading = () => (orient === 'street' ? (SCENE?.street_axis_az ?? 19.6) : 0) * Math.PI / 180;
const fwdOf = (az) => new THREE.Vector3(Math.sin(az), 0, -Math.cos(az));
function view(kind, instant = false) {
  let tgt, pos;
  const f = fwdOf(heading());
  if (kind === 'home') { tgt = homeC(); pos = tgt.clone().addScaledVector(f, -240).add(new THREE.Vector3(0, 95, 0)); }
  else if (kind === 'overview') {
    const A = areaC();
    tgt = A.c; pos = tgt.clone().addScaledVector(f, -1.15 * A.r).add(new THREE.Vector3(0, 0.8 * A.r, 0));
  } else {
    // сверху: вся область в кадре (при «по улицам» — с запасом на поворот)
    const A = areaC(), tn = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
    const hgt = Math.max(A.h / 2 / tn, A.w / 2 / (tn * camera.aspect)) * (orient === 'street' ? 1.15 : 1.04);
    tgt = A.c; pos = tgt.clone().addScaledVector(f, -0.05).add(new THREE.Vector3(0, Math.min(hgt, controls.maxDistance - 50), 0));
  }
  if (instant) { controls.target.copy(tgt); camera.position.copy(pos); controls.update(); return; }
  anim = { t: 0, p0: camera.position.clone(), t0: controls.target.clone(), p1: pos, t1: tgt };
}
// повернуть текущий вид вокруг точки обзора к заданной ориентации (наклон и дальность сохраняются)
function alignView() {
  const d = camera.position.clone().sub(controls.target);
  const r = Math.max(0.05, Math.hypot(d.x, d.z));
  const f = fwdOf(heading());
  anim = { t: 0, p0: camera.position.clone(), t0: controls.target.clone(),
    p1: controls.target.clone().addScaledVector(f, -r).setY(camera.position.y), t1: controls.target.clone() };
}
function setOrient(o) {
  orient = o;
  localStorage.setItem('citymap.orient', o);
  $('btnOrient').textContent = o === 'street' ? '↑ по улицам' : '↑ север';
  $('btnOrient').title = o === 'street' ? 'Виды выровнены по сетке улиц. Нажмите — север вверху'
    : 'Север вверху. Нажмите — выровнять виды по улицам';
}

// ---------------------------------------------------------------- picking / info
const ray = new THREE.Raycaster();
const mouse = new THREE.Vector2();
function pickAt(ev, objects) {
  const r = renderer.domElement.getBoundingClientRect();
  mouse.set(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
  ray.setFromCamera(mouse, camera);
  return ray.intersectObjects(objects, true);
}
let downAt = null;
renderer.domElement.addEventListener('pointerdown', (e) => { downAt = [e.clientX, e.clientY]; });
renderer.domElement.addEventListener('contextmenu', (e) => e.preventDefault());
renderer.domElement.addEventListener('pointerup', (e) => {
  if (!downAt || Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 4 || e.button !== 0) return;
  const hits = pickAt(e, [tileRoot, homeRoot, ...terrainMeshes]);
  const h = hits.find((x) => x.object.visible && x.object.userData.pick) || null;
  if (!h) { showInfo(null); return; }
  if (h.object.userData.pick === 'home') {
    const homeIds = (SCENE.home.osm_ways || []).map((w) => 'way/' + w);
    showInfo(BUILDINGS.find((b) => homeIds.includes(b.id)) || BUILDINGS.find((b) => b.tier === 'home'), true);
    return;
  }
  const bid = h.object.userData.bids?.[h.instanceId] ?? h.object.userData.bid ?? h.object.geometry.attributes._bid?.getX(h.face.a);
  showInfo(bid !== undefined && bid >= 0 ? BUILDINGS[Math.round(bid)] : null);
});
$('infoClose').onclick = () => showInfo(null);

const TIER = { home: 'дом (индивидуальная модель)', near: 'ближняя зона — повышенная детализация',
  core: 'участок — средняя детализация', context: 'контекст за границей — упрощённо' };
function showInfo(b, isHome = false) {
  invalidate();
  if (highlight) { scene.remove(highlight); highlight.geometry.dispose(); highlight = null; }
  if (!b) { $('info').hidden = true; return; }
  const t = b.tags || {};
  const rows = [];
  const addr = [t['addr:street'], t['addr:housenumber']].filter(Boolean).join(', ');
  if (addr) rows.push(['Адрес', esc(addr)]);
  rows.push(['Тип', esc(t.building || t['building:part'] || '—')]);
  if (isHome && HOME_META) {
    rows.push(['Модель', esc(HOME_META.model) + ' · высота ' + fmt(HOME_META.height_m) + ' м']);
    rows.push(['Этажность', esc(JSON.stringify(HOME_META.floors))]);
    rows.push(['Оценки', `<span class="est">${esc(HOME_META.estimated)}</span>`]);
    rows.push(['Источники', esc(HOME_META.sources.join('; '))]);
  } else {
    rows.push(['Этажей', b.levels ?? '—']);
    const est = /оценка/.test(b.height_method || '');
    rows.push(['Высота', `${fmt(b.height_m)} м <span class="${est ? 'est' : 'muted'}">(${esc(b.height_method || '')})</span>`]);
    if (b.roof) rows.push(['Крыша', `<span class="${/предполож/.test(b.roof) ? 'est' : ''}">${esc(b.roof)}</span>`]);
    if (b.style) rows.push(['Фасад', esc(b.style) + ' · цвет: ' + esc(b.colour_source || '')]);
    if (b.style_note) rows.push(['Облик', esc(b.style_note)]);
    if (b.pois) rows.push(['Внутри', esc(b.pois.join(', '))]);
  }
  if (b.unique_todo) rows.push(['На доработку', `<span class="est">${esc(b.unique_todo)}</span>`]);
  rows.push(['Зона', esc(TIER[b.tier] || b.tier) + (b.tier !== 'home' ? ` · ${b.dist_to_home_m} м до дома` : '')]);
  const [typ, id] = b.id.split('/');
  rows.push(['OSM', `<a href="https://www.openstreetmap.org/${typ}/${id}" target="_blank" rel="noopener">${esc(b.id)}</a>`]);
  const tagStr = Object.entries(t).map(([k, v]) => `${esc(k)}=${esc(v)}`).join('<br>');
  $('infoBody').innerHTML = `<h3>${esc(t.name || addr || 'Здание')}</h3><table>${rows.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join('')}</table>
    <details><summary class="muted">Все теги OSM</summary><div class="tags">${tagStr}</div></details>`;
  $('info').hidden = false;

  // контур выделения
  const z0 = b.base_z ?? 0, z1 = b.top_z ?? (b.height_m || 80);
  const fp = b.footprint, v = [];
  for (let i = 0; i < fp.length - 1; i++) {
    const [ax, ay] = fp[i], [bx, by] = fp[i + 1];
    v.push(ax, z1, -ay, bx, z1, -by, ax, z0, -ay, bx, z0, -by, ax, z0, -ay, ax, z1, -ay);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(v, 3));
  highlight = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: '#ff3b30', depthTest: false, transparent: true }));
  highlight.renderOrder = 20;
  scene.add(highlight);
}

// координаты под курсором
let lastMove = 0;
renderer.domElement.addEventListener('pointermove', (e) => {
  const now = performance.now();
  if (now - lastMove < 120 || !terrainMeshes.length) return;
  lastMove = now;
  const h = pickAt(e, terrainMeshes)[0];
  if (!h || !SCENE) return;
  const R = 6378137, k = Math.PI / 180 * R, o = SCENE.origin;
  const lat = o.lat + (-h.point.z) / k, lon = o.lon + h.point.x / (k * Math.cos(o.lat * Math.PI / 180));
  $('status').textContent = `${lat.toFixed(6)}, ${lon.toFixed(6)} · ${(h.point.y + SCENE.elevation_origin_m).toFixed(1)} м н.у.м. (оценка по DEM)`;
});

// ---------------------------------------------------------------- UI
$('btnHome').onclick = () => view('home');
$('btnOverview').onclick = () => view('overview');
$('btnTop').onclick = () => view('top');
$('chkTrees').onchange = (e) => { treeRoot.visible = e.target.checked; invalidate(true); };
$('chkFences').onchange = (e) => { barrierRoot.visible = e.target.checked; invalidate(true); };
$('chkLabels').onchange = (e) => { labelRoot.visible = e.target.checked; invalidate(); };
$('chkShadows').onchange = (e) => { sun.castShadow = e.target.checked; invalidate(true); };
$('chkContext').onchange = (e) => {
  tileRoot.traverse((o) => { if (o.name.startsWith('context_')) o.visible = e.target.checked; });
  invalidate(true);
};
$('selMonth').onchange = updateSun;
$('rngHour').oninput = updateSun;
$('compass').onclick = alignView;
window.citymap = { camera, controls, view };   // для отладки из консоли браузера
$('btnOrient').onclick = () => { setOrient(orient === 'street' ? 'north' : 'street'); alignView(); };
setOrient(orient);

const keys = new Set();
window.addEventListener('keydown', (e) => { if (!(e.target instanceof HTMLInputElement)) keys.add(e.code); });
window.addEventListener('keyup', (e) => keys.delete(e.code));
window.addEventListener('blur', () => keys.clear());
window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
  night.resize(camera, renderer);
  invalidate();
});

// ---------------------------------------------------------------- loop
const clock = new THREE.Timer();
const down = new THREE.Raycaster(), tmp = new THREE.Vector3(), _sunPos = new THREE.Vector3();
const _lastCamPos = new THREE.Vector3(NaN, 0, 0), _lastTarget = new THREE.Vector3();
function frame() {
  clock.update();
  const dt = Math.min(0.05, clock.getDelta());
  if (anim) {
    anim.t = Math.min(1, anim.t + dt / 1.2);
    const e = anim.t < 0.5 ? 2 * anim.t * anim.t : 1 - Math.pow(-2 * anim.t + 2, 2) / 2;
    camera.position.lerpVectors(anim.p0, anim.p1, e);
    controls.target.lerpVectors(anim.t0, anim.t1, e);
    if (anim.t >= 1) anim = null;
  }
  // WASD
  const mv = new THREE.Vector3();
  const fwd = controls.target.clone().sub(camera.position).setY(0).normalize();
  const right = new THREE.Vector3(-fwd.z, 0, fwd.x);
  if (keys.has('KeyW')) mv.add(fwd);
  if (keys.has('KeyS')) mv.sub(fwd);
  if (keys.has('KeyD')) mv.add(right);
  if (keys.has('KeyA')) mv.sub(right);
  if (keys.has('KeyE') || keys.has('KeyQ')) {
    const a = (keys.has('KeyE') ? -1 : 1) * dt * 0.9;
    tmp.copy(camera.position).sub(controls.target).applyAxisAngle(new THREE.Vector3(0, 1, 0), a);
    camera.position.copy(controls.target).add(tmp);
  }
  if (mv.lengthSq() > 0) {
    const dist = camera.position.distanceTo(controls.target);
    mv.normalize().multiplyScalar(dt * Math.max(15, dist * 0.7) * (keys.has('ShiftLeft') || keys.has('ShiftRight') ? 3 : 1));
    camera.position.add(mv);
    controls.target.add(mv);
  }
  controls.update();
  // перерисовка, если камера сдвинулась любым способом (мышь, клавиши, анимация вида, код из консоли)
  if (anim || !camera.position.equals(_lastCamPos) || !controls.target.equals(_lastTarget)) invalidate();
  if (redraw <= 0) { requestAnimationFrame(frame); return; }
  redraw--;

  // не уходить под землю
  if (terrainMeshes.length) {
    down.set(tmp.set(camera.position.x, 500, camera.position.z), new THREE.Vector3(0, -1, 0));
    const h = down.intersectObjects(terrainMeshes, false)[0];
    const minY = (h ? h.point.y : SCENE.terrain.min) + 1.6;
    if (camera.position.y < minY) camera.position.y = minY;
  }

  // дымка начинается за точкой обзора: при виде сверху/издалека сцена не «выцветает»
  const camDist = camera.position.distanceTo(controls.target);
  scene.fog.near = Math.max(700, camDist * 1.05);
  scene.fog.far = scene.fog.near + 3500;

  // солнце и тень следуют за точкой обзора
  if (sunInfo) {
    const dist = camDist;
    const half = Math.round(THREE.MathUtils.clamp(dist * 0.9, 90, 1100));   // целые метры: вращение без зума не перерисовывает тени
    const sc = sun.shadow.camera;
    const texel = (2 * half) / sun.shadow.mapSize.x;
    const t = controls.target;
    const sx = Math.round(t.x / texel) * texel, sz = Math.round(t.z / texel) * texel;
    if (sc.right !== half || sx !== sun.target.position.x || sz !== sun.target.position.z || !sun.position.equals(_sunPos.copy(sun.target.position).addScaledVector(sunInfo.v, 1200))) shadowDirty = true;
    if (sc.right !== half) {
      sc.left = sc.bottom = -half; sc.right = sc.top = half; sc.near = 1; sc.far = 3000;
      sc.updateProjectionMatrix();
    }
    sun.target.position.set(sx, 0, sz);
    sun.position.copy(sun.target.position).addScaledVector(sunInfo.v, 1200);
  }
  scene.userData.sky.position.copy(camera.position);

  // компас
  const az = Math.atan2(fwd.x, -fwd.z);
  $('needle').style.transform = `rotate(${-az}rad)`;

  _lastCamPos.copy(camera.position); _lastTarget.copy(controls.target);
  if (labelRoot.visible && updateLabels(dt)) invalidate();
  // ночью теней нет: карту теней не перерисовываем (останется «грязной» до восхода)
  if (shadowDirty && sun.shadow.intensity > 0) { renderer.shadowMap.needsUpdate = true; shadowDirty = false; }
  renderer.render(scene, camera);
  requestAnimationFrame(frame);
}

window.__dbg = { scene, sun, renderer, camera, controls, night };
main().then(frame).catch((e) => { console.error(e); $('loading').textContent = 'Ошибка загрузки: ' + e.message; });
