# -*- coding: utf-8 -*-
"""
ЖК «Баку», Днепр — процедурная 3D-модель для Blender (4.2+ / 5.x).

Запуск:
    blender -b -P build_baku.py                 # собрать, сохранить model.blend + model.glb
    blender -b -P build_baku.py -- --render     # то же + контрольные рендеры в ./renders
    (или открыть в Blender: Scripting -> Open -> Run Script)

Локальная система координат модели (метры):
    X (s) — вдоль южного фасада южного корпуса, на восток-юго-восток
    Y (t) — вдоль фасада по ул. Степана Бандери, на север-северо-восток
    Z     — вверх, 0 = уровень двора
    Начало координат — юго-западный угол южного корпуса.
Корневой объект повёрнут так, что в сцене/GLB +Y = истинный север, +X = восток.
"""
import bpy
import math
import os
import sys
import json
import zlib
from mathutils import Vector

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
ARGS = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
DO_RENDER = '--render' in ARGS
ONLY_VIEWS = [a.split('=', 1)[1] for a in ARGS if a.startswith('--views=')]
ONLY_VIEWS = ONLY_VIEWS[0].split(',') if ONLY_VIEWS else None

# ----------------------------------------------------------------------------
# Привязка (контуры OSM: way 89596764 «буд 1», way 435003618 «буд 2»)
# ----------------------------------------------------------------------------
ORIGIN_LAT = 48.468648      # ЮЗ угол южного корпуса
ORIGIN_LON = 35.022258
HEADING_DEG = 19.64         # азимут локальной оси +Y (по часовой от севера)

# ----------------------------------------------------------------------------
# Отметки этажей
# ----------------------------------------------------------------------------
FL = 3.0                    # типовой этаж
S_F1 = 5.0                  # южный корпус: высокий 1-й этаж
N_F1 = 3.6                  # северный корпус: 1-й этаж
N_F2 = 2.2                  # северный корпус: низкий технический 2-й этаж


def ZS(k):
    """Отметка пола этажа k в южном корпусе (ZS(k+1) — верх этажа k)."""
    return 0.0 if k <= 1 else S_F1 + FL * (k - 2)


def ZN(k):
    """Отметка пола этажа k в северном корпусе."""
    if k <= 1:
        return 0.0
    if k == 2:
        return N_F1
    return N_F1 + N_F2 + FL * (k - 3)


def rows(Z, k0, k1):
    return [(Z(k), Z(k + 1), k) for k in range(k0, k1 + 1)]


# ----------------------------------------------------------------------------
# Материалы
# ----------------------------------------------------------------------------
def srgb(h):
    h = h.lstrip('#')
    c = [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    return [(x / 12.92) if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]


MAT_DEFS = {
    # name: (hex, metallic, roughness, alpha)
    'brown':       ('#4d382e', 0.0, 0.85, 1.0),   # тёмно-коричневая штукатурка (уличные фасады)
    'tan':         ('#b39078', 0.0, 0.85, 1.0),   # «капучино» (дворовые фасады)
    'taupe':       ('#8c7060', 0.0, 0.85, 1.0),
    'white':       ('#ecebe7', 0.0, 0.6, 1.0),
    'panel_gray':  ('#7b838c', 0.2, 0.5, 1.0),    # серые фасадные кассеты / междуэтажные пояса
    'panel_light': ('#c4c8cc', 0.2, 0.5, 1.0),
    'dark':        ('#3a3d42', 0.2, 0.6, 1.0),    # тёмно-серые верхние этажи
    'stone':       ('#d9c9a6', 0.0, 0.75, 1.0),   # бежевый камень стилобата
    'stone_light': ('#eadfc6', 0.0, 0.75, 1.0),
    'crown_y':     ('#c8a45f', 0.0, 0.8, 1.0),    # жёлто-бежевая «башня»
    'crown_b':     ('#cdb68d', 0.0, 0.8, 1.0),    # бежевая «башня» на углу
    'glass_blue':  ('#4f6a8c', 0.85, 0.12, 1.0),
    'glass_dark':  ('#1b232c', 0.6, 0.1, 1.0),
    'glass_rail':  ('#9fb4c4', 0.3, 0.1, 0.45),
    'frame_dark':  ('#2a2c30', 0.3, 0.5, 1.0),
    'blue_frame':  ('#2f66b3', 0.2, 0.5, 1.0),
    'concrete':    ('#9b9a95', 0.0, 0.9, 1.0),
    'asphalt':     ('#2b2c2f', 0.0, 0.95, 1.0),
    'pavers':      ('#8d8e90', 0.0, 0.9, 1.0),
    'rubber_red':  ('#9c5238', 0.0, 0.95, 1.0),
    'rubber_gray': ('#6d7074', 0.0, 0.95, 1.0),
    'grass':       ('#4d7738', 0.0, 1.0, 1.0),
    'wood':        ('#8a623a', 0.0, 0.8, 1.0),
    'wood_dark':   ('#4b3424', 0.0, 0.8, 1.0),
    'metal':       ('#4a4d52', 0.8, 0.4, 1.0),
    'roof':        ('#2a2b2d', 0.0, 0.95, 1.0),
    'red':         ('#cf1f1f', 0.0, 0.5, 1.0),
    'door':        ('#8c9197', 0.5, 0.5, 1.0),
    'louver':      ('#6f7479', 0.5, 0.6, 1.0),
    'trans_brown': ('#5b4034', 0.0, 0.85, 1.0),
    'mesh_green':  ('#2f5a3c', 0.3, 0.6, 0.28),
    'slide':       ('#e0b020', 0.0, 0.4, 1.0),
    'flag_blue':   ('#0057b7', 0.0, 0.6, 1.0),
    'flag_yellow': ('#ffd700', 0.0, 0.6, 1.0),
    'flag_az':     ('#00b5e2', 0.0, 0.6, 1.0),
    'flag_green':  ('#509e2f', 0.0, 0.6, 1.0),
    'tree':        ('#2f5a34', 0.0, 1.0, 1.0),
    'white_line':  ('#d8d8d8', 0.0, 0.9, 1.0),
    # --- добавлено для двора, соседних построек и детализации ---
    'pavers_red':  ('#8c6a60', 0.0, 0.9, 1.0),
    'granite':     ('#8a4f45', 0.1, 0.35, 1.0),   # красный гранит крылец и цоколя
    'brick_red':   ('#8e4a36', 0.0, 0.9, 1.0),
    'brick_light': ('#b8a78a', 0.0, 0.9, 1.0),    # силикатный/жёлтый кирпич
    'sand':        ('#c9b48a', 0.0, 1.0, 1.0),
    'corr_brown':  ('#5a3a30', 0.4, 0.55, 1.0),   # профнастил (забор, будка)
    'garage_green': ('#5f9e8c', 0.4, 0.55, 1.0),
    'garage_gray': ('#8f969c', 0.4, 0.55, 1.0),
    'siding':      ('#e6e0cf', 0.0, 0.6, 1.0),
    'red_wall':    ('#93463b', 0.0, 0.85, 1.0),
    'bin_green':   ('#26372f', 0.0, 0.6, 1.0),
    'rust_roof':   ('#7a4b36', 0.3, 0.7, 1.0),
    'green_plast': ('#6f9a86', 0.0, 0.85, 1.0),
    'pipe_yellow': ('#e3b417', 0.2, 0.5, 1.0),
    'glass_mid':   ('#3a4a5c', 0.6, 0.08, 1.0),
    'curtain':     ('#b9ac94', 0.1, 0.3, 1.0),
    'sill':        ('#a9adb2', 0.6, 0.4, 1.0),
    'lasercut':    ('#5b3a2e', 0.4, 0.5, 1.0),
    'bark':        ('#4a3a2e', 0.0, 1.0, 1.0),
    'crown':       ('#56703e', 0.0, 1.0, 1.0),
    'locker':      ('#3c3f44', 0.3, 0.5, 1.0),
    'black_metal': ('#1e1f22', 0.7, 0.45, 1.0),
    'rubber_mat':  ('#7d3a2c', 0.0, 0.95, 1.0),
    # --- исторический дом вул. Старокозацька, 71 (по фото) ---
    'brick_hist':  ('#a65a3e', 0.0, 0.9, 1.0),    # красно-оранжевый кирпич фасадов
    'stucco_cream': ('#d8c49e', 0.0, 0.8, 1.0),   # кремовые пояса, руст, наличники
    'paint_turq':  ('#7cc7b9', 0.0, 0.85, 1.0),   # бирюзовая покраска тыла
    'paint_olive': ('#7e8d66', 0.0, 0.9, 1.0),    # облезлая зелёная покраска тыла
    'sheet_green': ('#1e4c3f', 0.4, 0.55, 1.0),   # тёмно-зелёная обшивка закрытого балкона
    'plaster_patch': ('#cdd5d6', 0.0, 0.9, 1.0),  # остатки штукатурки срезанных комнат
    'roof_redpaint': ('#b0443a', 0.3, 0.6, 1.0),  # перекрашенный участок кровли
    'tile_red':    ('#9a3c36', 0.1, 0.5, 1.0),    # красная плитка цоколя
}
MATS = {}

# Текстуры: материал -> (вид, (размер плитки по u, по v) в метрах). Генерируются процедурно
# (numpy) в ./textures и через UV-развёртку «по миру» попадают и в рендер, и в GLB.
TEX = {
    'brown': ('plaster', (2.5, 2.5)), 'tan': ('plaster', (2.5, 2.5)), 'taupe': ('plaster', (2.5, 2.5)),
    'white': ('plaster', (2.5, 2.5)), 'dark': ('plaster', (2.5, 2.5)), 'crown_y': ('plaster', (2.5, 2.5)),
    'crown_b': ('plaster', (2.5, 2.5)), 'trans_brown': ('plaster', (2.5, 2.5)),
    'concrete': ('concrete', (3.0, 3.0)), 'green_plast': ('plaster', (2.5, 2.5)),
    'red_wall': ('concrete', (3.0, 3.0)),
    'stone': ('blocks', (2.4, 2.4)), 'stone_light': ('blocks', (2.4, 2.4)),
    'pavers': ('pavers', (1.6, 1.6)), 'pavers_red': ('pavers_mix', (1.6, 1.6)),
    'asphalt': ('asphalt', (5.0, 5.0)), 'roof': ('roof', (8.0, 8.0)),
    'granite': ('granite', (0.8, 0.8)), 'brick_red': ('brick', (1.04, 1.2)),
    'brick_light': ('brick', (1.04, 1.2)), 'sand': ('sand', (3.0, 3.0)),
    'corr_brown': ('corrugated', (1.0, 1.0)), 'garage_green': ('corrugated', (1.0, 1.0)),
    'garage_gray': ('corrugated', (1.0, 1.0)), 'siding': ('siding', (1.0, 1.0)),
    'rust_roof': ('corrugated', (1.0, 1.0)), 'rubber_red': ('rubber', (2.0, 2.0)),
    'rubber_gray': ('rubber', (2.0, 2.0)), 'rubber_mat': ('rubber', (2.0, 2.0)),
    'lasercut': ('lasercut', (0.6, 0.6)), 'grass': ('sand', (3.0, 3.0)),
    'brick_hist': ('brick', (1.04, 1.2)), 'stucco_cream': ('plaster', (2.5, 2.5)),
    'paint_turq': ('plaster', (2.5, 2.5)), 'paint_olive': ('concrete', (3.0, 3.0)),
    'sheet_green': ('corrugated', (1.0, 1.0)), 'plaster_patch': ('concrete', (3.0, 3.0)),
    'roof_redpaint': ('corrugated', (1.0, 1.0)), 'tile_red': ('blocks', (0.6, 0.6)),
}
TEX_NORMAL = {'pavers', 'pavers_mix', 'brick', 'blocks', 'corrugated', 'siding'}


# ----------------------------------------------------------------------------
# Процедурные текстуры
# ----------------------------------------------------------------------------
def _np():
    import numpy as np
    return np


def _up(r, N):
    np = _np()
    g = r.shape[0]
    idx = np.arange(N) * g / N
    i0 = np.floor(idx).astype(int)
    f = idx - i0
    f = f * f * (3 - 2 * f)
    i1 = (i0 + 1) % g
    a = r[i0][:, i0] * (1 - f)[None, :] + r[i0][:, i1] * f[None, :]
    b = r[i1][:, i0] * (1 - f)[None, :] + r[i1][:, i1] * f[None, :]
    return a * (1 - f)[:, None] + b * f[:, None]


def _fbm(N, rng, octs=((4, .5), (8, .25), (16, .15), (32, .1))):
    np = _np()
    out = np.zeros((N, N))
    for g, w in octs:
        out += w * _up(rng.random((g, g)), N)
    return out / sum(w for _, w in octs)


def _hex01(h):
    h = h.lstrip('#')
    return [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]


def _tiles(N, nx, ny, mortar, rng, stagger=True):
    """Кладка/плитка: возвращает (высота 0..1, jitter на элемент)."""
    np = _np()
    y, x = np.mgrid[0:N, 0:N]
    ch, cw = N / ny, N / nx
    row = (y // ch).astype(int)
    xs = (x + (row % 2) * (cw / 2 if stagger else 0)) % N
    col = (xs // cw).astype(int)
    lx, ly = xs % cw, y % ch
    d = np.minimum(np.minimum(lx, cw - 1 - lx), np.minimum(ly, ch - 1 - ly))
    jit = rng.random((ny + 1, nx + 1))[row, col]
    h = np.clip((d - mortar) / 2.5, 0, 1)
    return h, jit


def gen_texture(name, kind, base_hex, seed):
    np = _np()
    rng = np.random.default_rng(seed)
    N = 512 if kind in ('pavers', 'pavers_mix', 'brick', 'asphalt', 'blocks') else 256
    base = np.array(_hex01(base_hex))
    grain = rng.random((N, N))
    alpha = np.ones((N, N))
    h = None
    if kind == 'plaster':
        v = 1 + 0.10 * (_fbm(N, rng) - 0.5) + 0.05 * (grain - 0.5)
        col = base[None, None, :] * v[..., None]
    elif kind == 'concrete':
        v = 1 + 0.22 * (_fbm(N, rng) - 0.5) + 0.08 * (grain - 0.5)
        col = base[None, None, :] * v[..., None]
    elif kind in ('pavers', 'pavers_mix'):
        h, jit = _tiles(N, 8, 16, 1.0, rng)
        v = (0.86 + 0.24 * jit) * (0.7 + 0.3 * h) + 0.06 * (grain - 0.5) + 0.08 * (_fbm(N, rng) - 0.5)
        col = base[None, None, :] * v[..., None]
        if kind == 'pavers_mix':
            gray = np.array(_hex01('#8d8e90'))
            m = (jit > 0.55)[..., None]
            col = np.where(m, gray[None, None, :] * v[..., None], col)
        col = np.where((h <= 0)[..., None], col * 0.55, col)
    elif kind == 'brick':
        h, jit = _tiles(N, 4, 16, 2.5, rng)
        mortar = np.array([0.72, 0.70, 0.66])
        v = (0.8 + 0.35 * jit) + 0.08 * (grain - 0.5) + 0.12 * (_fbm(N, rng) - 0.5)
        col = np.where((h <= 0)[..., None], mortar[None, None, :] * (0.9 + 0.1 * grain[..., None]),
                       base[None, None, :] * v[..., None])
    elif kind == 'blocks':
        h, jit = _tiles(N, 2, 4, 1.0, rng)
        v = (0.95 + 0.08 * jit) + 0.06 * (_fbm(N, rng) - 0.5) + 0.03 * (grain - 0.5)
        col = base[None, None, :] * v[..., None]
        col = np.where((h <= 0)[..., None], col * 0.8, col)
    elif kind == 'asphalt':
        v = 0.85 + 0.3 * _fbm(N, rng) + 0.18 * (grain - 0.5)
        sp = rng.random((N, N)) > 0.985
        v = np.where(sp, v * 1.5, v)
        col = base[None, None, :] * v[..., None]
    elif kind == 'roof':
        v = 0.8 + 0.4 * _fbm(N, rng, ((2, .5), (4, .3), (8, .2))) + 0.06 * (grain - 0.5)
        col = base[None, None, :] * v[..., None]
    elif kind == 'granite':
        v = 0.95 + 0.1 * (_fbm(N, rng) - 0.5)
        col = base[None, None, :] * v[..., None]
        r = rng.random((N, N))
        col = np.where((r < 0.12)[..., None], col * 0.45, col)
        col = np.where((r > 0.93)[..., None], np.minimum(col * 1.7, 1.0), col)
    elif kind in ('sand', 'rubber'):
        v = 0.88 + 0.22 * _fbm(N, rng) + 0.2 * (grain - 0.5)
        col = base[None, None, :] * v[..., None]
    elif kind == 'corrugated':
        x = np.arange(N)[None, :].repeat(N, 0)
        prof = 0.5 + 0.5 * np.sin(2 * math.pi * 5 * x / N)
        h = prof
        v = 0.8 + 0.25 * prof + 0.05 * (grain - 0.5)
        col = base[None, None, :] * v[..., None]
    elif kind == 'siding':
        y = np.arange(N)[:, None].repeat(N, 1)
        prof = (y % (N / 5)) / (N / 5)
        h = prof
        v = 0.85 + 0.2 * prof
        col = base[None, None, :] * v[..., None]
    elif kind == 'lasercut':
        y, x = np.mgrid[0:N, 0:N]
        c = N / 4
        lx, ly = (x % c) - c / 2, (y % c) - c / 2
        hole = ((np.abs(lx) + np.abs(ly)) < c * 0.33) & ((lx ** 2 + ly ** 2) > (c * 0.09) ** 2)
        hole |= ((lx ** 2 + ly ** 2) < (c * 0.06) ** 2)
        alpha = np.where(hole, 0.0, 1.0)
        col = base[None, None, :] * (0.95 + 0.1 * grain[..., None])
    else:
        col = base[None, None, :] * np.ones((N, N, 1))
    col = np.clip(col, 0, 1)
    rgba = np.concatenate([col, alpha[..., None]], axis=2).astype(np.float32)
    tex_dir = os.path.join(OUT_DIR, 'textures')
    os.makedirs(tex_dir, exist_ok=True)
    img = bpy.data.images.new('tex_' + name, N, N, alpha=True)
    img.pixels.foreach_set(rgba.ravel())
    img.filepath_raw = os.path.join(tex_dir, name + '.png')
    img.file_format = 'PNG'
    img.save()
    nimg = None
    if kind in TEX_NORMAL and h is not None:
        k = 3.0
        dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * k
        dy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * k
        n = np.stack([-dx, -dy, np.ones_like(h)], axis=2)
        n /= np.linalg.norm(n, axis=2, keepdims=True)
        nr = np.concatenate([(n + 1) / 2, np.ones((N, N, 1))], axis=2).astype(np.float32)
        nimg = bpy.data.images.new('nrm_' + name, N, N, alpha=False)
        try:
            nimg.colorspace_settings.name = 'Non-Color'
        except Exception:
            pass
        nimg.pixels.foreach_set(nr.ravel())
        nimg.filepath_raw = os.path.join(tex_dir, name + '_n.png')
        nimg.file_format = 'PNG'
        nimg.save()
    return img, nimg


def make_materials():
    for name, (hx, metal, rough, alpha) in MAT_DEFS.items():
        m = bpy.data.materials.new('baku_' + name)
        try:
            m.use_nodes = True
        except Exception:
            pass
        nt = m.node_tree
        bsdf = None
        if nt is not None:
            for n in nt.nodes:
                if n.type == 'BSDF_PRINCIPLED':
                    bsdf = n
            if bsdf is None:
                nt.nodes.clear()
                bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
                out = nt.nodes.new('ShaderNodeOutputMaterial')
                nt.links.new(bsdf.outputs[0], out.inputs[0])
            col = srgb(hx) + [1.0]
            bsdf.inputs['Base Color'].default_value = col
            bsdf.inputs['Metallic'].default_value = metal
            bsdf.inputs['Roughness'].default_value = rough
            if name in TEX:
                try:
                    img, nimg = gen_texture(name, TEX[name][0], hx, zlib.crc32(name.encode()) % 10000)
                    tn = nt.nodes.new('ShaderNodeTexImage')
                    tn.image = img
                    nt.links.new(tn.outputs['Color'], bsdf.inputs['Base Color'])
                    if TEX[name][0] == 'lasercut':
                        nt.links.new(tn.outputs['Alpha'], bsdf.inputs['Alpha'])
                        alpha = 0.99
                    if nimg is not None:
                        tnn = nt.nodes.new('ShaderNodeTexImage')
                        tnn.image = nimg
                        nm = nt.nodes.new('ShaderNodeNormalMap')
                        nm.inputs['Strength'].default_value = 0.8
                        nt.links.new(tnn.outputs['Color'], nm.inputs['Color'])
                        nt.links.new(nm.outputs['Normal'], bsdf.inputs['Normal'])
                except Exception as ex:
                    print('WARN: текстура', name, ex)
            if alpha < 1.0:
                if name not in TEX:
                    bsdf.inputs['Alpha'].default_value = alpha
                for attr, val in (('surface_render_method', 'BLENDED'), ('blend_method', 'BLEND')):
                    try:
                        setattr(m, attr, val)
                    except Exception:
                        pass
        m.diffuse_color = srgb(hx) + [alpha]
        MATS[name] = m


# ----------------------------------------------------------------------------
# Сборщик геометрии
# ----------------------------------------------------------------------------
def newell(pts):
    n = Vector((0, 0, 0))
    for i in range(len(pts)):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        n.x += (a.y - b.y) * (a.z + b.z)
        n.y += (a.z - b.z) * (a.x + b.x)
        n.z += (a.x - b.x) * (a.y + b.y)
    return n


class MB:
    def __init__(self, name):
        self.name = name
        self.v, self.f, self.m, self.uv = [], [], [], []
        self.mats, self.mi = [], {}
        self.dz = 0.0

    def mat(self, name):
        if name not in self.mi:
            if name not in MATS:
                raise KeyError('нет материала ' + name)
            self.mi[name] = len(self.mats)
            self.mats.append(name)
        return self.mi[name]

    def face(self, pts, mat, hint=None):
        pts = [Vector((p[0], p[1], p[2] + self.dz)) for p in pts]
        nrm = newell(pts)
        if hint is not None and nrm.dot(Vector(hint)) < 0:
            pts.reverse()
            nrm = -nrm
        i = len(self.v)
        self.v.extend(pts)
        self.f.append(tuple(range(i, i + len(pts))))
        self.m.append(self.mat(mat))
        # UV «по миру»: горизонтальные грани — по (x, y), вертикальные — вдоль стены и по z
        su, sv = TEX[mat][1] if mat in TEX else (3.0, 3.0)
        ln = nrm.length
        if ln < 1e-12 or abs(nrm.z) / ln > 0.7:
            self.uv.extend((p.x / su, p.y / sv) for p in pts)
        else:
            hx, hy = -nrm.y, nrm.x
            hl = math.hypot(hx, hy) or 1.0
            hx, hy = hx / hl, hy / hl
            self.uv.extend(((p.x * hx + p.y * hy) / su, p.z / sv) for p in pts)

    def box(self, a, b, mat, skip=()):
        x0, x1 = sorted((a[0], b[0]))
        y0, y1 = sorted((a[1], b[1]))
        z0, z1 = sorted((a[2], b[2]))
        if x1 - x0 < 1e-5 or y1 - y0 < 1e-5 or z1 - z0 < 1e-5:
            return
        f = self.face
        if 'z-' not in skip:
            f([(x0, y0, z0), (x0, y1, z0), (x1, y1, z0), (x1, y0, z0)], mat)
        if 'z+' not in skip:
            f([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], mat)
        if 'y-' not in skip:
            f([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], mat)
        if 'y+' not in skip:
            f([(x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1)], mat)
        if 'x-' not in skip:
            f([(x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1)], mat)
        if 'x+' not in skip:
            f([(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)], mat)

    def build(self, parent):
        me = bpy.data.meshes.new(self.name)
        me.from_pydata([tuple(v) for v in self.v], [], self.f)
        for n in self.mats:
            me.materials.append(MATS[n])
        me.polygons.foreach_set('material_index', self.m)
        uvl = me.uv_layers.new(name='UVMap')
        # вершины граней не общие, поэтому порядок петель совпадает с порядком вершин
        lv = [0] * len(me.loops)
        me.loops.foreach_get('vertex_index', lv)
        flat = []
        for vi in lv:
            flat.extend(self.uv[vi])
        uvl.data.foreach_set('uv', flat)
        me.update()
        ob = bpy.data.objects.new(self.name, me)
        bpy.context.scene.collection.objects.link(ob)
        ob.parent = parent
        return ob


class Fr:
    """Плоскость фасада: x — вдоль стены (слева направо, если смотреть снаружи),
    z — вверх, d — глубина внутрь здания (отрицательная = выступ наружу)."""

    def __init__(self, mb, p0, p1):
        self.mb = mb
        self.o = Vector((p0[0], p0[1], 0))
        d = Vector((p1[0] - p0[0], p1[1] - p0[1], 0))
        self.L = d.length
        self.X = d.normalized()
        self.N = Vector((self.X.y, -self.X.x, 0))
        self.Z = Vector((0, 0, 1))

    def P(self, x, z, d=0.0):
        return self.o + self.X * x + self.Z * z - self.N * d

    def H(self, hx, hz, hd):
        return self.X * hx + self.Z * hz - self.N * hd

    def quad(self, x0, z0, x1, z1, d, mat):
        if x1 - x0 < 1e-4 or z1 - z0 < 1e-4:
            return
        self.mb.face([self.P(x0, z0, d), self.P(x1, z0, d), self.P(x1, z1, d), self.P(x0, z1, d)], mat)

    def poly(self, pts, mat, hint):
        self.mb.face([self.P(*p) for p in pts], mat, self.H(*hint))

    def box(self, x0, x1, z0, z1, d0, d1, mat, skip=()):
        self.mb.box(self.P(x0, z0, d0), self.P(x1, z1, d1), mat, skip)


# ----------------------------------------------------------------------------
# Элементы фасада
# ----------------------------------------------------------------------------
def hsh(*a):
    """Детерминированное псевдослучайное число 0..1 по координатам."""
    s = 0.0
    for i, v in enumerate(a):
        s += v * (12.9898 + 31.7 * i)
    x = math.sin(s) * 43758.5453
    return x - math.floor(x)


def pick_glass(fr, x, z):
    r = hsh(fr.o.x + x * 1.37, fr.o.y + x * 0.71, z)
    if r < 0.14:
        return 'curtain'
    if r < 0.38:
        return 'glass_mid'
    return 'glass_dark'


def c_window(fr, x0, x1, z0, z1, wall, ww, wh, sill, depth=0.2, glass='glass_dark',
             frame='frame_dark', panes=2, reveal=None, transom=False, ledge=True):
    if glass == 'glass_dark':
        glass = pick_glass(fr, (x0 + x1) / 2, z0)
    ww = min(ww, (x1 - x0) - 0.3)
    wh = min(wh, (z1 - z0) - sill - 0.12)
    if ww < 0.2 or wh < 0.2:
        fr.quad(x0, z0, x1, z1, 0, wall)
        return
    cx = (x0 + x1) / 2
    a, b = cx - ww / 2, cx + ww / 2
    c = z0 + sill
    d = c + wh
    fr.quad(x0, z0, x1, c, 0, wall)
    fr.quad(x0, d, x1, z1, 0, wall)
    fr.quad(x0, c, a, d, 0, wall)
    fr.quad(b, c, x1, d, 0, wall)
    rv = reveal or wall
    fr.poly([(a, c, 0), (a, c, depth), (a, d, depth), (a, d, 0)], rv, (1, 0, 0))
    fr.poly([(b, c, 0), (b, c, depth), (b, d, depth), (b, d, 0)], rv, (-1, 0, 0))
    fr.poly([(a, c, 0), (b, c, 0), (b, c, depth), (a, c, depth)], rv, (0, 1, 0))
    fr.poly([(a, d, 0), (b, d, 0), (b, d, depth), (a, d, depth)], rv, (0, -1, 0))
    fr.quad(a, c, b, d, depth, glass)
    fw = 0.06
    e = depth - 0.015
    fr.quad(a, c, b, c + fw, e, frame)
    fr.quad(a, d - fw, b, d, e, frame)
    fr.quad(a, c + fw, a + fw, d - fw, e, frame)
    fr.quad(b - fw, c + fw, b, d - fw, e, frame)
    for i in range(1, panes):
        xm = a + ww * i / panes
        fr.quad(xm - fw / 2, c + fw, xm + fw / 2, d - fw, e, frame)
    if transom:
        zt = c + wh * 0.62
        fr.quad(a + fw, zt - fw / 2, b - fw, zt + fw / 2, e, frame)
    if ledge and sill > 0.3:
        fr.box(a - 0.04, b + 0.04, c - 0.04, c, -0.07, depth, 'sill', skip=('z-',))


def ac_unit(fr, x, z):
    """Наружный блок кондиционера на стене (x — левый край)."""
    fr.box(x, x + 0.8, z, z + 0.55, -0.3, 0, 'white')
    fr.quad(x + 0.08, z + 0.07, x + 0.52, z + 0.48, -0.305, 'louver')
    fr.box(x + 0.05, x + 0.75, z - 0.05, z, -0.35, 0, 'metal')


def balcony(fr, x0, x1, zf, out=1.1, style='solid', slab='white', h=1.05):
    fr.box(x0, x1, zf - 0.18, zf, -out, 0, slab)
    if style == 'solid':
        fr.box(x0, x1, zf, zf + h, -out, -out + 0.1, 'white')
        fr.box(x0, x0 + 0.1, zf, zf + h, -out + 0.1, 0, 'white')
        fr.box(x1 - 0.1, x1, zf, zf + h, -out + 0.1, 0, 'white')
    elif style == 'glass':
        fr.box(x0, x1, zf + 0.06, zf + h, -out, -out + 0.03, 'glass_rail')
        fr.box(x0, x0 + 0.03, zf + 0.06, zf + h, -out + 0.03, 0, 'glass_rail')
        fr.box(x1 - 0.03, x1, zf + 0.06, zf + h, -out + 0.03, 0, 'glass_rail')
        fr.box(x0, x1, zf + h, zf + h + 0.05, -out - 0.01, -out + 0.05, 'metal')
    else:  # bars
        t = 0.04
        fr.box(x0, x1, zf + h, zf + h + 0.05, -out, -out + 0.05, 'metal')
        fr.box(x0, x1, zf + 0.08, zf + 0.12, -out, -out + t, 'metal')
        fr.box(x0, x0 + 0.05, zf + h, zf + h + 0.05, -out + 0.05, 0, 'metal')
        fr.box(x1 - 0.05, x1, zf + h, zf + h + 0.05, -out + 0.05, 0, 'metal')
        n = max(2, int((x1 - x0) / 0.16))
        for i in range(n + 1):
            x = x0 + (x1 - x0 - t) * i / n
            fr.box(x, x + t, zf, zf + h, -out, -out + t, 'metal', skip=('z-', 'z+'))
        for xs in (x0, x1 - t):
            for j in range(1, 6):
                dd = -out + (out) * j / 6
                fr.box(xs, xs + t, zf, zf + h, dd, dd + t, 'metal', skip=('z-', 'z+'))


def c_loggia(fr, x0, x1, z0, z1, wall, depth=1.4, parapet='solid', inner=None, ph=1.1, lintel=0.3,
             edge='panel_gray'):
    inner = inner or wall
    zt = z1 - lintel
    fr.quad(x0, zt, x1, z1, 0, wall if parapet == 'solid' else edge)
    if parapet == 'solid':
        fr.box(x0, x1, z0, z0 + ph, 0, 0.12, 'white', skip=('z-',))
    else:
        fr.quad(x0, z0, x1, z0 + 0.3, 0, edge)
        fr.box(x0, x1, z0 + 0.3, z0 + ph, 0.0, 0.03, 'glass_rail', skip=('z-',))
        fr.box(x0, x1, z0 + ph, z0 + ph + 0.05, -0.02, 0.05, 'metal')
    fr.poly([(x0, z0, 0), (x0, z0, depth), (x0, zt, depth), (x0, zt, 0)], inner, (1, 0, 0))
    fr.poly([(x1, z0, 0), (x1, z0, depth), (x1, zt, depth), (x1, zt, 0)], inner, (-1, 0, 0))
    fr.poly([(x0, z0 + 0.03, 0), (x1, z0 + 0.03, 0), (x1, z0 + 0.03, depth), (x0, z0 + 0.03, depth)],
            'concrete', (0, 1, 0))
    fr.poly([(x0, zt, 0), (x1, zt, 0), (x1, zt, depth), (x0, zt, depth)], 'white', (0, -1, 0))
    fr.quad(x0, z0, x1, zt, depth, inner)
    gw = min(2.6, (x1 - x0) - 0.8)
    if gw > 0.5:
        cx = (x0 + x1) / 2
        fr.quad(cx - gw / 2, z0 + 0.1, cx + gw / 2, min(z0 + 2.35, zt - 0.05), depth - 0.02, 'glass_dark')
        fr.quad(cx - 0.03, z0 + 0.1, cx + 0.03, min(z0 + 2.35, zt - 0.05), depth - 0.035, 'frame_dark')


def c_glass(fr, x0, x1, z0, z1, spandrel='panel_gray', glass='glass_blue', sp=0.8, n=2, mull='frame_dark'):
    fr.quad(x0, z0, x1, z0 + sp, 0, spandrel)
    fr.quad(x0, z0 + sp, x1, z1, 0, glass)
    e, fw = -0.02, 0.06
    for i in range(n):
        xm = x0 + (x1 - x0) * i / n
        fr.quad(xm - fw / 2, z0 + sp, xm + fw / 2, z1, e, mull)
    fr.quad(x0, z0 + sp - fw / 2, x1, z0 + sp + fw / 2, e, mull)
    zt = z0 + sp + (z1 - z0 - sp) * 0.72
    fr.quad(x0, zt - fw / 2, x1, zt + fw / 2, e, mull)


def arch_half(xc, a, zs, n=8, k=1.3):
    if k <= 1.0:   # полуциркульная арка
        return [(xc - a * math.cos(math.pi / 2 * i / n), zs + a * math.sin(math.pi / 2 * i / n))
                for i in range(n + 1)]
    R = k * a
    cxl = xc - a + R
    th_ap = math.acos((a - R) / R)
    pts = []
    for i in range(n + 1):
        th = math.pi + (th_ap - math.pi) * i / n
        pts.append((cxl + R * math.cos(th), zs + R * math.sin(th)))
    return pts


def c_arch(fr, x0, x1, z0, z1, wall, aw, spring, sill=0.0, depth=0.35, glass='glass_dark',
           frame='frame_dark', trim=None, k=1.3):
    cx = (x0 + x1) / 2
    a = aw / 2
    zs = z0 + spring
    Lh = arch_half(cx, a, zs, k=k)
    apex = Lh[-1][1]
    zs0 = z0 + sill
    fr.quad(x0, z0, x1, zs0, 0, wall)
    fr.quad(x0, zs0, cx - a, zs, 0, wall)
    fr.quad(cx + a, zs0, x1, zs, 0, wall)
    for i in range(len(Lh) - 1):
        (xa, za), (xb, zb) = Lh[i], Lh[i + 1]
        fr.poly([(x0, za, 0), (xa, za, 0), (xb, zb, 0), (x0, zb, 0)], wall, (0, 0, -1))
        fr.poly([(2 * cx - xa, za, 0), (x1, za, 0), (x1, zb, 0), (2 * cx - xb, zb, 0)], wall, (0, 0, -1))
    fr.quad(x0, apex, x1, z1, 0, wall)
    out = [(cx - a, zs0)] + Lh + [(2 * cx - x, z) for (x, z) in reversed(Lh[:-1])] + [(cx + a, zs0)]
    fr.poly([(x, z, depth) for x, z in out], glass, (0, 0, -1))
    zc = (zs0 + apex) / 2
    for i in range(len(out)):
        (xa, za), (xb, zb) = out[i], out[(i + 1) % len(out)]
        hint = (cx - (xa + xb) / 2, zc - (za + zb) / 2, 0)
        if abs(hint[0]) + abs(hint[1]) < 1e-6:
            hint = (0, 1, 0)
        fr.poly([(xa, za, 0), (xb, zb, 0), (xb, zb, depth), (xa, za, depth)], trim or wall, hint)
    e = depth - 0.02
    fr.quad(cx - a, zs - 0.05, cx + a, zs + 0.05, e, frame)
    fr.quad(cx - 0.05, zs0, cx + 0.05, apex - 0.1, e, frame)
    if aw > 2.4:
        fr.quad(cx - a / 2 - 0.04, zs0, cx - a / 2 + 0.04, zs, e, frame)
        fr.quad(cx + a / 2 - 0.04, zs0, cx + a / 2 + 0.04, zs, e, frame)
    # тонкий светлый наличник вокруг арки
    if trim:
        t = 0.14
        for i in range(len(Lh) - 1):
            (xa, za), (xb, zb) = Lh[i], Lh[i + 1]
            for sgn in (1, -1):
                xa2, xb2 = (xa, xb) if sgn == 1 else (2 * cx - xa, 2 * cx - xb)
                ox = -t * sgn
                fr.poly([(xa2, za, -0.03), (xb2, zb, -0.03), (xb2 + ox * 0.6, zb + t, -0.03),
                         (xa2 + ox, za + t * 0.3, -0.03)], trim, (0, 0, -1))


def draw_cell(fr, x0, x1, z0, z1, code, wall, k, o):
    h = z1 - z0
    if code == 'X':
        return
    if code in ('D', 'K') and k < o.get('d_from', 0):
        code = 'W'          # нижний этаж над стилобатом — без балконов
    if code in ('W', 'K') and o.get('ac') and hsh(fr.o.x + x0, fr.o.y + x1, k) < o['ac'] and h < 4.2:
        ac_unit(fr, x1 - 0.95 if code == 'W' else x0 + 0.15, z0 + (0.35 if code == 'W' else 1.6))
    if code == 'B':
        fr.quad(x0, z0, x1, z1, 0, wall)
    elif code == 'W':
        if h > 4.2:
            c_window(fr, x0, x1, z0, z1, wall, 1.9, 2.6, 0.9, panes=2)
        else:
            c_window(fr, x0, x1, z0, z1, wall, 1.5, 1.6, 0.85, transom=True)
    elif code == 'K':
        # широкий балкон дворового фасада: два проёма и сплошное белое ограждение,
        # часть балконов остеклена жильцами
        xm = (x0 + x1) / 2
        c_window(fr, x0, xm, z0, z1, wall, 1.2, 2.25, 0.1)
        c_window(fr, xm, x1, z0, z1, wall, 1.6, 1.55, 0.8, transom=True, ledge=False)
        out = o.get('kout', 1.3)
        balcony(fr, x0 + 0.1, x1 - 0.1, z0, out=out, style='solid', slab='white', h=1.1)
        if hsh(fr.o.x + x0 * 0.3, fr.o.y + x1 * 0.7, k * 1.1) < o.get('kglaze', 0.25) and h < 4.2:
            gz0, gz1 = z0 + 1.1, z1 - 0.2
            fr.quad(x0 + 0.1, gz0, x1 - 0.1, gz1, -out + 0.02, 'glass_mid')
            fr.box(x0 + 0.1, x0 + 0.2, gz0, gz1, -out, -0.05, 'white')
            fr.box(x1 - 0.2, x1 - 0.1, gz0, gz1, -out, -0.05, 'white')
            nm = max(2, int((x1 - x0) / 1.1))
            for i in range(1, nm):
                xx = x0 + 0.1 + (x1 - x0 - 0.2) * i / nm
                fr.quad(xx - 0.03, gz0, xx + 0.03, gz1, -out + 0.01, 'white')
    elif code == 'w':
        c_window(fr, x0, x1, z0, z1, wall, 0.9, 1.6, 0.85, panes=1)
    elif code == 'V':
        c_window(fr, x0, x1, z0, z1, wall, 2.3, 1.6, 0.85, panes=3)
    elif code == 'D':
        c_window(fr, x0, x1, z0, z1, wall, 1.7, 2.3, 0.1)
        st = o.get('bstyle', 'solid')
        balcony(fr, x0 + 0.2, x1 - 0.2, z0, out=o.get('bout', 1.1), style=st,
                slab='white' if st == 'solid' else 'panel_gray')
    elif code == 'L':
        c_loggia(fr, x0, x1, z0, z1, wall, parapet='solid', inner=o.get('linner', 'taupe'))
    elif code == 'O':
        c_loggia(fr, x0, x1, z0, z1, wall, parapet='glass', inner=o.get('oinner', 'brown'), depth=1.5,
                 edge=o.get('spandrel', 'panel_gray'))
    elif code == 'G':
        c_glass(fr, x0, x1, z0, z1, spandrel=o.get('spandrel', 'panel_gray'), glass=o.get('glass', 'glass_blue'))
    elif code == 'P':
        c_glass(fr, x0, x1, z0, z1, spandrel=o.get('spandrel', 'panel_gray'), glass=o.get('glass', 'glass_blue'))
        balcony(fr, x0 + 0.1, x1 - 0.1, z0, out=o.get('pout', 1.3), style='glass', slab='panel_gray')
    elif code == 'S':
        c_window(fr, x0, x1, z0, z1, wall, 1.0, 1.05, 1.0, panes=1, frame='white')
    elif code == 's':
        c_window(fr, x0, x1, z0, z1, wall, 0.4, 1.3, 0.5, panes=1, depth=0.25)
    elif code == 't':
        c_window(fr, x0, x1, z0, z1, wall, 1.2, 0.6, 0.95, panes=1)
    elif code == 'E':
        c_window(fr, x0, x1, z0, z1, wall, 1.5, 2.3, 0.0, glass='door', panes=2, depth=0.15)
        cx = (x0 + x1) / 2
        fr.box(cx - 1.3, cx + 1.3, z0 + 2.65, z0 + 2.8, -1.3, 0, 'dark')
    elif code == 'A':
        c_arch(fr, x0, x1, z0, z1, wall, o.get('aw', 3.2), o.get('spring', 2.6), sill=o.get('asill', 0.0),
               trim=o.get('trim', 'stone_light'), k=o.get('ak', 1.3))
    else:
        raise ValueError('неизвестный код ячейки: %r' % code)


def S(spec):
    out = []
    for tok in spec.split():
        c, w = tok.split(':')
        out.append((float(w), c))
    return out


def ev(codes, L):
    if isinstance(codes, str):
        codes = codes.split() if ' ' in codes else list(codes)
    w = L / len(codes)
    return [(w, c) for c in codes]


def fit(seq, L):
    out, x = [], 0.0
    for w, c in seq:
        if x >= L - 1e-6:
            break
        if x + w > L:
            w = L - x
        out.append((w, c))
        x += w
    if x < L - 1e-6:
        out.append((L - x, 'B'))
    return out


def F(rws, seq, wall, **o):
    """Фасадная сетка: rws — список (z0, z1, этаж); seq — список (ширина, код|func(k))."""
    def fn(fr):
        bays = fit(seq, fr.L)
        for z0, z1, k in rws:
            x = 0.0
            wm = wall(k) if callable(wall) else wall
            for w, code in bays:
                c = code(k) if callable(code) else code
                draw_cell(fr, x, x + w, z0, z1, c, wm, k, o)
                x += w
    return fn


def facade(mb, p0, p1, *fns):
    fr = Fr(mb, p0, p1)
    for fn in fns:
        fn(fr)
    return fr


def tier(mb, s0, s1, t0, t1, z0, z1, S_=None, E=None, N=None, W=None, roof=None, bottom=None,
         par='white', par_h=0.9, roof_mat='roof'):
    sides = {'S': ((s0, t0), (s1, t0)), 'E': ((s1, t0), (s1, t1)),
             'N': ((s1, t1), (s0, t1)), 'W': ((s0, t1), (s0, t0))}
    for key, spec in (('S', S_), ('E', E), ('N', N), ('W', W)):
        if spec is None:
            continue
        fr = Fr(mb, *sides[key])
        if isinstance(spec, str):
            fr.quad(0, z0, fr.L, z1, 0, spec)
        else:
            for fn in (spec if isinstance(spec, (list, tuple)) else [spec]):
                fn(fr)
    if bottom:
        mb.face([(s0, t0, z0), (s1, t0, z0), (s1, t1, z0), (s0, t1, z0)], bottom, (0, 0, -1))
    if roof:
        mb.face([(s0, t0, z1), (s1, t0, z1), (s1, t1, z1), (s0, t1, z1)], roof_mat, (0, 0, 1))
        if roof == 'parapet':
            w = 0.25
            mb.box((s0, t0, z1), (s1, t0 + w, z1 + par_h), par, skip=('z-',))
            mb.box((s0, t1 - w, z1), (s1, t1, z1 + par_h), par, skip=('z-',))
            mb.box((s0, t0 + w, z1), (s0 + w, t1 - w, z1 + par_h), par, skip=('z-', 'y-', 'y+'))
            mb.box((s1 - w, t0 + w, z1), (s1, t1 - w, z1 + par_h), par, skip=('z-', 'y-', 'y+'))


def frame_rect(fr, x0, x1, z0, z1, w=0.45, out=0.3, mat='white'):
    fr.box(x0 - w / 2, x1 + w / 2, z0 - w / 2, z0 + w / 2, -out, 0, mat)
    fr.box(x0 - w / 2, x1 + w / 2, z1 - w / 2, z1 + w / 2, -out, 0, mat)
    fr.box(x0 - w / 2, x0 + w / 2, z0 + w / 2, z1 - w / 2, -out, 0, mat, skip=('z-', 'z+'))
    fr.box(x1 - w / 2, x1 + w / 2, z0 + w / 2, z1 - w / 2, -out, 0, mat, skip=('z-', 'z+'))


def half_cyl(mb, cs, ct, R, rws, a0, a1, n, spandrel='panel_gray', glass='glass_blue', sp=0.8, white_rows=()):
    for ri, (z0, z1, k) in enumerate(rws):
        spm = 'white' if ri in white_rows else spandrel
        for i in range(n):
            th0 = a0 + (a1 - a0) * i / n
            th1 = a0 + (a1 - a0) * (i + 1) / n
            p0 = (cs + R * math.cos(th0), ct + R * math.sin(th0))
            p1 = (cs + R * math.cos(th1), ct + R * math.sin(th1))
            tm = (th0 + th1) / 2
            hint = (math.cos(tm), math.sin(tm), 0)
            mb.face([(p0[0], p0[1], z0), (p1[0], p1[1], z0), (p1[0], p1[1], z0 + sp), (p0[0], p0[1], z0 + sp)],
                    spm, hint)
            mb.face([(p0[0], p0[1], z0 + sp), (p1[0], p1[1], z0 + sp), (p1[0], p1[1], z1), (p0[0], p0[1], z1)],
                    glass, hint)
        for i in range(n + 1):
            th = a0 + (a1 - a0) * i / n
            dth = 0.035 / R
            Rm = R + 0.03
            q0 = (cs + Rm * math.cos(th - dth), ct + Rm * math.sin(th - dth))
            q1 = (cs + Rm * math.cos(th + dth), ct + Rm * math.sin(th + dth))
            mb.face([(q0[0], q0[1], z0 + sp), (q1[0], q1[1], z0 + sp), (q1[0], q1[1], z1), (q0[0], q0[1], z1)],
                    'frame_dark', (math.cos(th), math.sin(th), 0))


def half_disc(mb, cs, ct, R, z0, z1, a0, a1, n, mat):
    pts = [(cs + R * math.cos(a0 + (a1 - a0) * i / n), ct + R * math.sin(a0 + (a1 - a0) * i / n))
           for i in range(n + 1)]
    mb.face([(p[0], p[1], z1) for p in pts], mat, (0, 0, 1))
    mb.face([(p[0], p[1], z0) for p in pts], mat, (0, 0, -1))
    for i in range(n):
        p0, p1 = pts[i], pts[i + 1]
        hint = ((p0[0] + p1[0]) / 2 - cs, (p0[1] + p1[1]) / 2 - ct, 0)
        mb.face([(p0[0], p0[1], z0), (p1[0], p1[1], z0), (p1[0], p1[1], z1), (p0[0], p0[1], z1)], mat, hint)


_FONT = None


def get_font():
    global _FONT
    if _FONT is None:
        for path in (r'C:\Windows\Fonts\arialbd.ttf', r'C:\Windows\Fonts\arial.ttf',
                     '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'):
            if os.path.exists(path):
                try:
                    _FONT = bpy.data.fonts.load(path)
                    break
                except Exception:
                    pass
    return _FONT


def add_text(mb, text, origin, X, Up, N, size, extrude, mat):
    """Объёмная надпись: origin — центр базовой линии буквы; X — вправо, Up — вверх, N — на зрителя."""
    try:
        cu = bpy.data.curves.new('tmp_txt', 'FONT')
        cu.body = text
        cu.size = size
        cu.extrude = extrude
        cu.align_x = 'CENTER'
        f = get_font()
        if f:
            cu.font = f
        ob = bpy.data.objects.new('tmp_txt', cu)
        bpy.context.scene.collection.objects.link(ob)
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
        vs = [v.co.copy() for v in me.vertices]
        for p in me.polygons:
            mb.face([origin + X * vs[i].x + Up * vs[i].y + N * vs[i].z for i in p.vertices], mat)
        bpy.data.objects.remove(ob)
        bpy.data.meshes.remove(me)
        bpy.data.curves.remove(cu)
    except Exception as ex:  # надпись не критична
        print('WARN: текст не создан:', ex)


# ============================================================================
#                              Ю Ж Н Ы Й   К О Р П У С
# ============================================================================
SL = 90.0        # длина пластины
SD = 18.0        # глубина пластины
S_SEC = [(0.0, 30.0, 21), (30.0, 62.0, 22), (62.0, 90.0, 23)]   # секции: s0, s1, этажность
S_GT = 20        # верхний этаж «стеклянной» зоны
S_BT = 7         # верхний этаж коричневой зоны
CS0, CS1, CT0, CT1 = 0.0, 20.0, 18.0, 42.0     # секция с аркой вдоль улицы
C_N = 20
ARCH_T0, ARCH_T1 = 31.5, 38.0                  # проезд сквозь здание
ARCH_H = ZS(3)                                 # 1-й и 2-й этажи отсутствуют


def build_south(mb):
    yard_wall = lambda k: 'brown' if k == 1 else 'tan'

    # ---------------- стилобат (1-й этаж) ----------------
    tier(mb, 0, SL, 0, SD, 0, S_F1,
         S_=F(rows(ZS, 1, 1), ev('A' * 18, SL), 'stone', aw=3.4, spring=2.5),
         W=F(rows(ZS, 1, 1), ev('AAAA', SD), 'stone', aw=3.0, spring=2.6),
         roof='flat', roof_mat='concrete')
    mb.box((-0.2, -0.2, S_F1), (SL, 0.05, S_F1 + 0.7), 'stone')
    mb.box((-0.2, 0.05, S_F1), (0.05, SD, S_F1 + 0.5), 'stone')
    mb.box((-0.12, -0.12, 0.0), (SL, 0.0, 0.5), 'stone_light')     # цоколь

    # ---------------- коричневая зона (2–7) ----------------
    tier(mb, 0, SL, 1.2, SD, ZS(2), ZS(S_BT + 1),
         S_=F(rows(ZS, 2, S_BT), ev('W D W W D W'.split() * 5, SL), 'brown', bstyle='solid', d_from=3),
         W=F(rows(ZS, 2, S_BT), S('W:2.8 D:3.2 W:2.8 D:3.2 B:4.8'), 'brown', bstyle='glass', d_from=3))

    # ---------------- стеклянная зона (8–20) ----------------
    codes = ['G'] * 30
    for i in (6, 9, 12, 13, 16, 19, 22, 25, 26):
        codes[i] = 'O'
    codes[3] = lambda k: 'P' if k <= 17 else 'G'
    seqG = [(3.0, c) for c in codes]
    zg0, zg1 = ZS(S_BT + 1), ZS(S_GT + 1)
    tier(mb, 0, SL, 0, SD, zg0, zg1,
         S_=F(rows(ZS, S_BT + 1, S_GT), seqG, 'panel_gray'),
         W=F(rows(ZS, S_BT + 1, S_GT), ev('G G G O G G', SD), 'panel_gray'),
         roof='flat', bottom='white')
    frS = Fr(mb, (0, 0), (SL, 0))
    frS.box(0, SL, zg0 - 0.3, zg0 + 0.35, -0.3, 0, 'white')
    for (a, b, f0, f1) in [
            (9, 21, 8, 14), (21, 30, 8, 11), (21, 30, 11, 17), (9, 21, 14, 21), (21, 30, 17, 21),
            (30, 42, 8, 17), (42, 51, 8, 11), (42, 51, 11, 14), (42, 63, 14, 21), (30, 42, 17, 21),
            (51, 63, 8, 14), (63, 72, 8, 11), (63, 81, 11, 17), (72, 90, 8, 11), (81, 90, 11, 21),
            (63, 81, 17, 21)]:
        frame_rect(frS, a, b, ZS(f0), ZS(f1))
    frW = Fr(mb, (0, SD), (0, 0))
    frW.box(0, SD, zg0 - 0.3, zg0 + 0.35, -0.3, 0, 'white')
    frame_rect(frW, 0.2, 9.0, ZS(8), ZS(15))
    frame_rect(frW, 0.2, 9.0, ZS(15), ZS(21))

    # ---------------- тёмные верхние этажи ----------------
    for i, (a, b, n) in enumerate(S_SEC):
        if n <= S_GT:
            continue
        s0 = a + (0.8 if i == 0 else 0.0)
        s1 = b - (0.8 if i == len(S_SEC) - 1 else 0.0)
        nb = max(1, int(round((s1 - s0) / 3.0)))
        wface = F(rows(ZS, S_GT + 1, n), ev('S' * 6, SD - 0.8), 'dark') if i == 0 else 'dark'
        eface = F(rows(ZS, S_GT + 1, n), ev('S' * 6, SD - 0.8), 'dark') if i == len(S_SEC) - 1 else \
            (None if S_SEC[i + 1][2] >= n else 'dark')
        tier(mb, s0, s1, 0.8, SD, zg1, ZS(n + 1),
             S_=F(rows(ZS, S_GT + 1, n), ev('S' * nb, s1 - s0), 'dark'),
             W=wface, E=eface, roof='parapet', par='dark')
        # надстройки на кровле
        cx = (s0 + s1) / 2
        mb.box((cx - 4, 8, ZS(n + 1)), (cx + 3, 14, ZS(n + 1) + 3.0), 'panel_light', skip=('z-',))
        mb.box((cx + 6, 5, ZS(n + 1)), (cx + 8.5, 7, ZS(n + 1) + 1.4), 'metal', skip=('z-',))

    # ---------------- ЮЗ угол: стеклянные объёмы ----------------
    tier(mb, -1.3, 8.5, -1.3, 9.5, ZS(8), ZS(17),
         S_=F(rows(ZS, 8, 16), ev('GGG', 9.8), 'panel_gray'),
         W=F(rows(ZS, 8, 16), ev('GGGG', 10.8), 'panel_gray'),
         N='panel_gray', E='panel_gray', roof='flat', roof_mat='white', bottom='white')
    k0, k1 = 18, 21
    tier(mb, -2.2, 7.0, -2.2, 8.5, ZS(k0), ZS(k1 + 1),
         S_=F(rows(ZS, k0, k1), ev('GGG', 9.2), 'panel_light', spandrel='panel_light'),
         W=F(rows(ZS, k0, k1), ev('GGGG', 10.7), 'panel_light', spandrel='panel_light'),
         N='panel_light', E='panel_light', roof='parapet', par='white', bottom='white')
    f = Fr(mb, (-2.2, -2.2), (7.0, -2.2))
    frame_rect(f, 0.25, 8.95, ZS(k0) + 0.25, ZS(k1 + 1) - 0.25, w=0.5, out=0.35)
    f = Fr(mb, (-2.2, 8.5), (-2.2, -2.2))
    frame_rect(f, 0.25, 10.45, ZS(k0) + 0.25, ZS(k1 + 1) - 0.25, w=0.5, out=0.35)

    # ---------------- дворовый (северный) фасад пластины ----------------
    def lim(code, n):
        return lambda k: code if k <= n else 'X'

    def sec(spec, n):
        return [(w, lim(c, n)) for (w, c) in S(spec)]
    n1, n2, n3 = S_SEC[0][2], S_SEC[1][2], S_SEC[2][2]
    up = (sec('W:3.3 K:3.4 W:3.3', n3) + [(14.0, 'X')] + sec('W:4 K:4', n3) + sec('W:3 W:3', n2)
          + [(14.0, 'X')] + sec('W:4 K:4.5', n2) + sec('W:3.5 W:3 K:3', n1) + [(20.0, 'X')])
    gr = S('W:3.3 E:3.4 W:3.3 X:14 W:4 E:4 W:3 W:3 X:14 W:4 W:4.5 E:3.5 W:3 W:3 X:20')
    facade(mb, (SL, SD), (0, SD), F(rows(ZS, 1, 1), gr, 'taupe'), F(rows(ZS, 2, n3), up, 'tan', ac=0.18))
    # над секцией с аркой (выше её кровли) — глухая стена
    facade(mb, (CS1, SD), (0, SD), F([(ZS(C_N + 1) + 0.0, ZS(n1 + 1), 0)], S('B:20'), 'dark'))
    # ризалиты во двор
    for (a, b, n) in ((66.0, 80.0, n3), (38.0, 52.0, n2)):
        tier(mb, a, b, SD, SD + 1.8, 0, ZS(n + 1),
             N=[F(rows(ZS, 1, 1), S('W:2.5 E:4.5 W:4.5 W:2.5'), 'taupe'),
                F(rows(ZS, 2, n), S('W:2.5 K:4.5 K:4.5 W:2.5'), 'tan', ac=0.18)],
             E=[F([(0, S_F1, 1)], S('B:1.8'), 'taupe'), F([(S_F1, ZS(n + 1), 2)], S('B:1.8'), 'tan')],
             W=[F([(0, S_F1, 1)], S('B:1.8'), 'taupe'), F([(S_F1, ZS(n + 1), 2)], S('B:1.8'), 'tan')],
             roof='flat')

    # ---------------- восточный торец ----------------
    e_seq = S('B:2.5 W:3 W:3 B:2.2 W:3 W:3 B:1.3')
    facade(mb, (SL, 0), (SL, SD), F(rows(ZS, 1, 1), e_seq, 'brown'))
    facade(mb, (SL, 1.2), (SL, SD), F(rows(ZS, 2, S_BT), S('B:1.3 W:3 W:3 B:2.2 W:3 W:3 B:1.3'), 'tan'))
    facade(mb, (SL, 0), (SL, SD), F(rows(ZS, S_BT + 1, S_GT), e_seq, 'tan'))

    # ---------------- секция с аркой (вдоль улицы) ----------------
    # 1–2 этажи по обе стороны проезда
    tier(mb, CS0, CS1, CT0, ARCH_T0, 0, ARCH_H,
         W=[F(rows(ZS, 1, 1), ev('AAA', ARCH_T0 - CT0), 'stone', aw=3.0, spring=2.6),
            F(rows(ZS, 2, 2), ev('W W W', ARCH_T0 - CT0), 'brown')],
         E=[F(rows(ZS, 1, 1), S('B:1 E:3 W:3 W:3 B:3.5'), 'taupe'),
            F(rows(ZS, 2, 2), S('B:1 W:3 K:4.5 W:3 B:2'), 'tan')],
         N='brown')
    tier(mb, CS0, CS1, ARCH_T1, CT1, 0, ARCH_H,
         W=[F(rows(ZS, 1, 1), ev('A', CT1 - ARCH_T1), 'stone', aw=2.6, spring=2.8),
            F(rows(ZS, 2, 2), ev('W', CT1 - ARCH_T1), 'brown')],
         E=[F(rows(ZS, 1, 1), ev('W', CT1 - ARCH_T1), 'taupe'),
            F(rows(ZS, 2, 2), ev('W', CT1 - ARCH_T1), 'tan')],
         S_='brown')
    mb.box((-0.2, CT0, S_F1), (0.05, ARCH_T0, S_F1 + 0.5), 'stone')
    mb.box((-0.2, ARCH_T1, S_F1), (0.05, CT1, S_F1 + 0.5), 'stone')
    # портал проезда
    mb.box((-0.3, ARCH_T0 - 0.6, 0), (0.0, ARCH_T0, ARCH_H), 'stone')
    mb.box((-0.3, ARCH_T1, 0), (0.0, ARCH_T1 + 0.6, ARCH_H), 'stone')
    mb.box((-0.3, ARCH_T0 - 0.6, ARCH_H - 0.7), (0.3, ARCH_T1 + 0.6, ARCH_H + 0.1), 'stone')
    mb.box((CS1 - 0.3, ARCH_T0, ARCH_H - 0.6), (CS1 + 0.1, ARCH_T1, ARCH_H), 'white')
    # 3–16 этажи
    zc0, zc1 = ZS(3), ZS(17)
    tier(mb, CS0, CS1, CT0, CT1, zc0, zc1,
         W=F(rows(ZS, 3, 16), ev('W D W W D W W D'.split(), CT1 - CT0), 'brown', bstyle='bars'),
         E=F(rows(ZS, 3, 16), S('B:1 W:3 K:4.5 W:3 W:3 K:4.5 W:3 B:2'), 'tan', ac=0.18),
         bottom='white')
    # «башня» 17–20
    zt = ZS(C_N + 1)
    tier(mb, CS0 - 0.3, CS1, CT0, CT1, zc1, zt,
         W=[F([(zc1, zt - 2.4, 17)], S('B:2.6 A:4.4 B:2.8 A:4.4 B:2.8 A:4.4 B:2.6'), 'crown_y',
              aw=3.0, spring=6.0, asill=1.0, trim='white'),
            F([(zt - 2.4, zt, 20)], ev('s' * 12, CT1 - CT0), 'crown_y')],
         E=F(rows(ZS, 17, C_N), S('B:1 W:3 K:4.5 W:3 W:3 K:4.5 W:3 B:2'), 'crown_y'),
         S_='crown_y', N='crown_y', roof='parapet', par='crown_y', par_h=1.2, bottom='white')
    mb.box((-0.6, CT0, zc1 - 0.25), (CS0 - 0.3, CT1, zc1 + 0.3), 'crown_y')
    mb.box((-0.6, CT0 - 0.0, zt + 0.6), (CS1 + 0.3, CT1, zt + 1.2 + 0.05), 'crown_y', skip=('z+', 'z-'))
    mb.box((6, 24, zt), (13, 30, zt + 3.0), 'panel_light', skip=('z-',))

    # ---------------- вывеска «БАКУ» ----------------
    fw = Fr(mb, (0, SD), (0, 1.2))
    for i, ch in enumerate('БАКУ'):
        add_text(mb, ch, fw.P(14.4, 17.2 - i * 2.95, -0.06), fw.X, fw.Z, fw.N, 2.6, 0.06, 'red')
    zf = 20.6
    fw.quad(13.0, zf + 0.35, 14.2, zf + 0.7, -0.08, 'flag_blue')
    fw.quad(13.0, zf, 14.2, zf + 0.35, -0.08, 'flag_yellow')
    fw.quad(14.6, zf + 0.47, 15.8, zf + 0.7, -0.08, 'flag_az')
    fw.quad(14.6, zf + 0.23, 15.8, zf + 0.47, -0.08, 'red')
    fw.quad(14.6, zf, 15.8, zf + 0.23, -0.08, 'flag_green')

    # гранитный цоколь дворовых фасадов
    mb.box((CS1, SD, 0), (SL, SD + 0.06, 0.55), 'granite', skip=('z-',))
    mb.box((CS1, CT0, 0), (CS1 + 0.06, ARCH_T0, 0.55), 'granite', skip=('z-',))
    mb.box((CS1, ARCH_T1, 0), (CS1 + 0.06, CT1, 0.55), 'granite', skip=('z-',))
    # колонны проезда со стороны двора и ворота со стороны улицы
    for tc in (33.6, 35.9):
        mb.box((CS1 - 2.2, tc - 0.35, 0), (CS1 - 1.5, tc + 0.35, ARCH_H), 'taupe')
        mb.box((CS1 - 2.25, tc - 0.4, 0), (CS1 - 1.45, tc + 0.4, 0.6), 'granite')
    zg = 2.4
    mb.box((0.25, ARCH_T0, zg - 0.06), (0.32, ARCH_T1, zg), 'black_metal')
    mb.box((0.25, ARCH_T0, 0.08), (0.32, ARCH_T1, 0.14), 'black_metal')
    nb = int((ARCH_T1 - ARCH_T0) / 0.15)
    for i in range(nb + 1):
        tt = ARCH_T0 + (ARCH_T1 - ARCH_T0 - 0.03) * i / nb
        mb.box((0.26, tt, 0.02), (0.31, tt + 0.03, zg + (0.15 if i % 2 else 0.0)), 'black_metal',
               skip=('z-',))

    # цоколь под рельеф
    for (a, b, c, d) in ((0, SL, 0, SD), (CS0, CS1, CT0, ARCH_T0), (CS0, CS1, ARCH_T1, CT1)):
        mb.box((a, c, -3.0), (b, d, 0.0), 'concrete', skip=('z+',))


# ============================================================================
#                            С Е В Е Р Н Ы Й   К О Р П У С
# ============================================================================
BS1, BT0, BT1 = 23.0, 42.0, 78.0       # секция Б (средняя)
B_N = 20
B_BT = 9                               # верх коричневой зоны секции Б
AS1, AT0, AT1 = 30.0, 78.0, 113.0      # секция А (угловая)
A_N = 23
A_BT = 6                               # верх коричневой зоны секции А
A_OV = 1.2                             # вынос верхнего объёма над улицей
CR_S0, CR_T0 = 13.0, 94.0              # угловая «башня»
CR_K0 = 20                             # этаж, с которого начинается «башня»
CR_H_ARCH, CR_H_TOP = 15.2, 5.2        # высота арочного яруса и верхнего пояса
CYL_T, CYL_R, CYL_K0, CYL_K1 = 108.0, 4.5, 11, 19


def build_north(mb):
    zp = ZN(3)                          # верх стилобата (1-й + технический)

    # ======================= секция Б =======================
    tier(mb, 0, BS1, BT0, BT1, 0, zp,
         W=F([(0, zp, 1)], ev('A' * 8, BT1 - BT0), 'stone', aw=3.2, spring=3.2), roof='flat', roof_mat='concrete')
    tier(mb, 0.8, BS1, BT0, BT1, zp, ZN(B_BT + 1),
         W=F(rows(ZN, 3, B_BT), ev('W D W W D W W D W W D W'.split(), BT1 - BT0), 'brown', bstyle='bars', d_from=4))
    codes = 'G O G G P G O G G O G G'.split()
    zb0, zb1 = ZN(B_BT + 1), ZN(B_N)
    tier(mb, -0.4, BS1, BT0, BT1, zb0, zb1,
         W=F(rows(ZN, B_BT + 1, B_N - 1), ev(codes, BT1 - BT0), 'panel_gray'), roof='flat', bottom='white')
    fr = Fr(mb, (-0.4, BT1), (-0.4, BT0))
    fr.box(0, fr.L, zb0 - 0.3, zb0 + 0.35, -0.3, 0, 'white')
    for (a, b, f0, f1) in [(0, 12, 10, 14), (12, 24, 10, 17), (24, 36, 10, 13), (0, 12, 14, 20),
                           (12, 24, 17, 20), (24, 36, 13, 20)]:
        frame_rect(fr, a, b, ZN(f0), ZN(f1))
    tier(mb, 0.6, BS1, BT0, BT1, zb1, ZN(B_N + 1),
         W=F(rows(ZN, B_N, B_N), ev('S' * 12, BT1 - BT0), 'dark'), S_='dark', N='dark',
         roof='parapet', par='dark')
    mb.box((8, 56, ZN(B_N + 1)), (15, 63, ZN(B_N + 1) + 3.0), 'panel_light', skip=('z-',))
    mb.box((16, 48, ZN(B_N + 1)), (19, 50.5, ZN(B_N + 1) + 1.4), 'metal', skip=('z-',))
    # дворовый фасад Б
    facade(mb, (BS1, BT0), (BS1, BT1),
           F(rows(ZN, 1, 1), S('B:1 W:3 E:4 B:2 X:12 W:3 W:4.5 W:3 B:3.5'), 'brown'),
           F(rows(ZN, 2, 2), S('B:1 t:3 t:4 B:2 X:12 t:3 t:4.5 t:3 B:3.5'), 'brown'),
           F(rows(ZN, 3, B_N), S('B:1 W:3 K:4 B:2 X:12 W:3 K:4.5 W:3 B:3.5'), 'tan', ac=0.18))
    # открытая часть южного торца Б (секция с аркой у́же на 3 м)
    facade(mb, (CS1, BT0), (BS1, BT0),
           F([(0, zp, 1)], [(BS1 - CS1, 'B')], 'brown'), F([(zp, zb1, 3)], [(BS1 - CS1, 'B')], 'tan'))
    side = [F([(0, zp, 1)], S('B:1.8'), 'brown'), F([(zp, ZN(B_N + 1), 3)], S('B:1.8'), 'taupe')]
    tier(mb, BS1, BS1 + 1.8, 52, 64, 0, ZN(B_N + 1),
         E=[F(rows(ZN, 1, 1), S('W:3 E:6 W:3'), 'brown'), F(rows(ZN, 2, 2), S('t:3 t:6 t:3'), 'brown'),
            F(rows(ZN, 3, B_N), S('W:3 K:6 W:3'), 'tan', ac=0.18)],
         S_=side, N=side, roof='flat')

    # ======================= секция А =======================
    tier(mb, 0, AS1, AT0, AT1, 0, zp,
         W=F([(0, zp, 1)], ev('A' * 7, AT1 - AT0), 'stone', aw=3.4, spring=3.1),
         N=F([(0, zp, 1)], ev('A' * 6, AS1), 'stone', aw=3.4, spring=3.1),
         roof='flat', roof_mat='concrete')
    # парапет стилобата вдоль улиц (Б + А)
    mb.box((-0.2, BT0, zp), (0.1, AT1 + 0.2, zp + 0.7), 'stone')
    mb.box((0.1, AT1 - 0.1, zp), (AS1, AT1 + 0.2, zp + 0.7), 'stone')
    mb.box((-0.12, BT0, 0.0), (0.0, AT1 + 0.12, 0.5), 'stone_light')
    mb.box((0.0, AT1, 0.0), (AS1, AT1 + 0.12, 0.5), 'stone_light')

    # 3–6: коричневая зона со стороны улицы
    za0, za1 = ZN(A_BT + 1), ZN(A_N)          # низ и верх серо-белого объёма (7..22)
    tier(mb, 0.8, AS1, AT0, AT1, zp, za0,
         W=F(rows(ZN, 3, A_BT), ev('W D W W D W W D W W W'.split(), AT1 - AT0), 'brown', bstyle='bars', d_from=4))
    # северный фасад: восточная часть — коричневая до «башни», западная — стекло
    facade(mb, (AS1, AT1), (CR_S0, AT1),
           F(rows(ZN, 3, CR_K0 - 1), S('W:2.8 D:3 W:2.7 W:2.7 D:3 W:2.8'), 'brown', bstyle='bars', d_from=4))
    facade(mb, (CR_S0, AT1), (0.8, AT1), F(rows(ZN, 3, A_BT), ev('W W D W', CR_S0 - 0.8), 'brown', bstyle='bars', d_from=4))
    facade(mb, (CR_S0, AT1), (-A_OV, AT1),
           F(rows(ZN, A_BT + 1, CR_K0 - 1), S('G:3.5 G:3.5 G:3.5 O:3.7'), 'panel_gray'))

    # 7–22: серо-белый объём, нависающий над улицей
    def cyl_code(k):
        return 'X' if k >= CYL_K0 else 'G'
    seqW = ([(0.5, 'B')] + [(3.0, cyl_code)] * 3 + [(0.5, 'B')]
            + ev('G O G G P G O G'.split(), 25.0))
    tier(mb, -A_OV, AS1, AT0, AT1, za0, za1,
         W=F(rows(ZN, A_BT + 1, A_N - 1), seqW, 'panel_light'), roof='flat', bottom='white')
    fr = Fr(mb, (-A_OV, AT1), (-A_OV, AT0))
    fr.box(0, fr.L, za0 - 0.3, za0 + 0.35, -0.3, 0, 'white')
    for (a, b, f0, f1) in [(10, 16.25, 7, 11), (16.25, 22.5, 7, 10), (22.5, 35, 7, 12), (10, 16.25, 11, 15),
                           (16.25, 22.5, 10, 14), (22.5, 28.75, 12, 16), (28.75, 35, 12, 17),
                           (10, 22.5, 15, 19), (16.25, 22.5, 14, 15), (22.5, 28.75, 16, 20),
                           (28.75, 35, 17, 23), (10, 22.5, 19, 23), (22.5, 28.75, 20, 23)]:
        frame_rect(fr, a, b, ZN(f0), ZN(f1))
    # цилиндрический эркер у СЗ угла + балконы под ним
    rws = rows(ZN, CYL_K0, CYL_K1)
    half_cyl(mb, -A_OV, CYL_T, CYL_R, rws, math.pi / 2, 3 * math.pi / 2, 14, white_rows=(0, 3))
    half_disc(mb, -A_OV, CYL_T, CYL_R + 0.35, ZN(CYL_K0) - 0.45, ZN(CYL_K0), math.pi / 2, 3 * math.pi / 2, 14,
              'white')
    half_disc(mb, -A_OV, CYL_T, CYL_R + 0.35, ZN(CYL_K1 + 1) - 0.05, ZN(CYL_K1 + 1) + 0.4, math.pi / 2,
              3 * math.pi / 2, 14, 'white')
    xa, xb = AT1 - (CYL_T + 3.6), AT1 - (CYL_T - 3.6)
    balcony(fr, xa, xb, ZN(7), out=2.6, style='solid', slab='white')
    for k in (8, 9, 10):
        balcony(fr, xa, xb, ZN(k), out=2.6, style='glass', slab='panel_gray')
    # ступенчатые стеклянные объёмы на северном фасаде
    for (s0, s1, k0, k1, out) in [(2.0, 7.5, 8, 11, 1.3), (3.5, 10.0, 12, 15, 1.7),
                                  (5.0, 12.0, 16, 20, 2.1), (6.0, 13.6, 21, 23, 2.5)]:
        nb = max(2, int(round((s1 - s0) / 2.4)))
        tier(mb, s0, s1, AT1 - 2.0, AT1 + out, ZN(k0), ZN(k1 + 1),
             N=F(rows(ZN, k0, k1), ev('G' * nb, s1 - s0), 'frame_dark', spandrel='glass_blue'),
             W='dark', E='dark', roof='flat', roof_mat='dark', bottom='dark')
    # 23-й этаж: тёмный
    z24 = ZN(A_N + 1)
    tier(mb, -0.6, AS1, AT0, CR_T0, za1, z24,
         W=F(rows(ZN, A_N, A_N), ev('S' * 5, CR_T0 - AT0), 'dark'), S_='dark', roof='parapet', par='dark')
    tier(mb, -0.6, CR_S0, CR_T0, 103.0, za1, z24,
         W=F(rows(ZN, A_N, A_N), ev('S' * 3, 103.0 - CR_T0), 'dark'), roof='parapet', par='dark')
    mb.box((16, 82, z24), (24, 89, z24 + 3.0), 'panel_light', skip=('z-',))
    # светло-серый объём на СЗ углу (20–23) с синей рамой
    kb0, kb1 = 20, A_N
    bs0, bs1, bt0, bt1 = -A_OV - 0.5, 11.0, 103.0, AT1 + 1.5
    tier(mb, bs0, bs1, bt0, bt1, ZN(kb0), ZN(kb1 + 1),
         W='panel_light', N=F(rows(ZN, kb0, kb1), S('B:1.2 w:2 B:1.5 W:3 B:1 w:2 B:2'), 'panel_light'),
         E='panel_light', S_='panel_light', roof='parapet', par='panel_light', bottom='white')
    f = Fr(mb, (bs0, bt1), (bs0, bt0))
    gx0, gx1, gz0, gz1 = 1.2, f.L - 1.2, ZN(kb0) + 1.0, ZN(kb1 + 1) - 1.0
    f.quad(gx0, gz0, gx1, gz1, -0.05, 'glass_blue')
    for i in range(1, 5):
        xm = gx0 + (gx1 - gx0) * i / 5
        f.quad(xm - 0.03, gz0, xm + 0.03, gz1, -0.07, 'frame_dark')
    for kk in range(kb0 + 1, kb1 + 1):
        f.quad(gx0, ZN(kk) - 0.03, gx1, ZN(kk) + 0.03, -0.07, 'frame_dark')
    frame_rect(f, gx0, gx1, gz0, gz1, w=0.3, out=0.15, mat='blue_frame')

    # угловая бежевая «башня»
    zc0 = ZN(CR_K0)
    zc1 = zc0 + CR_H_ARCH
    zc2 = zc1 + CR_H_TOP
    cs1, ct1 = AS1 + 0.3, AT1 + 0.3
    ln, le = cs1 - CR_S0, ct1 - CR_T0
    arch = dict(aw=3.3, spring=10.0, asill=1.2, trim='white')
    tier(mb, CR_S0, cs1, CR_T0, ct1, zc0, zc2,
         N=[F([(zc0, zc1, 20)], S('B:2.2 A:4.2 B:4.5 A:4.2 B:2.2'), 'crown_b', **arch),
            F([(zc1, zc2, 23)], ev('s' * 9, ln), 'crown_b')],
         E=[F([(zc0, zc1, 20)], S('B:2.5 A:4.2 B:5.9 A:4.2 B:2.5'), 'crown_b', **arch),
            F([(zc1, zc2, 23)], ev('s' * 10, le), 'crown_b')],
         W=[F([(zc0, zc1, 20)], [(le, 'B')], 'crown_b'), F([(zc1, zc2, 23)], ev('s' * 10, le), 'crown_b')],
         S_=[F([(zc0, zc1, 20)], [(ln, 'B')], 'crown_b'), F([(zc1, zc2, 23)], ev('s' * 9, ln), 'crown_b')],
         roof='parapet', par='crown_b', par_h=1.0, bottom='white')
    for zz, hh in ((zc0 - 0.35, 0.7), (zc1 - 0.3, 0.6)):
        mb.box((CR_S0 - 0.3, CR_T0 - 0.3, zz), (cs1 + 0.3, ct1 + 0.3, zz + hh), 'crown_b')
    # венчающий карниз — кольцом, чтобы не закрывать кровлю
    c0, c1, c2, c3, zz = CR_S0 - 0.3, cs1 + 0.3, CR_T0 - 0.3, ct1 + 0.3, zc2 + 0.45
    for (a, b) in (((c0, c2), (c1, c2 + 0.55)), ((c0, c3 - 0.55), (c1, c3)),
                   ((c0, c2 + 0.55), (c0 + 0.55, c3 - 0.55)), ((c1 - 0.55, c2 + 0.55), (c1, c3 - 0.55))):
        mb.box((a[0], a[1], zz), (b[0], b[1], zz + 0.6), 'crown_b')
    mb.box((18, 100, zc2), (25, 107, zc2 + 0.9), 'panel_light', skip=('z-',))

    # восточный (дворовый) фасад А
    facade(mb, (AS1, AT0), (AS1, AT1),
           F(rows(ZN, 1, 1), S('B:2 W:3 E:4 W:3 W:3 B:2 W:3 E:4 W:3 W:3 B:5'), 'brown'),
           F(rows(ZN, 2, 2), S('B:2 t:3 t:4 t:3 t:3 B:2 t:3 t:4 t:3 t:3 B:5'), 'brown'),
           F(rows(ZN, 3, CR_K0 - 1), S('B:2 W:3 K:4 W:3 W:3 B:2 W:3 K:4 W:3 W:3 B:5'), 'tan', ac=0.18))
    facade(mb, (AS1, AT0), (AS1, CR_T0),
           F(rows(ZN, CR_K0, A_N - 1), S('B:2 W:3 K:4 W:3 W:3 B:1'), 'tan'),
           F(rows(ZN, A_N, A_N), ev('S' * 5, CR_T0 - AT0), 'dark'))
    # южный фасад выступа А (виден из двора) и стена над кровлей секции Б
    facade(mb, (BS1, AT0), (AS1, AT0),
           F(rows(ZN, 1, 1), S('B:1 E:3 B:3'), 'brown'), F(rows(ZN, 2, 2), S('B:1 t:3 B:3'), 'brown'),
           F(rows(ZN, 3, A_N - 1), ev('WW', AS1 - BS1), 'brown'))
    facade(mb, (-A_OV, AT0), (BS1, AT0), F([(ZN(B_N + 1), za1, 0)], [(BS1 + A_OV, 'B')], 'panel_gray'))
    facade(mb, (-A_OV, AT0), (-0.4, AT0), F([(za0, ZN(B_N + 1), 0)], [(A_OV - 0.4, 'B')], 'panel_gray'))

    for (a, b, c, d) in ((0, BS1, BT0, BT1), (0, AS1, AT0, AT1), (BS1, BS1 + 1.8, 52, 64)):
        mb.box((a, c, -3.0), (b, d, 0.0), 'concrete', skip=('z+',))


# ============================================================================
#                         Д В О Р   И   П О Д С Т А Н Ц И Я
# ============================================================================
def ground(mb, s0, s1, t0, t1, mat, z=0.0):
    mb.face([(s0, t0, z), (s1, t0, z), (s1, t1, z), (s0, t1, z)], mat, (0, 0, 1))


def curb(mb, s0, s1, t0, t1, w=0.15, h=0.15, mat='concrete'):
    mb.box((s0 - w, t0 - w, 0), (s1 + w, t0, h), mat, skip=('z-',))
    mb.box((s0 - w, t1, 0), (s1 + w, t1 + w, h), mat, skip=('z-',))
    mb.box((s0 - w, t0, 0), (s0, t1, h), mat, skip=('z-',))
    mb.box((s1, t0, 0), (s1 + w, t1, h), mat, skip=('z-',))


def seg_points(p0, p1, step):
    d = Vector((p1[0] - p0[0], p1[1] - p0[1]))
    n = max(1, int(round(d.length / step)))
    return [(p0[0] + d.x * i / n, p0[1] + d.y * i / n) for i in range(n + 1)]


def picket_fence(mb, pts, h=0.8, mat='wood_dark', gap=0.3, pw=0.09):
    for a, b in zip(pts[:-1], pts[1:]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        along_s = abs(dx) >= abs(dy)
        for zr in (0.25, h - 0.2):
            if along_s:
                mb.box((min(a[0], b[0]), a[1] - 0.02, zr), (max(a[0], b[0]), a[1] + 0.02, zr + 0.07), mat)
            else:
                mb.box((a[0] - 0.02, min(a[1], b[1]), zr), (a[0] + 0.02, max(a[1], b[1]), zr + 0.07), mat)
        for (x, y) in seg_points(a, b, gap):
            if along_s:
                mb.box((x - pw / 2, y - 0.035, 0.05), (x + pw / 2, y + 0.035, h), mat, skip=('z-',))
            else:
                mb.box((x - 0.035, y - pw / 2, 0.05), (x + 0.035, y + pw / 2, h), mat, skip=('z-',))


def mesh_fence(mb, pts, h=1.9, base=0.3):
    for a, b in zip(pts[:-1], pts[1:]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        along_s = abs(dx) >= abs(dy)
        if along_s:
            mb.box((min(a[0], b[0]), a[1] - 0.12, 0), (max(a[0], b[0]), a[1] + 0.12, base), 'concrete', skip=('z-',))
        else:
            mb.box((a[0] - 0.12, min(a[1], b[1]), 0), (a[0] + 0.12, max(a[1], b[1]), base), 'concrete', skip=('z-',))
        for (x, y) in seg_points(a, b, 2.5):
            mb.box((x - 0.03, y - 0.03, base), (x + 0.03, y + 0.03, base + h), 'metal', skip=('z-',))
        q = [(a[0], a[1], base), (b[0], b[1], base), (b[0], b[1], base + h), (a[0], a[1], base + h)]
        mb.face(q, 'mesh_green')
        mb.face(list(reversed(q)), 'mesh_green')


def play_tower(mb, s, t, w=1.7, hp=1.3, slide_dir=None):
    for (a, b) in ((s, t), (s + w, t), (s, t + w), (s + w, t + w)):
        mb.box((a - 0.06, b - 0.06, 0), (a + 0.06, b + 0.06, hp + 1.5), 'wood', skip=('z-',))
    mb.box((s - 0.06, t - 0.06, hp - 0.08), (s + w + 0.06, t + w + 0.06, hp), 'wood')
    for (p, q) in (((s, t), (s + w, t)), ((s, t + w), (s + w, t + w)), ((s, t), (s, t + w))):
        mb.box((min(p[0], q[0]) - 0.03, min(p[1], q[1]) - 0.03, hp + 0.6),
               (max(p[0], q[0]) + 0.03, max(p[1], q[1]) + 0.03, hp + 0.68), 'wood')
    zr = hp + 1.5
    apex = (s + w / 2, t + w / 2, zr + 0.9)
    o = 0.25
    c = [(s - o, t - o, zr), (s + w + o, t - o, zr), (s + w + o, t + w + o, zr), (s - o, t + w + o, zr)]
    for i in range(4):
        a, b = c[i], c[(i + 1) % 4]
        mid = Vector(((a[0] + b[0]) / 2 - apex[0], (a[1] + b[1]) / 2 - apex[1], 0.6))
        mb.face([a, b, apex], 'wood_dark', mid)
    mb.face(c, 'wood_dark', (0, 0, -1))
    if slide_dir:
        ds, dt = slide_dir
        ln = 2.6
        if ds:
            x0 = s + w if ds > 0 else s
            x1 = x0 + ds * ln
            y0, y1 = t + 0.5, t + 1.2
            q = [(x0, y0, hp), (x1, y0, 0.1), (x1, y1, 0.1), (x0, y1, hp)]
        else:
            y0 = t + w if dt > 0 else t
            y1 = y0 + dt * ln
            x0, x1 = s + 0.5, s + 1.2
            q = [(x0, y0, hp), (x0, y1, 0.1), (x1, y1, 0.1), (x1, y0, hp)]
        mb.face(q, 'slide', (0, 0, 1))
        mb.face(q, 'slide', (0, 0, -1))


def bench(mb, s, t, along_s=True):
    if along_s:
        mb.box((s, t, 0.42), (s + 1.7, t + 0.42, 0.48), 'wood')
        mb.box((s + 0.1, t + 0.05, 0), (s + 0.18, t + 0.37, 0.42), 'metal', skip=('z-',))
        mb.box((s + 1.52, t + 0.05, 0), (s + 1.6, t + 0.37, 0.42), 'metal', skip=('z-',))
    else:
        mb.box((s, t, 0.42), (s + 0.42, t + 1.7, 0.48), 'wood')
        mb.box((s + 0.05, t + 0.1, 0), (s + 0.37, t + 0.18, 0.42), 'metal', skip=('z-',))
        mb.box((s + 0.05, t + 1.52, 0), (s + 0.37, t + 1.6, 0.42), 'metal', skip=('z-',))


def poly_ground(mb, pts, mat, z=0.0):
    mb.face([(p[0], p[1], z) for p in pts], mat, (0, 0, 1))


def rrect(s0, s1, t0, t1, r, n=4):
    """Прямоугольник со скруглёнными углами (против часовой стрелки)."""
    out = []
    for (cx, cy, a0) in ((s1 - r, t0 + r, -90), (s1 - r, t1 - r, 0), (s0 + r, t1 - r, 90), (s0 + r, t0 + r, 180)):
        for i in range(n + 1):
            a = math.radians(a0 + 90 * i / n)
            out.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return out


def platform(mb, pts, z, top='pavers', side='concrete', stripes=False):
    """Приподнятая площадка с бортом: top — покрытие, side — материал борта."""
    poly_ground(mb, pts, top, z)
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    for i in range(len(pts)):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        if math.hypot(b[0] - a[0], b[1] - a[1]) < 1e-6:
            continue
        m = side
        if stripes:
            m = 'slide' if i % 2 == 0 else 'black_metal'
        mb.face([(a[0], a[1], -0.05), (b[0], b[1], -0.05), (b[0], b[1], z), (a[0], a[1], z)], m,
                ((a[0] + b[0]) / 2 - cx, (a[1] + b[1]) / 2 - cy, 0))


def curb_seg(mb, p0, p1, w=0.15, h=0.13):
    (a, b), (c, d) = p0, p1
    if abs(c - a) >= abs(d - b):
        mb.box((min(a, c), b - w / 2, 0), (max(a, c), b + w / 2, h), 'concrete', skip=('z-',))
    else:
        mb.box((a - w / 2, min(b, d), 0), (a + w / 2, max(b, d), h), 'concrete', skip=('z-',))


def frame_of(s, t, n):
    """Fr для стены в точке (s, t) с внешней нормалью n ('+s', '-s', '+t', '-t'); x=0 в точке."""
    nv = {'+s': (1, 0), '-s': (-1, 0), '+t': (0, 1), '-t': (0, -1)}[n]
    X = (-nv[1], nv[0])
    return Fr(None, (s, t), (s + X[0], t + X[1]))


def rail(mb, pts, h=0.95, post=1.2):
    """Металлические перила по ломаной из 3D-точек (z — уровень пола)."""
    for a, b in zip(pts[:-1], pts[1:]):
        pipe(mb, (a[0], a[1], a[2] + h), (b[0], b[1], b[2] + h), 0.025, 'black_metal', n=6)
        L = math.dist(a, b)
        k = max(1, int(L / post))
        for i in range(k + 1):
            f = i / k
            x, y, z = (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f)
            mb.box((x - 0.02, y - 0.02, z), (x + 0.02, y + 0.02, z + h), 'black_metal', skip=('z-',))


def porch(mb, s, t, n, w=3.2, depth=1.6, hgt=0.45, ramp=1):
    """Крыльцо подъезда: гранитная площадка, ступени, пандус вдоль стены, перила."""
    fr = frame_of(s, t, n)
    fr.mb = mb
    x0, x1 = -w / 2, w / 2
    fr.box(x0, x1, 0, hgt, -depth, 0, 'granite', skip=('z-',))
    nst = 3
    sw = 0.3
    for j in range(1, nst):
        zt = hgt * (nst - j) / nst
        fr.box(x0 + 0.4, x1 - 0.4, 0, zt, -depth - sw * j, -depth - sw * (j - 1), 'granite', skip=('z-',))
    # пандус
    rl = 3.8
    rw = 1.2
    if ramp:
        xa = x1 if ramp > 0 else x0
        xb = xa + ramp * rl
        P = fr.P
        q = [P(xa, hgt, -rw), P(xb, 0.02, -rw), P(xb, 0.02, 0), P(xa, hgt, 0)]
        mb.face(q, 'granite', (0, 0, 1))
        mb.face([P(xa, 0, -rw), P(xb, 0.0, -rw), P(xb, 0.02, -rw), P(xa, hgt, -rw)], 'granite', fr.H(0, 0, -1))
        a3 = P(xa, hgt, -rw + 0.05)
        b3 = P(xb, 0.02, -rw + 0.05)
        rail(mb, [tuple(a3), tuple(b3)], h=0.9)
    # перила площадки
    side = x0 if ramp > 0 else x1
    pA = fr.P(side, hgt, -0.05)
    pB = fr.P(side, hgt, -depth + 0.05)
    rail(mb, [tuple(pA), tuple(pB)], h=0.9)


def pipe(mb, a, b, r, mat, n=8):
    a, b = Vector(a), Vector(b)
    d = b - a
    if d.length < 1e-6:
        return
    ax = d.normalized()
    up = Vector((0, 0, 1)) if abs(ax.z) < 0.9 else Vector((1, 0, 0))
    u = ax.cross(up).normalized()
    v = ax.cross(u).normalized()
    ring = [u * math.cos(2 * math.pi * i / n) * r + v * math.sin(2 * math.pi * i / n) * r for i in range(n)]
    for i in range(n):
        p, q = ring[i], ring[(i + 1) % n]
        mb.face([a + p, a + q, b + q, b + p], mat, (p + q))


def pipe_path(mb, pts, r=0.06, mat='pipe_yellow'):
    for a, b in zip(pts[:-1], pts[1:]):
        pipe(mb, a, b, r, mat)


def ico(mb, c, r, mat, sz=1.0):
    """Низкополигональная «сфера» (икосаэдр) — крона дерева."""
    g = (1 + 5 ** 0.5) / 2
    vs = [(-1, g, 0), (1, g, 0), (-1, -g, 0), (1, -g, 0), (0, -1, g), (0, 1, g), (0, -1, -g), (0, 1, -g),
          (g, 0, -1), (g, 0, 1), (-g, 0, -1), (-g, 0, 1)]
    fs = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
          (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
          (8, 6, 7), (9, 8, 1)]
    k = r / math.sqrt(1 + g * g)
    P = [Vector((c[0] + x * k, c[1] + y * k, c[2] + z * k * sz)) for (x, y, z) in vs]
    for f in fs:
        pts = [P[i] for i in f]
        cen = (pts[0] + pts[1] + pts[2]) / 3
        mb.face(pts, mat, cen - Vector(c))


def tree(mb, s, t, h=9.0, r=3.0, seed=0.0):
    pipe(mb, (s, t, 0), (s, t, h * 0.55), 0.18, 'bark', n=6)
    for i in range(3):
        a = 2 * math.pi * (i / 3 + hsh(s, t, seed))
        o = r * 0.45
        ico(mb, (s + o * math.cos(a), t + o * math.sin(a), h * (0.6 + 0.1 * i)), r * (0.75 + 0.2 * hsh(i, s)),
            'crown', 0.9)


def thuja(mb, s, t, h=2.4, r=0.45):
    n = 8
    pipe(mb, (s, t, 0), (s, t, 0.3), 0.05, 'bark', n=5)
    for (z0, z1, rr) in ((0.2, h * 0.55, r), (h * 0.45, h, r * 0.8)):
        ring = [(s + rr * math.cos(2 * math.pi * i / n), t + rr * math.sin(2 * math.pi * i / n), z0) for i in range(n)]
        for i in range(n):
            a, b = ring[i], ring[(i + 1) % n]
            mb.face([a, b, (s, t, z1)], 'tree', ((a[0] + b[0]) / 2 - s, (a[1] + b[1]) / 2 - t, 0.3))
        mb.face(ring, 'tree', (0, 0, -1))


def corr_fence(mb, pts, h=2.5, mat='corr_brown'):
    for a, b in zip(pts[:-1], pts[1:]):
        q = [(a[0], a[1], 0.0), (b[0], b[1], 0.0), (b[0], b[1], h), (a[0], a[1], h)]
        mb.face(q, mat)
        mb.face(list(reversed(q)), mat)
        for (x, y) in seg_points(a, b, 3.0):
            mb.box((x - 0.04, y - 0.04, 0), (x + 0.04, y + 0.04, h + 0.05), 'metal', skip=('z-',))


def palisade(mb, pts, h=2.0, step=0.14):
    for a, b in zip(pts[:-1], pts[1:]):
        for zz in (0.25, h - 0.25):
            pipe(mb, (a[0], a[1], zz), (b[0], b[1], zz), 0.025, 'black_metal', n=4)
        for (x, y) in seg_points(a, b, step):
            mb.box((x - 0.012, y - 0.012, 0), (x + 0.012, y + 0.012, h), 'black_metal', skip=('z-',))
        for (x, y) in seg_points(a, b, 2.5):
            mb.box((x - 0.04, y - 0.04, 0), (x + 0.04, y + 0.04, h + 0.1), 'black_metal', skip=('z-',))


def hip_roof(mb, s0, s1, t0, t1, z, h, mat, ov=0.4):
    s0, s1, t0, t1 = s0 - ov, s1 + ov, t0 - ov, t1 + ov
    if s1 - s0 >= t1 - t0:
        m = (t0 + t1) / 2
        r0, r1 = s0 + (t1 - t0) / 2, s1 - (t1 - t0) / 2
        A, B = (r0, m, z + h), (r1, m, z + h)
        mb.face([(s0, t0, z), (s1, t0, z), B, A], mat, (0, -1, 1))
        mb.face([(s1, t1, z), (s0, t1, z), A, B], mat, (0, 1, 1))
        mb.face([(s0, t1, z), (s0, t0, z), A], mat, (-1, 0, 1))
        mb.face([(s1, t0, z), (s1, t1, z), B], mat, (1, 0, 1))
    else:
        m = (s0 + s1) / 2
        r0, r1 = t0 + (s1 - s0) / 2, t1 - (s1 - s0) / 2
        A, B = (m, r0, z + h), (m, r1, z + h)
        mb.face([(s0, t1, z), (s0, t0, z), A, B], mat, (-1, 0, 1))
        mb.face([(s1, t0, z), (s1, t1, z), B, A], mat, (1, 0, 1))
        mb.face([(s0, t0, z), (s1, t0, z), A], mat, (0, -1, 1))
        mb.face([(s1, t1, z), (s0, t1, z), B], mat, (0, 1, 1))
    mb.face([(s0, t0, z), (s1, t0, z), (s1, t1, z), (s0, t1, z)], mat, (0, 0, -1))


def gable_roof_s(mb, s0, s1, t0, t1, z, h, mat, wall, ov=0.3):
    """Двускатная кровля с коньком вдоль s; фронтоны (стены wall) на торцах s0/s1."""
    m = (t0 + t1) / 2
    mb.face([(s0 - ov, t0 - ov, z), (s1 + ov, t0 - ov, z), (s1 + ov, m, z + h), (s0 - ov, m, z + h)], mat, (0, -1, 1))
    mb.face([(s1 + ov, t1 + ov, z), (s0 - ov, t1 + ov, z), (s0 - ov, m, z + h), (s1 + ov, m, z + h)], mat, (0, 1, 1))
    mb.face([(s0, t0, z), (s0, t1, z), (s0, m, z + h)], wall, (-1, 0, 0))
    mb.face([(s1, t0, z), (s1, t1, z), (s1, m, z + h)], wall, (1, 0, 0))


def swing(mb, s, t, L=3.0):
    for x in (s, s + L):
        for dy in (-0.8, 0.8):
            mb.face([(x - 0.05, t + dy, 0), (x + 0.05, t + dy, 0), (x + 0.05, t, 2.3), (x - 0.05, t, 2.3)], 'metal',
                    (0, -dy, 0.2))
            mb.face([(x + 0.05, t + dy, 0), (x - 0.05, t + dy, 0), (x - 0.05, t, 2.3), (x + 0.05, t, 2.3)], 'metal',
                    (0, dy, -0.2))
    pipe(mb, (s, t, 2.3), (s + L, t, 2.3), 0.05, 'metal')
    for xc in (s + L * 0.3, s + L * 0.7):
        for dx in (-0.22, 0.22):
            mb.box((xc + dx - 0.01, t - 0.01, 0.45), (xc + dx + 0.01, t + 0.01, 2.3), 'black_metal')
        mb.box((xc - 0.25, t - 0.12, 0.42), (xc + 0.25, t + 0.12, 0.47), 'wood')


def build_yard(mb):
    # ---------------- покрытия (z = 0 — уровень дороги) ----------------
    for r in ((CS1, 95.0, SD, 42.0), (BS1, 37.2, 42.0, 78.0), (37.2, 95.0, 42.0, 43.5), (30.0, 37.2, 78.0, 118.0),
              (90.0, 95.0, 0.5, SD)):
        ground(mb, *r, 'pavers', 0.0)
        mb.box((r[0], r[2], -3.0), (r[1], r[3], 0.0), 'concrete', skip=('z+',))
    for r in ((-4.0, CS1, ARCH_T0, ARCH_T1), (CS1, 80.0, 32.0, 41.0), (CS1, 37.6, 22.4, 32.0),
              (80.0, 95.0, 20.0, 43.5), (25.2, 37.2, 41.0, 78.0), (31.6, 37.2, 78.0, 118.0), (90.0, 95.0, 0.5, 20.0)):
        ground(mb, *r, 'asphalt', 0.015)
    mb.box((-4.0, ARCH_T0, -3.0), (0.0, ARCH_T1, 0.0), 'concrete', skip=('z+',))
    # бордюры между асфальтом и плиткой
    for seg in (((37.6, 32.0), (80.0, 32.0)), ((37.2, 41.0), (80.0, 41.0)), ((25.2, 43.5), (25.2, 78.0)),
                ((31.6, 78.0), (31.6, 113.0)), ((80.0, 20.0), (90.0, 20.0)), ((37.6, 22.4), (37.6, 32.0))):
        curb_seg(mb, *seg)
    # лежачий полицейский, люки, решётка водостока у арки
    mb.box((61.5, 32.0, 0), (62.1, 41.0, 0.07), 'slide', skip=('z-',))
    for i in range(6):
        mb.box((61.49, 32.0 + i * 1.5, 0.0), (62.11, 32.75 + i * 1.5, 0.072), 'black_metal', skip=('z-',))
    for (x, y) in ((30.0, 36.0), (50.0, 37.0), (72.0, 35.5), (33.5, 60.0)):
        poly_ground(mb, [(x + 0.35 * math.cos(a * math.pi / 4), y + 0.35 * math.sin(a * math.pi / 4)) for a in range(8)],
                    'metal', 0.025)
    ground(mb, CS1 + 2.6, CS1 + 3.0, ARCH_T0, ARCH_T1, 'black_metal', 0.022)

    # ---------------- крыльца подъездов и входов ----------------
    for (s, t, n, rp) in ((85.0, SD, '+t', 1), (60.0, SD, '+t', 1), (27.75, SD, '+t', 1),
                          (75.25, SD + 1.8, '+t', 1), (47.25, SD + 1.8, '+t', 1),
                          (BS1, 48.0, '+s', -1), (BS1 + 1.8, 58.0, '+s', 1), (AS1, 85.0, '+s', 1),
                          (AS1, 100.0, '+s', -1), (25.5, AT0, '-t', 1)):
        porch(mb, s, t, n, ramp=rp)

    # ---------------- у арки: подпорная терраса, мусорная площадка, будка охраны ----------------
    tz = 0.9
    platform(mb, [(29.8, SD), (37.6, SD), (37.6, 22.4), (29.8, 22.4)], tz, 'pavers', 'red_wall')
    rail(mb, [(29.9, 22.3, tz), (37.5, 22.3, tz), (37.5, SD + 0.1, tz)], h=1.0)
    for j in range(1, 4):   # ступени с торца
        mb.box((37.6, SD + 0.3, 0), (37.6 + 0.3 * (4 - j), SD + 1.6, tz * j / 4), 'granite', skip=('z-',))
    g0, g1, h0, h1 = 29.8, 37.2, 22.6, 25.6
    for (x, y) in ((g0, h0), (g1, h0), (g0, h1), (g1, h1)):
        mb.box((x - 0.05, y - 0.05, 0), (x + 0.05, y + 0.05, 2.45), 'corr_brown', skip=('z-',))
    mb.face([(g0 - 0.2, h0 - 0.2, 2.5), (g1 + 0.2, h0 - 0.2, 2.5), (g1 + 0.2, h1 + 0.3, 2.3), (g0 - 0.2, h1 + 0.3, 2.3)],
            'garage_gray', (0, 0, 1))
    mb.face([(g0 - 0.2, h0 - 0.2, 2.48), (g1 + 0.2, h0 - 0.2, 2.48), (g1 + 0.2, h1 + 0.3, 2.28),
             (g0 - 0.2, h1 + 0.3, 2.28)], 'garage_gray', (0, 0, -1))
    for q in ([(g0, h0, 0.1), (g1, h0, 0.1), (g1, h0, 2.3), (g0, h0, 2.3)],
              [(g0, h0, 0.1), (g0, h1, 0.1), (g0, h1, 2.3), (g0, h0, 2.3)],
              [(g1, h0, 0.1), (g1, h1, 0.1), (g1, h1, 2.3), (g1, h0, 2.3)]):
        mb.face(q, 'lasercut')
        mb.face(list(reversed(q)), 'lasercut')
    for i in range(5):     # контейнеры
        x = g0 + 0.25 + i * 1.45
        mb.box((x, h0 + 0.3, 0.15), (x + 1.3, h0 + 1.35, 1.25), 'bin_green')
        mb.box((x - 0.03, h0 + 0.25, 1.25), (x + 1.33, h0 + 1.4, 1.33), 'bin_green')
        mb.box((x + 0.15, h0 + 0.98, 0.95), (x + 1.15, h0 + 1.36, 1.1), 'red')
    b0, b1, c0, c1 = 38.4, 40.6, 22.8, 24.6
    mb.box((b0, c0, 0), (b1, c1, 2.35), 'corr_brown')
    mb.box((b0 - 0.1, c0 - 0.1, 2.35), (b1 + 0.1, c1 + 0.1, 2.45), 'corr_brown')
    fb = Fr(mb, (b1, c1), (b0, c1))
    fb.box(0.6, 1.5, 1.0, 1.8, -0.03, 0, 'white')
    fb.quad(0.66, 1.06, 1.44, 1.74, -0.035, 'glass_mid')
    fb = Fr(mb, (b1, c0), (b1, c1))
    fb.box(0.4, 1.3, 1.0, 1.8, -0.03, 0, 'white')
    fb.quad(0.46, 1.06, 1.24, 1.74, -0.035, 'glass_mid')
    # приподнятая площадка с жёлто-чёрным бортом у северной колонны проезда
    qr = [(CS1, 42.0)] + [(CS1 + 3.4 * math.sin(math.radians(a)), 42.0 - 3.4 * math.cos(math.radians(a)))
                          for a in range(0, 91, 7)]
    platform(mb, qr, 0.75, 'pavers_red', stripes=True)
    # почтомат
    mb.box((CS1 + 0.05, 38.1, 0), (CS1 + 0.7, 39.4, 2.0), 'locker')
    mb.box((CS1 + 0.7, 38.1, 1.75), (CS1 + 0.72, 39.4, 1.95), 'flag_yellow')

    # ---------------- детская площадка (на подиуме из плитки) ----------------
    pz = 0.35
    pr = rrect(43.0, 66.0, 23.4, 31.0, 1.6)
    platform(mb, pr, pz, 'pavers', 'concrete')
    mb.dz = pz
    fence_pts = rrect(43.3, 65.7, 23.7, 30.7, 1.3, 2)
    # калитки на южной стороне — разрываем ограду
    picket_fence(mb, fence_pts[:3] + [(65.7, 30.7)], h=0.8)
    picket_fence(mb, [(65.7, 30.7), (44.6, 30.7)], h=0.8)
    picket_fence(mb, [(43.3, 30.7), (43.3, 25.0), (43.3 + 1.3, 23.7), (46.5, 23.7)], h=0.8)
    picket_fence(mb, [(49.0, 23.7), (59.5, 23.7)], h=0.8)
    picket_fence(mb, [(62.0, 23.7), (64.4, 23.7), (65.7, 25.0)], h=0.8)
    for (a, b, c, d) in ((51.0, 58.5, 24.6, 29.8), (44.5, 49.0, 25.0, 29.5)):
        ground(mb, a, b, c, d, 'rubber_mat', 0.02)
    play_tower(mb, 53.0, 26.4, slide_dir=(1, 0))
    play_tower(mb, 56.2, 26.4, slide_dir=(0, -1))
    mb.box((54.7, 26.8, 1.22), (56.2, 27.7, 1.3), 'wood')
    for (x, y) in ((52.2, 25.0), (52.2, 29.4)):   # лесенка-шведская стенка
        mb.box((x - 0.04, y - 0.04, 0), (x + 0.04, y + 0.04, 1.9), 'wood', skip=('z-',))
    for j in range(6):
        pipe(mb, (52.2, 25.0, 0.3 * j + 0.3), (52.2, 29.4, 0.3 * j + 0.3), 0.025, 'wood', n=4)
    swing(mb, 45.2, 27.3)
    for i in range(3):                              # спортивные турники
        x = 61.4 + i * 1.3
        hh = 2.5 - 0.3 * i
        for y in (27.4, 29.0):
            mb.box((x - 0.045, y - 0.045, 0), (x + 0.045, y + 0.045, hh), 'black_metal', skip=('z-',))
        pipe(mb, (x, 27.4, hh - 0.05), (x, 29.0, hh - 0.05), 0.03, 'metal', n=6)
    mb.box((61.0, 24.6, 0), (62.6, 25.4, 0.45), 'metal', skip=('z-',))
    bench(mb, 47.0, 24.0)
    bench(mb, 58.0, 30.0)
    bench(mb, 63.6, 24.0)
    mb.box((49.5, 29.2, 0), (50.3, 29.9, 0.55), 'wood', skip=('z-',))  # качалка (упрощённо)
    mb.dz = 0.0
    # овальная площадка из плитки
    st = []
    for i in range(13):
        a = math.radians(-90 + 180 * i / 12)
        st.append((76.0 + 4.25 * math.cos(a), 26.75 + 4.25 * math.sin(a)))
    for i in range(13):
        a = math.radians(90 + 180 * i / 12)
        st.append((72.0 + 4.25 * math.cos(a), 26.75 + 4.25 * math.sin(a)))
    platform(mb, st, 0.3, 'pavers', 'concrete')

    # ---------------- газовая труба по дворовым фасадам ----------------
    zg = S_F1 - 0.35
    o = 0.18
    pipe_path(mb, [(CS1 + o, 30.0, zg), (CS1 + o, SD + o, zg), (38.0 - o, SD + o, zg), (38.0 - o, SD + 1.8 + o, zg),
                   (52.0 + o, SD + 1.8 + o, zg), (52.0 + o, SD + o, zg), (66.0 - o, SD + o, zg),
                   (66.0 - o, SD + 1.8 + o, zg), (80.0 + o, SD + 1.8 + o, zg), (80.0 + o, SD + o, zg),
                   (SL, SD + o, zg), (SL + o, SD + o, zg), (SL + o, SD - 3.0, zg)])
    for x in (36.5, 64.0, 88.5):
        pipe(mb, (x, SD + o, zg), (x, SD + o, 0.9), 0.05, 'pipe_yellow')
        mb.box((x - 0.25, SD + 0.02, 0.6), (x + 0.25, SD + 0.3, 1.1), 'white')
    zn = ZN(3) + 0.3
    pipe_path(mb, [(CS1, 42.0 + o, zn), (BS1 + o, 42.0 + o, zn), (BS1 + o, 52.0 - o, zn), (BS1 + 1.8 + o, 52.0 - o, zn),
                   (BS1 + 1.8 + o, 64.0 + o, zn), (BS1 + o, 64.0 + o, zn), (BS1 + o, AT0 - o, zn),
                   (AS1 + o, AT0 - o, zn), (AS1 + o, AT1, zn)])
    pipe(mb, (BS1 + o, 70.0, zn), (BS1 + o, 70.0, 0.9), 0.05, 'pipe_yellow')

    # ---------------- освещение и туи ----------------
    for (x, y) in ((40.5, 31.6), (68.0, 31.6), (88.0, 42.6), (36.6, 70.0), (36.6, 98.0)):
        mb.box((x - 0.07, y - 0.07, 0), (x + 0.07, y + 0.07, 5.2), 'black_metal', skip=('z-',))
        mb.box((x - 0.35, y - 0.12, 5.1), (x + 0.35, y + 0.12, 5.3), 'black_metal')
        mb.box((x - 0.3, y - 0.1, 5.05), (x + 0.3, y + 0.1, 5.1), 'white')
    for (x, y) in ((50.5, 42.7), (55.5, 42.7), (60.5, 42.7), (65.5, 42.7), (36.6, 56.0), (36.6, 62.0),
                   (36.6, 84.0)):
        mb.box((x - 0.5, y - 0.5, 0), (x + 0.5, y + 0.5, 0.3), 'concrete', skip=('z-',))
        mb.dz = 0.3
        thuja(mb, x, y)
        mb.dz = 0.0


# ============================================================================
#            С О С Е Д Н И Е   П О С Т Р О Й К И   В   К В А Р Т А Л Е
# ============================================================================
TR = (37.6, 47.6, 43.5, 52.0, 4.3)    # трансформаторная подстанция: s0, s1, t0, t1, h


def build_substation(mb):
    s0, s1, t0, t1, h = TR
    mb.box((s0 - 0.1, t0 - 0.1, 0), (s1 + 0.1, t1 + 0.1, 0.35), 'concrete', skip=('z-',))
    mb.box((s0, t0, 0.35), (s1, t1, h), 'trans_brown', skip=('z-', 'z+'))
    mb.box((s0 - 0.3, t0 - 0.3, h), (s1 + 0.3, t1 + 0.3, h + 0.35), 'dark')
    mb.box((s0 - 0.2, t0 - 0.2, h + 0.35), (s1 + 0.2, t1 + 0.2, h + 0.4), 'roof')
    # южный фасад (к дороге): две двустворчатые металлические двери
    fr = Fr(mb, (s0, t0), (s1, t0))
    for x0 in (1.4, 5.8):
        fr.box(x0, x0 + 2.4, 0.35, 2.9, -0.06, 0, 'door')
        fr.quad(x0 + 1.19, 0.35, x0 + 1.21, 2.9, -0.07, 'frame_dark')
        fr.quad(x0 + 0.95, 1.8, x0 + 1.15, 2.0, -0.07, 'flag_yellow')
    # западный фасад (к проезду): две жалюзийные решётки
    fr = Fr(mb, (s0, t1), (s0, t0))
    for x0 in (1.5, 5.2):
        fr.box(x0, x0 + 1.9, 2.6, 3.7, -0.05, 0, 'louver')
        for j in range(7):
            fr.quad(x0 + 0.05, 2.65 + j * 0.15, x0 + 1.85, 2.69 + j * 0.15, -0.06, 'frame_dark')
    mesh_fence(mb, [(s0 - 0.6, t1), (s0 - 0.6, t0 + 1.0)], h=1.8)


def block(mb, s0, s1, t0, t1, h, wall, S_=None, E=None, N=None, W=None, roof='flat', par=0.4,
          roof_mat='roof', z0=0.0):
    tier(mb, s0, s1, t0, t1, z0, h, S_=S_ or wall, E=E or wall, N=N or wall, W=W or wall,
         roof='parapet' if roof == 'flat' else None, par=wall, par_h=par, roof_mat=roof_mat)
    mb.box((s0, t0, -3.0), (s1, t1, z0), 'concrete', skip=('z+',))


# Котлован соседней стройки (оценка по фото 1, 8, 9) и срезанный им тыл дома Старокозацька, 71.
PIT_K0, PIT_K1, PIT_L0, PIT_L1, PIT_DEPTH = 62.0, 90.0, 54.5, 85.5, 4.5
PIT_LEDGE = 2.6      # нижний уступ вдоль северного края котлована (глубина от уровня двора)
PIT_CUT_T = 87.5     # линия среза тыла: подпорная стена террасы и голая стена флигеля


def build_neighbors(mb):
    one = lambda h: [(0.0, h, 1)]
    # --- одноэтажное здание с арочными окнами (вдоль дороги) ---
    block(mb, 47.6, 70.0, 43.5, 51.5, 3.9, 'brick_light',
          S_=F(one(3.9), S('B:2.4 E:1.8 B:1 A:2.4 A:2.4 A:2.4 B:1 E:1.8 A:2.4 A:2.4 B:1 W:1.6 B:1'), 'brick_light',
               aw=1.4, spring=1.9, asill=0.9, ak=1.0, trim='white'))
    block(mb, 47.6, 52.4, 43.5, 51.5, 4.6, 'brick_red',
          S_=F(one(4.6), S('B:1.2 w:1.6 B:2'), 'brick_red'))
    mb.box((49.0, 48.0, 4.6), (49.8, 48.8, 6.0), 'brick_red')
    # --- белый вагончик из сайдинга ---
    block(mb, 70.0, 80.0, 43.8, 48.8, 2.9, 'siding',
          S_=F(one(2.9), S('B:0.8 W:2.2 W:2.2 B:0.8 E:1.6 B:2.4'), 'siding'), roof=None)
    gable_roof_s(mb, 70.0, 80.0, 43.8, 48.8, 2.9, 0.6, 'garage_gray', 'siding')
    # --- гаражи ---
    block(mb, 80.0, 91.0, 43.5, 50.0, 2.8, 'brick_light', par=0.25)
    fg = Fr(mb, (80.0, 43.5), (91.0, 43.5))
    for i, mat in enumerate(('garage_green', 'garage_gray', 'garage_green')):
        x = 0.6 + i * 3.6
        fg.box(x, x + 2.6, 0.0, 2.3, -0.04, 0, mat)
    # --- кирпичная будка с красной дверью ---
    block(mb, 91.0, 95.0, 43.5, 47.5, 2.7, 'brick_red', par=0.2)
    Fr(mb, (91.0, 43.5), (95.0, 43.5)).box(1.4, 2.4, 0, 2.1, -0.04, 0, 'red')

    # --- здание с тремя вентшахтами и кирпичной башней (за рядом построек) ---
    block(mb, 37.6, 61.5, 52.0, 76.0, 7.5, 'brick_light',
          S_=F(one(7.5), S('B:2 W:2 W:2 B:3 W:2 W:2 B:3 W:2 W:2 B:3.9'), 'brick_light'),
          W=F(one(7.5), S('B:3 W:2 B:6 W:2 B:11'), 'brick_light'))
    for x in (46.0, 50.0, 54.0):
        cy = 60.0
        pipe(mb, (x, cy, 7.5), (x, cy, 9.3), 0.8, 'sill', n=8)
        poly_ground(mb, [(x + 0.95 * math.cos(a * math.pi / 4), cy + 0.95 * math.sin(a * math.pi / 4)) for a in range(8)],
                    'metal', 9.3)
    mb.box((40.0, 56.0, 7.5), (44.0, 62.0, 9.0), 'brick_light', skip=('z-',))
    block(mb, 37.6, 45.0, 68.0, 76.0, 12.0, 'brick_light',
          W=F(one(12.0), S('B:3 s:2 B:3'), 'brick_light'), S_=F(one(12.0), S('B:2.5 s:2 B:2.9'), 'brick_light'))
    block(mb, 45.0, 61.5, 76.0, 80.0, 4.5, 'concrete')
    fg = Fr(mb, (61.5, 80.0), (45.0, 80.0))
    for i in range(4):
        fg.box(0.8 + i * 4.0, 3.6 + i * 4.0, 0, 3.0, -0.04, 0, 'garage_gray')
    block(mb, 45.0, 60.0, 80.0, 90.0, 6.5, 'concrete')
    for i in range(4):   # наружная металлическая лестница
        z = 1.6 * i
        mb.box((44.0, 81.0 + 1.2 * i, z), (45.0, 82.2 + 1.2 * i, z + 0.08), 'metal')

    # --- котлован соседней стройки ---
    # С севера котлован подходит к срезанному тылу дома Старокозацька, 71: нижний уступ (PIT_LEDGE)
    # у подножия подпорной стены и срезанной стены флигеля (PIT_CUT_T).
    k0, k1, l0, l1, dep = PIT_K0, PIT_K1, PIT_L0, PIT_L1, PIT_DEPTH
    ground(mb, k0, k1, l0, l1, 'sand', -dep)
    for (p0, p1, piles, ztop) in (((k0, l1), (k1, l1), True, -PIT_LEDGE), ((k1, l0), (k1, l1), True, 0.0),
                                  ((k0, l0), (k1, l0), False, 0.0), ((k0, l0), (k0, l1), False, 0.0)):
        q = [(p0[0], p0[1], -dep), (p1[0], p1[1], -dep), (p1[0], p1[1], ztop), (p0[0], p0[1], ztop)]
        mb.face(q, 'concrete')
        mb.face(list(reversed(q)), 'concrete')
        if piles:
            for (x, y) in seg_points(p0, p1, 0.9):
                pipe(mb, (x, y, -dep), (x, y, ztop + 0.2), 0.32, 'concrete', n=6)
    # уступ: бетонная полка, её торцы и ограждение по краю
    ground(mb, k0, k1, l1, PIT_CUT_T, 'concrete', -PIT_LEDGE)
    for (p0, p1) in (((k0, l1), (k0, PIT_CUT_T)), ((k1, l1), (k1, PIT_CUT_T))):
        q = [(p0[0], p0[1], -PIT_LEDGE), (p1[0], p1[1], -PIT_LEDGE), (p1[0], p1[1], 0.0), (p0[0], p0[1], 0.0)]
        mb.face(q, 'concrete')
        mb.face(list(reversed(q)), 'concrete')
    mb.dz = -PIT_LEDGE
    palisade(mb, [(k0, l1 + 0.15), (k1, l1 + 0.15)], h=1.1, step=0.16)
    mb.dz = 0.0
    mesh_fence(mb, [(k0, l0), (k1, l0)], h=1.6, base=0.1)

    # --- склад из красного кирпича на восточной границе двора ---
    block(mb, 97.0, 112.0, 14.0, 34.0, 7.5, 'brick_red', W=F(one(7.5), S('B:4 W:2 W:2 B:12'), 'brick_red'))
    tier(mb, 97.0, 112.0, 34.0, 52.0, 0.0, 7.5,
         W=F(one(7.5), S('B:7 S:2 B:9'), 'brick_red'), E='brick_red', N='brick_red', S_='brick_red')
    gable_roof_s(mb, 97.0, 112.0, 34.0, 52.0, 7.5, 3.4, 'roof', 'brick_red')
    mb.box((97.0, 34.0, -3.0), (112.0, 52.0, 0.0), 'concrete', skip=('z+',))

    # --- ограждения двора ---
    corr_fence(mb, [(37.4, 52.0), (37.4, 113.0)])
    palisade(mb, [(95.2, 0.5), (95.2, 43.5)])
    palisade(mb, [(90.0, 0.5), (95.2, 0.5)])
    palisade(mb, [(AS1, 113.4), (37.4, 113.4)], h=2.2, step=0.12)      # северные ворота
    mb.box((37.3, 113.2, 0), (37.6, 113.6, 2.4), 'black_metal', skip=('z-',))

    # --- деревья ---
    for i, (x, y, hh, rr) in enumerate(((61.0, 52.8, 11.0, 2.6), (58.0, 95.0, 9.0, 3.2), (48.0, 104.0, 10.0, 3.5),
                                        (96.0, 68.0, 12.0, 3.4), (96.6, 101.0, 10.0, 2.6), (63.5, 101.0, 9.0, 2.6),
                                        (42.0, 94.0, 8.0, 2.8))):
        tree(mb, x, y, hh, rr, seed=i)


# ----------------------------------------------------------------------------
# Исторический дом вул. Старокозацька, 71 (OSM way 89596846) — отдельный узел модели
# ----------------------------------------------------------------------------
# Контур OSM в осях модели: основной объём s 67.6–92.9, t 89.5–107.0; флигель s 83.1–92.9 тянется
# в OSM до t 73.8, но на фото 1, 9 тыл срезан котлованом: флигель кончается голой стеной на линии
# PIT_CUT_T (оценка по фото). Фасад на ул. Старокозацьку (север) — по фото пользователя из панорамы:
# красный кирпич, кремовые пояса и руст, ризалит с арочными окнами и аттиком с аркатурой.
# Этажи, высоты, раскладка окон — оценка по фото.
SK_S0, SK_S1, SK_T0, SK_T1 = 67.6, 92.9, 89.5, 107.0
SK_LS1 = 74.6        # восточный край западной секции тыла (выступает до PIT_CUT_T)
SK_WS0 = 83.1        # западный край флигеля
SK_Z2, SK_ZR, SK_ZL = 4.2, 8.9, 8.2    # пол 2-го этажа, низ кровли, карниз западной секции тыла


def sk_window(fr, x0, x1, z0, z1, wall, ww=1.25, wh=2.2, sill=1.1, hood='stucco_cream', glass='glass_dark',
              frame='white'):
    c_window(fr, x0, x1, z0, z1, wall, ww, wh, sill, depth=0.24, glass=glass, frame=frame, panes=2,
             transom=frame == 'white')
    if hood:
        cx, zt = (x0 + x1) / 2, z0 + sill + min(wh, z1 - z0 - sill - 0.12)
        fr.box(cx - ww / 2 - 0.16, cx + ww / 2 + 0.16, zt + 0.04, zt + 0.3, -0.07, 0, hood)
        fr.box(cx - 0.14, cx + 0.14, zt, zt + 0.36, -0.1, 0, hood)     # замковый камень


def sk_rust(fr, x0, x1, z0, z1, step=0.45):
    """Руст: кирпичный пилон с выступающими кремовыми полосами через одну."""
    fr.quad(x0, z0, x1, z1, 0, 'brick_hist')
    z, i = z0, 0
    while z < z1 - 1e-6:
        if i % 2 == 0:
            fr.box(x0, x1, z, min(z + step, z1), -0.06, 0, 'stucco_cream')
        z += step
        i += 1


def sk_dentils(fr, x0, x1, z0, z1, d, step=0.36, w=0.16):
    x = x0 + step / 2
    while x + w / 2 < x1:
        fr.box(x - w / 2, x + w / 2, z0, z1, d, 0, 'brick_red', skip=('z-',))
        x += step


def sk_belts(fr, x0, x1, e0=0.0, e1=0.0):
    """Цоколь, междуэтажный пояс, фриз с сухариками и карниз уличного фасада (e0/e1 — вынос за края)."""
    fr.box(x0, x1, 0.75, 0.9, -0.1, 0, 'stucco_cream')
    fr.box(x0, x1, SK_Z2, SK_Z2 + 0.5, -0.06, 0, 'stucco_cream')
    sk_dentils(fr, x0, x1, SK_Z2 + 0.17, SK_Z2 + 0.33, -0.12)
    fr.box(x0, x1, SK_ZR - 0.75, SK_ZR - 0.55, -0.08, 0, 'stucco_cream')
    sk_dentils(fr, x0, x1, SK_ZR - 0.55, SK_ZR - 0.38, -0.14, step=0.3, w=0.13)
    fr.box(x0 - e0, x1 + e1, SK_ZR - 0.3, SK_ZR, -0.42, 0, 'stucco_cream')


def sk_niche(fr, x0, x1, z0, zs, d=-0.015, mat='brick_red'):
    """Глухая арочная ниша аркатуры (тёмный кирпич поверх стены)."""
    cx, a = (x0 + x1) / 2, (x1 - x0) / 2
    pts = [(x0, z0, d), (x1, z0, d)] + [(cx + a * math.cos(math.pi * i / 8), zs + a * math.sin(math.pi * i / 8), d)
                                        for i in range(9)]
    fr.poly(pts, mat, (0, 0, -1))


def build_starokozatska(mb):
    S0, S1, T0, T1 = SK_S0, SK_S1, SK_T0, SK_T1
    Z2, ZR = SK_Z2, SK_ZR
    CUT, LED = PIT_CUT_T, -PIT_LEDGE

    # ---------------- уличный фасад (север), слева направо: восток -> запад
    fn = Fr(mb, (S1, T1), (S0, T1))
    L = fn.L
    RX0, RX1 = 9.35, 15.95                      # ризалит
    axes = [(1.1 + 2.75 * i, 1.1 + 2.75 * (i + 1)) for i in range(3)] + \
           [(RX1 + 2.75 * i, RX1 + 2.75 * (i + 1)) for i in range(3)]
    sk_rust(fn, 0, 1.1, 0, ZR - 0.75)
    sk_rust(fn, L - 1.1, L, 0, ZR - 0.75)
    fn.quad(1.1, ZR - 0.75, L - 1.1, ZR, 0, 'brick_hist')
    fn.quad(0, ZR - 0.75, 1.1, ZR, 0, 'brick_hist')
    fn.quad(L - 1.1, ZR - 0.75, L, ZR, 0, 'brick_hist')
    fn.quad(RX0, 0, RX1, ZR - 0.75, 0, 'brick_hist')       # за ризалитом
    for (x0, x1) in axes:
        sk_window(fn, x0, x1, 0.0, Z2, 'brick_hist', wh=2.2, sill=1.15)
        sk_window(fn, x0, x1, Z2, ZR - 0.75, 'brick_hist', wh=2.25, sill=0.95)
    sk_belts(fn, 0, RX0, e0=0.02)
    sk_belts(fn, RX1, L, e1=0.02)
    fn.box(5.0, RX0, 0, 1.0, -0.12, 0, 'tile_red')             # плиточный цоколь у ризалита
    ac_unit(fn, 18.55, Z2 + 0.55)
    for x in (RX0 - 0.2, RX1 + 0.2):
        pipe(mb, (S1 - x, T1 + 0.12, 0.2), (S1 - x, T1 + 0.12, ZR - 0.3), 0.06, 'sill', n=6)

    # ризалит: выступ 0.35 м, два арочных окна 2-го этажа, аттик с аркатурой и ступенчатым верхом
    RD, ZA = 0.35, 11.0
    fn.box(RX0, RX1, 0, ZA, -RD, 0.3, 'brick_hist', skip=('y+', 'z-'))
    fr = Fr(mb, (S1 - RX0, T1 + RD), (S1 - RX1, T1 + RD))
    RL = fr.L
    sk_rust(fr, 0, 0.8, 0, ZR - 0.75)
    sk_rust(fr, RL - 0.8, RL, 0, ZR - 0.75)
    for (x0, x1) in ((0.8, 3.3), (3.3, 5.8)):
        sk_window(fr, x0, x1, 0.0, Z2, 'brick_hist', ww=1.2, wh=2.2, sill=1.15)
        c_arch(fr, x0, x1, Z2, ZR - 0.75, 'brick_hist', 1.3, 2.75, sill=0.95, depth=0.26, frame='white',
               trim='stucco_cream', k=1.0)
        cx = (x0 + x1) / 2
        fr.box(cx - 0.15, cx + 0.15, Z2 + 3.33, Z2 + 3.75, -0.1, 0, 'stucco_cream')    # замок арки
        fr.box(cx - 0.85, cx + 0.85, Z2 + 0.78, Z2 + 0.95, -0.1, 0, 'stucco_cream')    # подоконный пояс
    fr.quad(0, ZR - 0.75, RL, ZA, 0, 'brick_hist')
    sk_belts(fr, 0, RL, 0.02, 0.02)
    fr.box(0, RL, 0, 1.0, -0.12, 0, 'tile_red')
    nn = 7
    w = (RL - 1.2) / nn
    for i in range(nn):
        x0 = 0.6 + i * w
        sk_niche(fr, x0 + 0.1, x0 + w - 0.1, ZR + 0.35, ZR + 1.05)
    for i in range(nn + 1):
        x = 0.6 + i * w
        fr.box(x - 0.05, x + 0.05, ZR + 0.3, ZR + 1.05, -0.06, 0, 'stucco_cream')
    fr.box(0.5, RL - 0.5, ZR + 1.4, ZR + 1.55, -0.08, 0, 'stucco_cream')
    fn.box(RX0 - 0.1, RX1 + 0.1, ZA, ZA + 0.12, -RD - 0.08, 0.38, 'stucco_cream')
    cm0, cm1 = RX0 + 2.1, RX1 - 2.1
    fn.box(cm0, cm1, ZA, ZA + 0.8, -RD, 0.3, 'brick_hist', skip=('z-',))
    fn.box(cm0 - 0.08, cm1 + 0.08, ZA + 0.8, ZA + 0.92, -RD - 0.08, 0.38, 'stucco_cream')
    Fr(mb, (S1 - cm0, T1 + RD), (S1 - cm1, T1 + RD)).box(0.8, 1.6, ZA + 0.05, ZA + 0.6, -0.05, 0, 'stucco_cream')
    ac_unit(fr, RL - 0.8, Z2 + 0.55)

    # ---------------- западный фасад (к двору ЖК), с севера на юг; у юго-западного угла — бирюзовая покраска
    fw = Fr(mb, (S0, T1), (S0, CUT))
    L = fw.L
    sk_rust(fw, 0, 0.6, 0, ZR - 0.75)
    fw.quad(0, ZR - 0.75, 0.6, ZR, 0, 'brick_hist')
    turq = L - (SK_T0 - CUT) - 0.5
    for i in range(5):
        x0 = 0.9 + i * 3.2
        for (z0, z1, wh, sill, gl) in ((0.0, Z2, 2.1, 1.2, 'white'), (Z2, ZR, 2.2, 1.0, 'glass_dark')):
            sk_window(fw, x0, x0 + 3.2, z0, z1, 'brick_hist', ww=1.2, wh=wh, sill=sill, hood='brick_red',
                      glass=gl, frame='white' if gl != 'white' else 'frame_dark')
    fw.quad(0.6, 0, 0.9, ZR, 0, 'brick_hist')
    fw.quad(16.9, 0, turq, ZR, 0, 'brick_hist')
    fw.quad(turq, 0, L, Z2, 0, 'paint_turq')
    fw.quad(turq, SK_ZL, L - (SK_T0 - CUT), ZR, 0, 'brick_hist')
    sk_window(fw, turq, L, Z2, SK_ZL, 'paint_turq', ww=1.1, wh=2.2, sill=1.0, hood=None)
    fw.box(0, turq, ZR - 0.3, ZR, -0.25, 0, 'brick_red')
    ac_unit(fw, 7.6, Z2 + 0.5)

    # ---------------- восточный фасад (к проезду у дома № 69), с юга на север
    fe = Fr(mb, (S1, CUT), (S1, T1))
    L = fe.L
    fe.quad(0, 0, 2.4, ZR, 0, 'brick_hist')
    for i in range(5):
        x0 = 2.4 + i * 3.2
        sk_window(fe, x0, x0 + 3.2, 0.0, Z2, 'brick_hist', ww=1.2, wh=2.1, sill=1.2, hood='brick_red')
        sk_window(fe, x0, x0 + 3.2, Z2, ZR, 'brick_hist', ww=1.2, wh=2.2, sill=1.0, hood='brick_red')
    fe.quad(18.4, 0, L - 0.6, ZR, 0, 'brick_hist')
    sk_rust(fe, L - 0.6, L, 0, ZR - 0.75)
    fe.quad(L - 0.6, ZR - 0.75, L, ZR, 0, 'brick_hist')
    fe.box(0, L - 0.6, ZR - 0.3, ZR, -0.25, 0, 'brick_red')

    # ---------------- тыл (юг, к котловану): слева направо — запад -> восток
    # западная секция: выступает до линии среза, низ уходит к уступу котлована
    fl = Fr(mb, (S0, CUT), (SK_LS1, CUT))
    fl.quad(0, LED, 0.5, SK_ZL, 0, 'brick_hist')
    fl.box(0, 0.5, LED, SK_ZL, -0.08, 0, 'brick_hist', skip=('x-',))
    fl.quad(0.5, LED, fl.L, 0.0, 0, 'brick_hist')
    fl.quad(2.6, LED, 6.2, LED + 1.3, -0.03, 'concrete')                 # заплата на цоколе
    for (x0, x1) in ((0.5, 2.35), (2.35, 4.2)):
        sk_window(fl, x0, x1, 0.0, Z2, 'paint_olive', ww=1.1, wh=2.0, sill=1.1, hood=None,
                  glass='brick_hist', frame='brick_hist')                  # заложенные кирпичом окна
        sk_window(fl, x0, x1, Z2, SK_ZL, 'paint_olive', ww=1.1, wh=2.0, sill=0.9, hood=None)
    ac_unit(fl, 2.4, Z2 + 2.5)
    sk_window(fl, 4.2, fl.L, 0.0, Z2, 'paint_turq', ww=1.0, wh=2.3, sill=0.15, hood=None, glass='white',
              frame='white')                                                # зашитая дверь
    sk_window(fl, 4.2, fl.L, Z2, SK_ZL, 'paint_turq', ww=1.1, wh=2.4, sill=0.7, hood=None)
    fl.box(0, fl.L, SK_ZL - 0.25, SK_ZL, -0.15, 0, 'brick_red')
    Fr(mb, (SK_LS1, CUT), (SK_LS1, SK_T0)).quad(0, 0, SK_T0 - CUT, SK_ZL, 0, 'paint_turq')
    hip_roof(mb, S0, SK_LS1, CUT, SK_T0 + 3.5, SK_ZL, 2.3, 'rust_roof', ov=0.35)

    # терраса над подпорной стеной перед утопленной серединой тыла
    ground(mb, SK_LS1, SK_WS0, CUT, SK_T0, 'concrete', 0.02)
    for (a, b) in ((PIT_K0, S0), (SK_LS1, SK_WS0)):
        fr = Fr(mb, (a, CUT), (b, CUT))
        fr.quad(0, LED, fr.L, 0.02, 0, 'concrete')
        fr.box(0, fr.L, -0.1, 0.12, -0.05, 0.3, 'concrete', skip=('z-',))
        palisade(mb, [(a, CUT + 0.15), (b, CUT + 0.15)], h=1.0, step=0.16)
    mb.box((79.5, 88.4, 0.02), (81.1, 89.3, 1.05), 'red')                  # дизель-генератор
    mb.box((79.6, 88.45, 1.05), (81.0, 89.25, 1.1), 'black_metal')

    # утопленная середина: веранда, секция с фронтончиком, тёмно-зелёный закрытый балкон
    fm = Fr(mb, (SK_LS1, SK_T0), (SK_WS0, SK_T0))
    fm.quad(0, Z2, 2.9, ZR, 0, 'paint_olive')
    fm.quad(2.9, SK_ZL, 6.6, ZR, 0, 'paint_olive')
    fm.quad(6.6, Z2, fm.L, ZR, 0, 'paint_olive')
    for (x0, x1) in ((0.0, 1.45), (1.45, 2.9)):
        sk_window(fm, x0, x1, 0.0, Z2, 'brick_hist', ww=0.9, wh=1.6, sill=0.9, hood=None)
    fm.box(0, 2.9, Z2 - 0.2, Z2, -1.25, 0, 'concrete')
    fm.box(0, 2.9, Z2, Z2 + 1.0, -1.2, -1.1, 'white')
    fm.quad(0.05, Z2 + 1.0, 2.85, Z2 + 3.3, -1.15, 'glass_mid')
    for i in range(7):
        x = 0.05 + 2.8 * i / 6
        fm.box(x - 0.04, x + 0.04, Z2 + 1.0, Z2 + 3.3, -1.2, -1.12, 'white')
    fm.box(0.05, 2.85, Z2 + 2.55, Z2 + 2.62, -1.2, -1.12, 'white')
    fm.box(0, 2.9, Z2 + 3.3, Z2 + 3.7, -1.2, -1.1, 'white')
    for x in (0.0, 2.86):
        fm.box(x, x + 0.04, Z2, Z2 + 3.7, -1.2, 0, 'white')
    fm.box(-0.05, 2.95, Z2 + 3.7, Z2 + 3.8, -1.3, 0, 'white')
    fm.quad(2.9, 0.0, 6.6, Z2, 0, 'paint_olive')
    fm.quad(3.6, 0.2, 5.2, 1.4, -0.02, 'brick_hist')                      # облезлая покраска
    sk_window(fm, 2.9, 6.6, Z2, SK_ZL, 'paint_olive', ww=1.2, wh=1.9, sill=1.0, hood=None)
    sL, sR = SK_LS1 + 2.9, SK_LS1 + 6.6
    sm = (sL + sR) / 2
    mb.face([(sL, SK_T0, ZR), (sR, SK_T0, ZR), (sm, SK_T0, ZR + 1.7)], 'paint_olive', (0, -1, 0))
    mb.face([(sL - 0.3, SK_T0 - 0.3, ZR - 0.1), (sm, SK_T0 - 0.3, ZR + 1.8), (sm, SK_T0 + 4.2, ZR + 1.8),
             (sL - 0.3, SK_T0 + 4.2, ZR - 0.1)], 'rust_roof', (-1, 0, 1))
    mb.face([(sR + 0.3, SK_T0 - 0.3, ZR - 0.1), (sm, SK_T0 - 0.3, ZR + 1.8), (sm, SK_T0 + 4.2, ZR + 1.8),
             (sR + 0.3, SK_T0 + 4.2, ZR - 0.1)], 'rust_roof', (1, 0, 1))
    sk_window(fm, 6.6, fm.L, 0.0, Z2, 'brick_hist', ww=0.9, wh=1.6, sill=0.9, hood=None)
    fm.box(6.6, fm.L - 0.06, Z2 - 0.2, Z2 + 3.7, -1.0, 0, 'sheet_green')
    fm.box(6.55, fm.L - 0.03, Z2 + 3.7, Z2 + 3.8, -1.1, 0, 'black_metal')

    # флигель: западная стенка у террасы и голая срезанная стена со следами бывших комнат
    fww = Fr(mb, (SK_WS0, SK_T0), (SK_WS0, CUT))
    fww.quad(0, ZR - 0.3, fww.L, ZR, 0, 'paint_olive')
    sk_window(fww, 0, fww.L, 0.0, Z2, 'paint_olive', ww=0.85, wh=1.6, sill=0.9, hood=None)
    sk_window(fww, 0, fww.L, Z2, ZR - 0.3, 'paint_olive', ww=0.85, wh=1.9, sill=0.9, hood=None)
    fc = Fr(mb, (SK_WS0, CUT), (S1, CUT))
    xk = PIT_K1 - SK_WS0                          # восточнее края котлована низ стены — в земле
    fc.quad(0, LED, xk, ZR, 0, 'brick_hist')
    fc.quad(xk, 0.0, fc.L, ZR, 0, 'brick_hist')
    fc.box(0, 0.45, LED, ZR, -0.1, 0, 'brick_red', skip=('x-',))
    fc.box(fc.L - 0.45, fc.L, 0.0, ZR, -0.1, 0, 'brick_red', skip=('x+',))
    for (z0, z1) in ((0.2, Z2 - 0.25), (Z2 + 0.25, ZR - 0.4)):
        for (x0, x1) in ((0.7, 4.6), (5.0, fc.L - 0.7)):
            fc.quad(x0, z0, x1, z1, -0.02, 'plaster_patch')
    fc.quad(0.9, 0.5, 2.0, 2.1, -0.03, 'paint_turq')                      # остаток голубой покраски
    fc.quad(6.2, Z2 + 1.0, 8.3, Z2 + 2.6, -0.03, 'concrete')
    fc.quad(1.2, Z2 + 0.6, 3.9, Z2 + 3.2, -0.03, 'concrete')
    fc.box(0.45, fc.L - 0.45, Z2 - 0.25, Z2 + 0.25, -0.06, 0, 'brick_red')  # след перекрытия
    fc.box(4.6, 5.0, 0.0, ZR - 0.4, -0.06, 0, 'brick_red')                  # след перегородки
    fc.quad(1.6, 0.1, 2.8, 2.4, -0.05, 'wood')                               # зашитый дверной проём
    fc.quad(0.45, LED, xk, LED + 1.0, -0.03, 'concrete')
    fc.box(0, fc.L, ZR - 0.3, ZR, -0.15, 0, 'brick_red')
    tc = CUT - 0.25
    pipe_path(mb, [(84.2, tc, -0.35), (88.2, tc, -0.35), (88.2, tc, 0.9)], r=0.16, mat='sill')
    mb.box((88.4, CUT - 0.55, -0.6), (89.3, CUT, 0.35), 'sill')
    hip_roof(mb, SK_WS0, S1, CUT, SK_T0 + 6.0, ZR, 3.0, 'roof', ov=0.35)
    mb.box((87.3, 88.6, 9.5), (88.9, 90.6, 10.8), 'roof', skip=('z-',))    # слуховое окно
    mb.face([(87.55, 88.58, 9.85), (88.65, 88.58, 9.85), (88.65, 88.58, 10.55), (87.55, 88.58, 10.55)],
            'glass_dark', (0, -1, 0))

    # ---------------- главная кровля: вальма, перекрашенный красным участок, заплаты, трубы
    ov, hR = 0.4, 3.6
    hip_roof(mb, S0, S1, T0, T1, ZR, hR, 'rust_roof', ov=ov)
    te, tm = T0 - ov, (T0 + T1) / 2
    k = hR / (tm - te)
    zs = lambda t: ZR + (t - te) * k + 0.03
    zn = lambda t: ZR + (T1 + ov - t) * k + 0.03
    mb.face([(78.4, 93.9, zs(93.9)), (82.0, 93.9, zs(93.9)), (82.0, tm - 0.3, zs(tm - 0.3)),
             (78.4, tm - 0.3, zs(tm - 0.3))], 'roof_redpaint', (0, -1, 1))
    for (s0_, t0_, t1_, south) in ((70.5, 94.5, 95.7, True), (88.0, 96.2, 97.0, True), (74.5, 95.5, 96.4, True),
                                   (77.0, 100.5, 101.6, False), (86.0, 102.0, 103.5, False)):
        f = zs if south else zn
        mb.face([(s0_, t0_, f(t0_)), (s0_ + 1.2, t0_, f(t0_)), (s0_ + 1.2, t1_, f(t1_)), (s0_, t1_, f(t1_))],
                'sill', (0, -1, 1) if south else (0, 1, 1))
    for (cs, ct) in ((71.6, 99.0), (79.2, 101.6), (86.6, 97.2), (89.6, 103.2), (75.0, 94.0)):
        mb.box((cs - 0.35, ct - 0.45, ZR + 1.0), (cs + 0.35, ct + 0.45, ZR + hR + 0.9), 'brick_hist', skip=('z-',))
        mb.box((cs - 0.45, ct - 0.55, ZR + hR + 0.9), (cs + 0.45, ct + 0.55, ZR + hR + 1.02), 'brick_red')


# ============================================================================
#                               С Ц Е Н А
# ============================================================================
SKY_STRENGTH = 0.3
VIEWS = {
    # имя: (позиция камеры, цель, фокусное мм) — в локальных координатах модели
    '01_street_from_north': ((-30.0, 152.0, 1.7), (8.0, 88.0, 36.0), 18),
    '02_from_southwest': ((-50.0, -58.0, 1.7), (18.0, 12.0, 30.0), 20),
    '03_aerial_sw': ((-85.0, -115.0, 125.0), (38.0, 28.0, 28.0), 35),
    '04_yard_from_north_wing': ((27.5, 74.0, 36.0), (62.0, 30.0, 0.0), 18),
    '05_arch_from_yard': ((46.0, 36.5, 1.7), (20.0, 34.5, 4.5), 20),
    '06_aerial_ne': ((150.0, 150.0, 110.0), (30.0, 50.0, 25.0), 35),
    '07_west_elevation': ((-150.0, 56.0, 36.0), (0.0, 56.0, 34.0), 28),
    '08_south_elevation': ((45.0, -140.0, 36.0), (45.0, 0.0, 34.0), 28),
    '09_yard_overview': ((105.0, 75.0, 38.0), (40.0, 34.0, 4.0), 24),
    '10_sw_corner_close': ((-32.0, -20.0, 1.7), (2.0, 6.0, 26.0), 16),
    '11_row_from_south_bldg': ((52.0, 21.0, 21.0), (58.0, 62.0, 1.0), 18),
    '12_north_drive': ((30.5, 44.0, 1.7), (33.0, 95.0, 4.0), 20),
    '13_porches_close': ((70.0, 34.0, 1.7), (56.0, 18.0, 3.5), 20),
    '14_starokozatska_rear': ((68.0, 24.0, 26.0), (80.0, 92.0, 3.0), 32),      # как фото 1
    '15_starokozatska_front': ((86.0, 123.0, 1.7), (79.0, 107.0, 6.0), 18),   # с ул. Старокозацької
    '16_starokozatska_from_nw': ((30.0, 70.0, 40.0), (82.0, 95.0, 4.0), 30),  # как фото 9
}


def setup_scene(root):
    scn = bpy.context.scene
    for vt in ('AgX', 'Filmic', 'Standard'):
        try:
            scn.view_settings.view_transform = vt
            break
        except Exception:
            pass
    world = bpy.data.worlds.new('baku_world')
    scn.world = world
    try:
        world.use_nodes = True
    except Exception:
        pass
    az, el = math.radians(232.0), math.radians(42.0)     # солнце с юго-запада
    try:
        wnt = world.node_tree
        bg = [n for n in wnt.nodes if n.type == 'BACKGROUND'][0]
        bg.inputs[0].default_value = (0.62, 0.76, 0.95, 1.0)
        bg.inputs[1].default_value = 0.9
        sky = wnt.nodes.new('ShaderNodeTexSky')
        ok = False
        for st in ('MULTIPLE_SCATTERING', 'NISHITA', 'HOSEK_WILKIE'):
            try:
                sky.sky_type = st
                ok = True
                break
            except Exception:
                pass
        for attr, val in (('sun_disc', False), ('sun_elevation', el), ('sun_rotation', math.pi - az),
                          ('air_density', 1.6), ('dust_density', 2.0), ('altitude', 150.0)):
            try:
                setattr(sky, attr, val)
            except Exception:
                pass
        if ok:
            wnt.links.new(sky.outputs['Color'], bg.inputs[0])
            bg.inputs[1].default_value = SKY_STRENGTH
    except Exception as ex:
        print('WARN: небо', ex)
        world.color = (0.62, 0.76, 0.95)
    sun_d = bpy.data.lights.new('baku_sun', 'SUN')
    sun_d.energy = 3.5
    try:
        sun_d.angle = math.radians(1.5)
    except Exception:
        pass
    sun = bpy.data.objects.new('baku_sun', sun_d)
    scn.collection.objects.link(sun)
    d = -Vector((math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)))
    sun.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    cams = {}
    for name, (loc, tgt, lens) in VIEWS.items():
        cd = bpy.data.cameras.new('cam_' + name)
        cd.lens = lens
        cd.clip_start = 0.3
        cd.clip_end = 2000
        cam = bpy.data.objects.new('cam_' + name, cd)
        scn.collection.objects.link(cam)
        cam.parent = root
        cam.location = loc
        cam.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
        cams[name] = cam
    scn.camera = cams['03_aerial_sw']
    return cams


def render_views(cams, out_dir):
    scn = bpy.context.scene
    os.makedirs(out_dir, exist_ok=True)
    engine = None
    for e in ('BLENDER_EEVEE', 'BLENDER_EEVEE_NEXT'):
        try:
            scn.render.engine = e
            engine = e
            break
        except Exception:
            continue
    if engine is None:
        scn.render.engine = 'CYCLES'
        scn.cycles.samples = 24
    else:
        try:
            scn.eevee.taa_render_samples = 48
        except Exception:
            pass
    for attr, val in (('shadow_pool_size', '1024'), ('use_shadows', True), ('use_raytracing', True),
                      ('use_gtao', True), ('gtao_distance', 1.5), ('use_soft_shadows', True),
                      ('shadow_ray_count', 2), ('shadow_step_count', 8)):
        try:
            setattr(scn.eevee, attr, val)
        except Exception:
            pass
    # подложка-«земля» только для рендера (в модель и GLB не входит)
    gm = bpy.data.meshes.new('render_ground')
    r = 600.0
    k0, k1, l0, l1 = PIT_K0, PIT_K1, PIT_L0, PIT_CUT_T     # котлован с уступом — в подложке оставляем дыру
    vs, fs = [], []
    for (x0, x1, y0, y1) in ((-r, r, -r, l0), (-r, r, l1, r), (-r, k0, l0, l1), (k1, r, l0, l1)):
        i = len(vs)
        vs += [(x0, y0, -0.03), (x1, y0, -0.03), (x1, y1, -0.03), (x0, y1, -0.03)]
        fs.append((i, i + 1, i + 2, i + 3))
    gm.from_pydata(vs, [], fs)
    gmat = bpy.data.materials.new('render_ground')
    gmat.diffuse_color = (0.42, 0.43, 0.44, 1.0)
    try:
        gmat.use_nodes = True
        for n in gmat.node_tree.nodes:
            if n.type == 'BSDF_PRINCIPLED':
                n.inputs['Base Color'].default_value = (0.42, 0.43, 0.44, 1.0)
                n.inputs['Roughness'].default_value = 0.95
    except Exception:
        pass
    gm.materials.append(gmat)
    gob = bpy.data.objects.new('render_ground', gm)
    bpy.context.scene.collection.objects.link(gob)
    gob.parent = bpy.data.objects.get('ZhK_Baku')
    scn.render.resolution_x = 1400
    scn.render.resolution_y = 1050
    scn.render.image_settings.file_format = 'PNG'
    for name, cam in cams.items():
        if ONLY_VIEWS and not any(name.startswith(v) for v in ONLY_VIEWS):
            continue
        scn.camera = cam
        if name.startswith(('01', '02', '10', '12')):
            scn.render.resolution_x, scn.render.resolution_y = 1050, 1400
        else:
            scn.render.resolution_x, scn.render.resolution_y = 1400, 1050
        scn.render.filepath = os.path.join(out_dir, name + '.png')
        bpy.ops.render.render(write_still=True)
        print('rendered', name)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    make_materials()
    root = bpy.data.objects.new('ZhK_Baku', None)
    bpy.context.scene.collection.objects.link(root)
    root.rotation_euler = (0, 0, math.radians(-HEADING_DEG))

    objs = []
    for name, fn in (('Baku_South', build_south), ('Baku_North', build_north),
                     ('Baku_Yard', build_yard), ('Baku_Substation', build_substation),
                     ('Baku_Neighbors', build_neighbors), ('Starokozatska_71', build_starokozatska)):
        mb = MB(name)
        fn(mb)
        objs.append(mb.build(root))
        print('%s: %d faces' % (name, len(mb.f)))

    cams = setup_scene(root)
    bpy.context.view_layer.update()

    blend_path = os.path.join(OUT_DIR, 'model.blend')
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)

    glb_path = os.path.join(OUT_DIR, 'model.glb')
    try:
        bpy.ops.object.select_all(action='DESELECT')
        root.select_set(True)
        for ob in objs:
            ob.select_set(True)
        bpy.context.view_layer.objects.active = root
        bpy.ops.export_scene.gltf(filepath=glb_path, export_format='GLB', use_selection=True,
                                  export_yup=True, export_cameras=False, export_lights=False)
        print('GLB:', glb_path)
    except Exception as ex:
        print('WARN: экспорт GLB не удался:', ex)

    meta = {
        'name': 'ЖК «Баку», Днепр',
        'model': 'model.glb',
        'units': 'meters',
        'origin': {'lat': ORIGIN_LAT, 'lon': ORIGIN_LON,
                   'note': 'юго-западный угол южного корпуса на уровне двора (z=0)'},
        'orientation': 'модель уже повёрнута: +Y сцены Blender = север, +X = восток (в glTF: -Z = север, +X = восток)',
        'local_axis_heading_deg': HEADING_DEG,
        'height_m': round(ZN(CR_K0) + CR_H_ARCH + CR_H_TOP + 1.0, 1),
        'floors': {'south': [s[2] for s in S_SEC] + [C_N], 'north': [B_N, A_N]},
        'sources': ['OpenStreetMap (ODbL): way 89596764, way 435003618, way 89596846 (Старокозацька, 71)',
                    'фотографии из папки проекта; фасад дома Старокозацька, 71 — снимок панорамы улиц, '
                    'присланный пользователем (starokozatska71_front.webp, только как образец)'],
        'objects': {'Baku_South': 'южный корпус', 'Baku_North': 'северный корпус',
                    'Baku_Yard': 'двор: покрытия, крыльца, площадки, мусорная площадка, газовая труба',
                    'Baku_Substation': 'трансформаторная подстанция',
                    'Baku_Neighbors': 'соседние постройки квартала, котлован, заборы, ворота, деревья (можно скрыть)',
                    'Starokozatska_71': 'исторический дом вул. Старокозацька, 71 (OSM way 89596846): отдельный '
                                        'объект, своя карточка на карте'},
        'textures': 'процедурные, ./textures, встроены в GLB',
        'estimated': ('высоты этажей, раскладка окон/балконов, планировка двора, размеры и положение соседних '
                      'построек и котлована — оценка по фото и спутниковому снимку, не обмер; у дома Старокозацька, 71 '
                      'этажность, высоты, раскладка окон и линия среза тыла (флигель в OSM длиннее) — оценка по фото'),
    }
    with open(os.path.join(OUT_DIR, 'metadata.json'), 'w', encoding='utf-8') as fjs:
        json.dump(meta, fjs, ensure_ascii=False, indent=2)

    if DO_RENDER:
        render_views(cams, os.path.join(OUT_DIR, 'renders'))


if __name__ == '__main__':
    main()
