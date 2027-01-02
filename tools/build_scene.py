# -*- coding: utf-8 -*-
"""Сборка сцены участка: рельеф + текстура земли + здания + деревья.

Вход:   source/osm/raw_bbox.json, source/terrain/*.tif, boundary/*.geojson, buildings/home/metadata.json
Выход:  processed/  (terrain.glb, tiles/*.glb, textures/*, buildings.json, trees.json, scene.json)

Детализация зданий зависит от расстояния до дома (ЖК «Баку» — отдельная модель buildings/home/model.glb):
    near    (<= NEAR_M от дома): окна по этажам, витрины по данным OSM (shop/amenity внутри контура),
                                 парапет, машинные помещения на крыше, входы с козырьками
    core    (внутри границы участка): окна по этажам, витрины, парапет
    context (буферная полоса «через дорогу»): простой объём без окон
Оценочные высоты/этажность помечаются в buildings.json (height_method).
"""
import json
import math
import os
import random
import sys
import zlib
import hashlib

import numpy as np
import shapely
import mapbox_earcut as earcut
import tifffile
from PIL import Image, ImageDraw, ImageFilter
from shapely.geometry import Polygon, MultiPolygon, LineString, Point, box, shape
from shapely.ops import unary_union, linemerge, polygonize
from shapely.geometry.polygon import orient

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (ROOT, LAT0, LON0, HOME_WAYS, P, to_local, to_geo, path, load_osm,  # noqa: E402
                    HOME_COVER_ST, HOME_PIT_ST, HOME_PARTS, home_rect)
from glb import Mesher, write_glb  # noqa: E402
import textures  # noqa: E402
import ast  # noqa: E402


def khr_window_uv():
    """Окна в атласе хрущёвки (buildings/khrushchyovka/khrushchyovka.py, LAYOUT) — прямоугольники UV glTF
    [u0, v0, u1, v1, лестница] для ночного режима просмотрщика. Файл читается как текст (нужен Blender для запуска)."""
    src = open(path('buildings', 'khrushchyovka', 'khrushchyovka.py'), encoding='utf-8').read()
    vals = {}
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Tuple) and isinstance(node.value, ast.Tuple):
                    for n, v in zip(t.elts, node.value.elts):
                        if isinstance(n, ast.Name):
                            try:
                                vals[n.id] = ast.literal_eval(v)
                            except ValueError:
                                pass
                elif isinstance(t, ast.Name) and t.id == 'LAYOUT':
                    vals['LAYOUT'] = ast.literal_eval(node.value)
    A = vals['A']
    out = []
    for k, (c, r, w, h) in vals['LAYOUT'].items():
        if k.startswith(('W_', 'B_glz', 'BD_')):
            out.append([c / A, r / A, (c + w) / A, (r + h) / A, 1 if k == 'W_stair' else 0])
    return out
import dds  # noqa: E402

NEAR_M = 160.0
GRID = 4.0            # шаг сетки рельефа, м
GROUND_RES = 0.18     # м на пиксель текстуры земли вблизи дома и участка
GROUND_RES_FAR = 0.30 # м на пиксель на окраинах области
GTILE = 252.0         # тайл текстуры земли, м (кратен шагу сетки и даёт целое число пикселей: 1400 / 840)
TILE = 250.0          # размер чанка зданий, м
TILE_CONTEXT = 500.0  # чанк зданий контекста: в нём одна зона и меньше деталей, крупнее чанк — меньше draw calls
RIVER_MIN_AREA = 500000.0   # водоёмы крупнее (Дніпро) — плоская вода ниже берега, мосты на воде не рисуются
RIVER_DROP = 1.2      # вода ниже отметки берега, м
YARD_Z = -0.08        # отметка выровненного двора ЖК «Баку» относительно e0
HOME_BLEND = 80.0     # ширина перехода от двора к рельефу DEM, м (DEM 30 м тут неточен: по словам пользователя
                      # соседние с двором дома стоят ровно, без заметного перепада)
PAD_APRON = (8.0, 30.0)   # пределы ширины откоса вокруг площадки здания, м
PAD_APRON_K = 3.0         # откос = K x перепад рельефа под зданием
OUT = path('processed')

# ----------------------------------------------------------------------------- utils


def h32(s):
    return zlib.crc32(str(s).encode('utf-8')) & 0xffffffff


def pick(lst, key):
    return lst[h32(key) % len(lst)]


def srgb_hex(hx):
    hx = hx.lstrip('#')
    if len(hx) == 3:
        hx = ''.join(c * 2 for c in hx)
    return tuple(int(hx[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def lin(c):
    return tuple((x / 12.92) if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c)


NAMED = {'white': '#f2f2ee', 'lightgrey': '#cfcfcb', 'lightgray': '#cfcfcb', 'grey': '#9a9a98', 'gray': '#9a9a98',
         'darkgrey': '#5c5c5c', 'darkgray': '#5c5c5c', 'beige': '#e3d3b0', 'yellow': '#e8d27a', 'brown': '#7a5236',
         'red': '#a8493a', 'maroon': '#6e2e26', 'pink': '#e3b9b0', 'orange': '#d99050', 'cream': '#efe4c8',
         'green': '#6f8f5a', 'blue': '#5a7898', 'black': '#333333', 'silver': '#bfc3c6', 'tan': '#c9a77c'}


def parse_color(v):
    if not v:
        return None
    v = v.strip().lower().replace(' ', '')
    if v in NAMED:
        return srgb_hex(NAMED[v])
    if v.startswith('#') and len(v) in (4, 7):
        try:
            return srgb_hex(v)
        except ValueError:
            return None
    return None


def num(v):
    if v is None:
        return None
    try:
        return float(str(v).replace(',', '.').split(';')[0].replace('m', '').strip())
    except ValueError:
        return None


def mul(c, k):
    return tuple(min(1.0, x * k) for x in c)


def mix(a, b, t):
    return tuple(a[i] * (1 - t) + b[i] * t for i in range(3))

# ----------------------------------------------------------------------------- OSM geometry


def way_coords(e):
    return [P(g) for g in e.get('geometry') or [] if g]


def element_polygon(e):
    """Полигон для замкнутого way или multipolygon relation (локальные координаты)."""
    try:
        if e['type'] == 'way':
            c = way_coords(e)
            if len(c) < 4 or c[0] != c[-1]:
                return None
            p = Polygon(c).buffer(0)
        elif e['type'] == 'relation' and e.get('tags', {}).get('type') in ('multipolygon', 'building'):
            outers, inners = [], []
            for m in e.get('members', []):
                if m.get('type') != 'way' or not m.get('geometry'):
                    continue
                c = [P(g) for g in m['geometry'] if g]
                if len(c) < 2:
                    continue
                (inners if m.get('role') == 'inner' else outers).append(LineString(c))
            if not outers:
                return None
            o = unary_union(list(polygonize(linemerge(outers))))
            if inners:
                o = o.difference(unary_union(list(polygonize(linemerge(inners)))))
            p = o.buffer(0)
        else:
            return None
    except Exception:
        return None
    if p.is_empty or p.area < 1.0:
        return None
    return p


ISLAND_MIN_AREA = 1000.0   # остров Дніпра целиком в области и крупнее — суша; мельче или пересечённый краем — вода


def river_islands(els, load):
    """Острова (дыры контура крупной воды) у области -> (суша: целиком внутри и не мельче ISLAND_MIN_AREA,
    вода: остальные, задевающие область; на карте это вода, объекты на них не строятся)."""
    keep, drown = [], []
    for e in els:
        t = e.get('tags', {})
        if e['type'] == 'node' or not (t.get('natural') == 'water' or t.get('waterway') == 'riverbank'):
            continue
        pg = element_polygon(e)
        if pg is None or pg.area <= RIVER_MIN_AREA or not pg.intersects(load):
            continue
        for q in polys_of(pg):
            for r in q.interiors:
                h = Polygon(r)
                if not h.intersects(load):
                    continue
                (keep if h.area >= ISLAND_MIN_AREA and load.contains(h) else drown).append(h)
    keep, drown = unary_union(keep or [Polygon()]), unary_union(drown or [Polygon()])
    shapely.prepare(drown)
    return keep, drown


def on_drowned_island(e, drown):
    """Объект (кроме самой воды) большей частью на острове, который на карте — вода."""
    t = e.get('tags', {})
    if t.get('natural') == 'water' or t.get('waterway') == 'riverbank':
        return False
    if e['type'] == 'node':
        pts = [(e['lat'], e['lon'])]
    else:
        g = e.get('geometry') or [p for m in e.get('members', []) for p in (m.get('geometry') or [])]
        pts = [(p['lat'], p['lon']) for p in g if p]
    if not pts:
        return False
    a = np.array(pts)
    x, y = to_local(a[:, 0], a[:, 1])
    return shapely.contains_xy(drown, x, y).mean() > 0.5


def polys_of(g):
    if g is None or g.is_empty:
        return []
    if isinstance(g, Polygon):
        return [g]
    if isinstance(g, MultiPolygon):
        return list(g.geoms)
    return [x for x in getattr(g, 'geoms', []) if isinstance(x, Polygon)]

# ----------------------------------------------------------------------------- terrain


class Terrain:
    def __init__(self, bounds, home_zone):
        tif = [f for f in os.listdir(path('source', 'terrain')) if f.endswith('.tif')][0]
        self.src = tif
        dem = tifffile.imread(path('source', 'terrain', tif)).astype(np.float64)
        n = dem.shape[0]       # 3600: пиксель (r, c) центр в lat = 49 - r/n, lon = 35 + c/n
        x0, y0, x1, y1 = bounds
        la0, lo0 = to_geo(x0 - 400, y0 - 400)
        la1, lo1 = to_geo(x1 + 400, y1 + 400)
        r0, r1 = max(0, int((49 - la1) * n)), int((49 - la0) * n) + 2
        c0, c1 = max(0, int((lo0 - 35) * n)), int((lo1 - 35) * n) + 2   # западнее 35° тайла нет: край повторяется
        a = dem[r0:r1, c0:c1]
        # DSM -> приближённый DTM: 15-й перцентиль в окне 5x5 (~100x150 м) убирает здания и кроны,
        # затем сглаживание. Это оценка рельефа, а не измеренная поверхность земли.
        pad = np.pad(a, 2, mode='edge')
        win = np.lib.stride_tricks.sliding_window_view(pad, (5, 5))
        low = np.percentile(win.reshape(win.shape[0], win.shape[1], -1), 15, axis=2)
        k = np.array([1, 4, 6, 4, 1], np.float64)
        k = np.outer(k, k)
        k /= k.sum()
        pad = np.pad(low, 2, mode='edge')
        win = np.lib.stride_tricks.sliding_window_view(pad, (5, 5))
        self.dtm = (win * k).sum(axis=(2, 3))
        self.n, self.r0, self.c0 = n, r0, c0
        self.e0 = float(self._dtm(45.0, 40.0))   # отметка двора ЖК «Баку» (y=0 сцены)

        # регулярная сетка высот (относительно e0), выравнивание под двор дома
        self.x0, self.y0 = math.floor(x0 / GRID) * GRID, math.floor(y0 / GRID) * GRID
        self.nx = int(math.ceil((x1 - self.x0) / GRID)) + 1
        self.ny = int(math.ceil((y1 - self.y0) / GRID)) + 1
        xs = self.x0 + np.arange(self.nx) * GRID
        ys = self.y0 + np.arange(self.ny) * GRID
        X, Y = np.meshgrid(xs, ys)
        H = self._dtm(X, Y) - self.e0
        d = shapely.distance(home_zone, shapely.points(X.ravel(), Y.ravel())).reshape(X.shape)
        w = np.clip(1.0 - d / HOME_BLEND, 0.0, 1.0)
        self._wh = w * w * (3 - 2 * w)
        self.H = H * (1 - self._wh) + YARD_Z * self._wh
        self._hard_zone = home_zone

    def level_pads(self, polys):
        """Площадки под зданиями: рельеф под контуром выравнивается к средней отметке, вокруг — плавный откос.

        DEM 30 м не видит, что дома стоят на спланированной земле: без этого дом на склоне (или на краю
        выровненного двора ЖК) с одной стороны «утоплен» на этаж. Ширина откоса растёт с перепадом под домом
        (PAD_APRON_K x перепад, в пределах PAD_APRON). Соседние площадки усредняются; двор ЖК остаётся ровным,
        а в полосе перехода от двора к рельефу (HOME_BLEND) площадки домов важнее перехода.
        """
        H0 = self.H
        acc = np.zeros_like(H0)
        wsum = np.zeros_like(H0)
        wmax = np.zeros_like(H0)
        for pg in polys:
            if pg.is_empty:
                continue
            bx0, by0, bx1, by1 = pg.bounds
            ex = np.asarray(pg.exterior.coords) if isinstance(pg, Polygon) else np.asarray(pg.convex_hull.exterior.coords)
            hz = self.h(np.append(ex[:, 0], pg.centroid.x), np.append(ex[:, 1], pg.centroid.y))
            level, rng = float(hz.mean()), float(hz.max() - hz.min())
            if self._hard_zone is not None and pg.intersects(self._hard_zone):
                level = YARD_Z            # дом на спланированной площадке двора ЖК — на её отметке
            apron = min(PAD_APRON[1], max(PAD_APRON[0], PAD_APRON_K * rng))
            i0 = max(0, int((bx0 - apron - self.x0) // GRID))
            i1 = min(self.nx, int((bx1 + apron - self.x0) // GRID) + 2)
            j0 = max(0, int((by0 - apron - self.y0) // GRID))
            j1 = min(self.ny, int((by1 + apron - self.y0) // GRID) + 2)
            if i1 <= i0 or j1 <= j0:
                continue
            X, Y = np.meshgrid(self.x0 + np.arange(i0, i1) * GRID, self.y0 + np.arange(j0, j1) * GRID)
            d = shapely.distance(pg, shapely.points(X.ravel(), Y.ravel())).reshape(X.shape)
            w = np.clip(1.0 - d / apron, 0.0, 1.0)
            w = w * w * (3 - 2 * w)
            acc[j0:j1, i0:i1] += w * level
            wsum[j0:j1, i0:i1] += w
            wmax[j0:j1, i0:i1] = np.maximum(wmax[j0:j1, i0:i1], w)
        pad = np.where(wsum > 0, acc / np.maximum(wsum, 1e-9), H0)
        H = H0 * (1 - wmax) + pad * wmax
        hard = self._wh > 0.999          # сам двор ЖК остаётся ровным; в полосе перехода площадки важнее
        self.H = np.where(hard, YARD_Z, H)
        return int((wmax > 0.99).sum())

    def raise_wheel_hill(self, cx, cy):
        """Холм колеса обозрения парка Глобы (way/1176471503): DEM 30 м сглаживает гребень вдоль западной
        стороны парка, а по фото пользователя с верхней дорожки колесо стоит заметно выше остального парка,
        склон к парку крутой. Поверх DEM: гребень +3.4 м вдоль линии через центр колеса (ССЗ—ЮЮВ, вдоль
        стороны парка) с затуханием по расстоянию и плоская площадка R12—26 м под колесом на отметке
        центра гребня. Это оценка по фото пользователя, не измерение DEM. Вызывается после level_pads
        (площадка контура колеса из pads исключена как ориентир) и до flatten_water/сетки рельефа;
        тот же вызов повторяет buildings/wheel/extract_site.py для вырезки участка."""
        pad = 320.0
        i0 = max(0, int((cx - pad - self.x0) // GRID))
        i1 = min(self.nx, int((cx + pad - self.x0) // GRID) + 1)
        j0 = max(0, int((cy - pad - self.y0) // GRID))
        j1 = min(self.ny, int((cy + pad - self.y0) // GRID) + 1)
        xs = self.x0 + np.arange(i0, i1) * GRID
        ys = self.y0 + np.arange(j0, j1) * GRID
        X, Y = np.meshgrid(xs, ys)
        _rd = (math.sin(math.radians(21.0)), math.cos(math.radians(21.0)))   # азимут гребня вдоль стороны парка
        ridge = LineString([(cx - 200.0 * _rd[0], cy - 200.0 * _rd[1]), (cx + 200.0 * _rd[0], cy + 200.0 * _rd[1])])
        d = shapely.distance(ridge, shapely.points(X.ravel(), Y.ravel())).reshape(X.shape)
        add = 3.4 * np.exp(-(d / 45.0) ** 2)
        plateau = float(self.h(cx, cy)) + 3.4
        r = np.hypot(X - cx, Y - cy)
        w = np.clip((26.0 - r) / 14.0, 0.0, 1.0)
        w = w * w * (3 - 2 * w)
        sub = self.H[j0:j1, i0:i1] + add
        self.H[j0:j1, i0:i1] = sub * (1 - w) + plateau * w
        return plateau

    def flatten_water(self, water):
        """Крупная вода (Дніпро): ровная поверхность на RIVER_DROP ниже береговой отметки. В DSM 30 м и после
        фильтра берег «стекает» в воду на 50–100 м; здесь вода плоская, а склон остаётся на суше."""
        if water.is_empty:
            return None
        X, Y = np.meshgrid(self.x0 + np.arange(self.nx) * GRID, self.y0 + np.arange(self.ny) * GRID)
        inside = shapely.contains_xy(water, X, Y)
        if not inside.any():
            return None
        d = shapely.distance(water.boundary, shapely.points(X[inside], Y[inside]))
        deep = d > 60.0
        lvl = float(np.percentile(self.H[inside][deep] if deep.any() else self.H[inside], 20)) - 0.3
        bank = shapely.distance(water, shapely.points(X.ravel(), Y.ravel())).reshape(X.shape)
        ring = (bank > 0) & (bank < 12.0)
        shore = float(np.percentile(self.H[ring], 10)) if ring.any() else lvl + RIVER_DROP
        lvl = min(lvl, shore - RIVER_DROP)
        self.H = np.where(inside, lvl, self.H)
        # прибрежная полоса суши не ниже воды + 0,4 м (иначе берег «проваливается» под воду)
        self.H = np.where(ring & (self.H < lvl + 0.4), lvl + 0.4, self.H)
        return lvl

    def _dtm(self, x, y):
        lat, lon = to_geo(np.asarray(x, np.float64), np.asarray(y, np.float64))
        r = (49 - lat) * self.n - self.r0
        c = (lon - 35) * self.n - self.c0
        return bilinear(self.dtm, r, c)

    def h(self, x, y):
        return bilinear(self.H, (np.asarray(y) - self.y0) / GRID, (np.asarray(x) - self.x0) / GRID)


def bilinear(a, r, c):
    r = np.clip(np.asarray(r, np.float64), 0, a.shape[0] - 1.001)
    c = np.clip(np.asarray(c, np.float64), 0, a.shape[1] - 1.001)
    ri, ci = np.floor(r).astype(int), np.floor(c).astype(int)
    fr, fc = r - ri, c - ci
    return (a[ri, ci] * (1 - fr) * (1 - fc) + a[ri, ci + 1] * (1 - fr) * fc +
            a[ri + 1, ci] * fr * (1 - fc) + a[ri + 1, ci + 1] * fr * fc)


def build_terrain_mesh(T, load_poly, tex_bounds, holes=None):
    """Сетка рельефа с шагом GRID внутри области: целые ячейки — двумя треугольниками (векторно),
    ячейки на краю и у дыр — обрезкой по полигону."""
    tx0, ty0, tx1, ty1 = tex_bounds
    xs = T.x0 + np.arange(T.nx) * GRID
    ys = T.y0 + np.arange(T.ny) * GRID
    X, Y = np.meshgrid(xs, ys)
    skirt_ring = load_poly.exterior
    hole_zone = None
    if holes:
        load_poly = load_poly.difference(unary_union(holes))
        hole_zone = unary_union(holes).buffer(GRID * 1.5)
        shapely.prepare(hole_zone)
    inside = shapely.contains_xy(load_poly, X, Y)
    prep = load_poly
    shapely.prepare(prep)
    nx, ny = T.nx, T.ny
    gid = np.arange(nx * ny).reshape(ny, nx)          # номер вершины узла сетки
    cnt = (inside[:-1, :-1].astype(np.int8) + inside[:-1, 1:] + inside[1:, :-1] + inside[1:, 1:])
    full = cnt == 4
    if hole_zone is not None:
        cx, cy = X[:-1, :-1] + GRID / 2, Y[:-1, :-1] + GRID / 2
        near_hole = shapely.distance(hole_zone, shapely.points(cx.ravel(), cy.ravel())).reshape(cx.shape) < GRID
        full &= ~near_hole
    else:
        near_hole = np.zeros_like(full)
    a, b = gid[:-1, :-1][full], gid[:-1, 1:][full]
    c, d = gid[1:, 1:][full], gid[1:, :-1][full]
    idx_full = np.column_stack([a, b, c, a, c, d]).reshape(-1)
    # краевые ячейки: хотя бы один угол внутри, у дыры, или граница области проходит через ячейку
    cx, cy = X[:-1, :-1] + GRID / 2, Y[:-1, :-1] + GRID / 2
    ring = prep.boundary
    edge_d = shapely.distance(ring, shapely.points(cx.ravel(), cy.ravel())).reshape(cx.shape)
    part = ~full & ((cnt > 0) | near_hole | (edge_d < GRID))
    extra, vid = [], {}

    def v(x, y):
        fi, fj = (x - T.x0) / GRID, (y - T.y0) / GRID
        i, j = round(fi), round(fj)
        if abs(fi - i) < 1e-6 and abs(fj - j) < 1e-6 and 0 <= i < nx and 0 <= j < ny:
            return int(gid[j, i])
        key = (round(x, 3), round(y, 3))
        if key not in vid:
            vid[key] = nx * ny + len(extra)
            extra.append((x, y))
        return vid[key]
    idx = []
    for j, i in zip(*np.nonzero(part)):
        x, y = xs[i], ys[j]
        cell = box(x, y, x + GRID, y + GRID)
        if not prep.intersects(cell):
            continue
        for pg in polys_of(prep.intersection(cell)):
            pts = list(pg.exterior.coords)[:-1]
            if len(pts) < 3:
                continue
            tri = earcut.triangulate_float64(np.array(pts), np.array([len(pts)], np.uint32))
            ids = [v(*p) for p in pts]
            idx += [ids[t] for t in tri]
    allv = np.vstack([np.column_stack([X.ravel(), Y.ravel()])] + ([np.array(extra)] if extra else []))
    I = np.concatenate([idx_full, np.array(idx, np.int64)])
    used, inv = np.unique(I, return_inverse=True)
    verts = allv[used]
    idx = inv
    V = np.asarray(verts)
    Hh = T.h(V[:, 0], V[:, 1])
    e = 0.5
    nx_ = T.h(V[:, 0] - e, V[:, 1]) - T.h(V[:, 0] + e, V[:, 1])
    ny_ = T.h(V[:, 0], V[:, 1] - e) - T.h(V[:, 0], V[:, 1] + e)
    N = np.column_stack([nx_, np.full(len(V), 2 * e), ny_])   # (x, up, y)
    N /= np.linalg.norm(N, axis=1)[:, None]
    pos = np.column_stack([V[:, 0], Hh, -V[:, 1]])
    nrm = np.column_stack([N[:, 0], N[:, 1], -N[:, 2]])
    uv = np.column_stack([(V[:, 0] - tx0) / (tx1 - tx0), (ty1 - V[:, 1]) / (ty1 - ty0)])
    I = np.array(idx, np.uint32).reshape(-1, 3)
    # earcut даёт обход в плоскости (x, y); в glTF (x, up, -y) лицевая сторона должна смотреть вверх
    p0, p1, p2 = pos[I[:, 0]], pos[I[:, 1]], pos[I[:, 2]]
    flip = np.cross(p1 - p0, p2 - p0)[:, 1] < 0
    I[flip] = I[flip][:, [0, 2, 1]]

    # юбка (срез «диорамы») по границе области
    ring = skirt_ring
    L = ring.length
    n = int(L / 2.0)
    pts = [ring.interpolate(L * k / n) for k in range(n + 1)]
    sx = np.array([p.x for p in pts])
    sy = np.array([p.y for p in pts])
    top = T.h(sx, sy)
    bottom = float(np.min(Hh)) - 8.0
    sp, sn, su = [], [], []
    for k in range(n):
        ax, ay, bx, by = sx[k], sy[k], sx[k + 1], sy[k + 1]
        dx, dy = bx - ax, by - ay
        ln = math.hypot(dx, dy) or 1
        nn = (dy / ln, 0.0, dx / ln)       # наружная нормаль (CCW-кольцо) в осях glTF: (nx, 0, -ny)
        A, B = (ax, top[k], -ay), (bx, top[k + 1], -by)
        A0, B0 = (ax, bottom, -ay), (bx, bottom, -by)
        for tri in ((A0, B0, B), (A0, B, A)):
            p0_, p1_, p2_ = (np.array(t) for t in tri)
            cr = np.cross(p1_ - p0_, p2_ - p0_)
            if np.dot(cr, nn) < 0:
                tri = (tri[0], tri[2], tri[1])
            for t in tri:
                sp.append(t)
                sn.append(nn)
                su.append((0.0, 0.0))
    return (pos, nrm, uv, I), (np.array(sp), np.array(sn), np.array(su)), float(np.min(Hh)), float(np.max(Hh))

# ----------------------------------------------------------------------------- ground texture


ROAD_W = {'motorway': 10, 'trunk': 9, 'primary': 7.5, 'secondary': 7, 'tertiary': 7, 'unclassified': 5.0,
          'residential': 4.5, 'living_street': 4.0, 'service': 3.6, 'pedestrian': 5, 'track': 3,
          'footway': 2.0, 'path': 1.4, 'cycleway': 2.0, 'steps': 2.5, 'bridleway': 2}
VEHICLE = ('motorway', 'trunk', 'primary', 'secondary', 'tertiary', 'unclassified', 'residential', 'living_street')
FOOT = ('footway', 'path', 'cycleway', 'steps', 'pedestrian', 'bridleway', 'track')


MAIN_ROADS = ('motorway', 'trunk', 'primary', 'secondary', 'tertiary')
BASE_COL = (124, 124, 121)      # асфальт/бетон дворов и проездов — основной цвет города
PAVING_COL = (100, 100, 98)     # тротуарная плитка — темнее
GARDEN_COL = (104, 128, 74)
GARDEN_HOUSES = ('house', 'detached', 'semidetached_house', 'bungalow', 'cabin', 'farm')


def has_sidewalk(t):
    sw = t.get('sidewalk') or t.get('sidewalk:both')
    if sw in ('no', 'none', 'separate'):
        return False
    if t['highway'] in MAIN_ROADS:
        return True
    return sw in ('both', 'left', 'right', 'yes')


def road_width(t):
    hw = t.get('highway')
    w = num(t.get('width'))
    if w:
        return w
    lanes = num(t.get('lanes'))
    if lanes and hw in VEHICLE:
        return lanes * (3.4 if hw in MAIN_ROADS else 3.0)
    if hw == 'service' and t.get('service') == 'parking_aisle':
        return 5.0
    return ROAD_W.get(hw, 3.0)


class Ground:
    """Текстура земли. Команды рисования (полигоны, линии) копятся списком, а рисуются в finish() по тайлам:
    одним изображением на всю область (12 км2 при 0,18 м/пикс. — ~2,3 ГБ) не обойтись. Сетка пикселей общая
    для всех тайлов (от угла bounds), поэтому швов между тайлами нет."""
    MARGIN = 24   # пикс. запаса вокруг тайла: толстые линии и скругления у края рисуются так же, как в соседнем

    def __init__(self, bounds):
        self.x0, self.y0, self.x1, self.y1 = bounds
        self.w = int(math.ceil((self.x1 - self.x0) / GROUND_RES))
        self.h = int(math.ceil((self.y1 - self.y0) / GROUND_RES))
        self.ops, self.bb = [], []
        self.ox = self.oy = 0
        self.img = self.d = None

    def px(self, x, y):
        return ((x - self.x0) / GROUND_RES - self.ox, (self.y1 - y) / GROUND_RES - self.oy)

    def poly(self, pg, color):
        for p in polys_of(pg):
            self.ops.append(('poly', p, color))
            self.bb.append(p.bounds)

    def line(self, coords, width, color):
        if len(coords) < 2:
            return
        a = np.asarray(coords)
        r = width / 2 + 0.5
        self.ops.append(('line', coords, width, color))
        self.bb.append((a[:, 0].min() - r, a[:, 1].min() - r, a[:, 0].max() + r, a[:, 1].max() + r))

    def dashed(self, ls, width, color, on=3.0, off=6.0):
        L = ls.length
        s = 0.0
        while s < L:
            seg = shapely.ops.substring(ls, s, min(L, s + on))
            if seg.length > 0.1:
                self.line(list(seg.coords), width, color)
            s += on + off

    # --- растеризация (в текущий тайл self.img со сдвигом self.ox, self.oy)
    def _poly(self, p, color):
        minx, miny, maxx, maxy = p.bounds
        a = self.px(minx, maxy)
        b = self.px(maxx, miny)
        W, H = self.img.size
        ox, oy = int(max(0, a[0] - 2)), int(max(0, a[1] - 2))
        ex, ey = int(min(W, b[0] + 3)), int(min(H, b[1] + 3))
        if ex <= ox or ey <= oy:
            return
        m = Image.new('L', (ex - ox, ey - oy), 0)
        md = ImageDraw.Draw(m)
        md.polygon([(u - ox, v - oy) for u, v in (self.px(*c) for c in p.exterior.coords)], fill=255)
        for r in p.interiors:
            md.polygon([(u - ox, v - oy) for u, v in (self.px(*c) for c in r.coords)], fill=0)
        self.img.paste(color, (ox, oy, ex, ey), m)

    def _line(self, coords, width, color):
        pts = [self.px(*c) for c in coords]
        wpx = max(1, int(round(width / GROUND_RES)))
        self.d.line(pts, fill=color, width=wpx, joint='curve')
        r = wpx / 2
        if wpx > 3:
            for p in (pts[0], pts[-1]):
                self.d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=color)

    def render(self, c0, r0, c1, r1):
        """Нарисовать прямоугольник пикселей [c0, c1) x [r0, r1) общей сетки."""
        m = self.MARGIN
        self.ox, self.oy = c0 - m, r0 - m
        self.img = Image.new('RGB', (c1 - c0 + 2 * m, r1 - r0 + 2 * m), BASE_COL)
        self.d = ImageDraw.Draw(self.img)
        wx0 = self.x0 + (c0 - m) * GROUND_RES
        wx1 = self.x0 + (c1 + m) * GROUND_RES
        wy1 = self.y1 - (r0 - m) * GROUND_RES
        wy0 = self.y1 - (r1 + m) * GROUND_RES
        bb = self._bb
        sel = np.nonzero((bb[:, 0] <= wx1) & (bb[:, 2] >= wx0) & (bb[:, 1] <= wy1) & (bb[:, 3] >= wy0))[0]
        for k in sel:          # порядок команд сохраняется: крупные площади снизу, разметка поверх
            op = self.ops[k]
            if op[0] == 'poly':
                self._poly(op[1], op[2])
            else:
                self._line(op[1], op[2], op[3])
        out = self.img.crop((m, m, m + c1 - c0, m + r1 - r0))
        self.img = self.d = None
        return out

    def finish(self, tiles, outdir):
        """Сохранить текстуру земли тайлами (см. ground_tiles) с лёгкой «грязью» — шумом двух масштабов."""
        self._bb = np.array(self.bb, np.float64).reshape(-1, 4)
        rng = np.random.default_rng(3)
        lo = rng.normal(1.0, 0.012, (self.h // 160 + 2, self.w // 160 + 2)).astype(np.float32)
        for n, g in enumerate(tiles):
            x0, y0, x1, y1 = g['rect']
            c0, r0 = int(round((x0 - self.x0) / GROUND_RES)), int(round((self.y1 - y1) / GROUND_RES))
            c1, r1 = int(round((x1 - self.x0) / GROUND_RES)), int(round((self.y1 - y0) / GROUND_RES))
            src = np.asarray(self.render(c0, r0, c1, r1)).astype(np.float32)
            lw = lo[r0 // 160:r1 // 160 + 2, c0 // 160:c1 // 160 + 2]
            lo_t = np.array(Image.fromarray(lw).resize(((c1 // 160 + 2 - c0 // 160) * 160, (r1 // 160 + 2 - r0 // 160) * 160),
                                                       Image.BICUBIC))[r0 % 160:r0 % 160 + (r1 - r0), c0 % 160:c0 % 160 + (c1 - c0)]
            hi = rng.normal(1.0, 0.035, (r1 - r0, c1 - c0)).astype(np.float32)
            im = Image.fromarray(np.clip(src * (lo_t * hi)[:, :, None], 0, 255).astype(np.uint8))
            if g['res'] != GROUND_RES:
                im = im.resize((int(round((x1 - x0) / g['res'])), int(round((y1 - y0) / g['res']))), Image.LANCZOS)
            dds.save_dds(im, os.path.join(outdir, g['file'].split('/')[-1]))   # BC1: в 8 раз меньше видеопамяти, чем JPG
            if n % 20 == 19:
                print('  тайлов земли готово: %d / %d' % (n + 1, len(tiles)))


def ground_tiles(tex_bounds, fine_zone):
    """Сетка тайлов текстуры земли: GTILE x GTILE м от угла tex_bounds; вблизи — GROUND_RES, дальше — GROUND_RES_FAR."""
    x0, y0, x1, y1 = tex_bounds
    out = []
    for j in range(int(round((y1 - y0) / GTILE))):
        for i in range(int(round((x1 - x0) / GTILE))):
            r = (x0 + i * GTILE, y0 + j * GTILE, x0 + (i + 1) * GTILE, y0 + (j + 1) * GTILE)
            fine = fine_zone.intersects(box(*r))
            out.append({'name': 'ground_%d_%d' % (i, j), 'rect': r, 'res': GROUND_RES if fine else GROUND_RES_FAR,
                        'file': 'textures/ground_%d_%d.dds' % (i, j)})
    return out


def split_terrain(pos, nrm, idx, tiles):
    """Разрезать сетку рельефа по тайлам текстуры (границы тайлов совпадают с линиями сетки)."""
    V = pos[:, [0, 2]] * [1, -1]            # (x, y)
    C = V[idx].mean(axis=1)
    x0, y0 = tiles[0]['rect'][0], tiles[0]['rect'][1]
    ti = np.floor((C[:, 0] - x0) / GTILE).astype(int)
    tj = np.floor((C[:, 1] - y0) / GTILE).astype(int)
    by = {(int(g['name'].split('_')[1]), int(g['name'].split('_')[2])): g for g in tiles}
    res = []
    for (i, j), g in by.items():
        m = (ti == i) & (tj == j)
        if not m.any():
            continue
        I = idx[m]
        u, inv = np.unique(I.ravel(), return_inverse=True)
        rx0, ry0, rx1, ry1 = g['rect']
        uv = np.column_stack([(V[u, 0] - rx0) / (rx1 - rx0), (ry1 - V[u, 1]) / (ry1 - ry0)])
        res.append((g, pos[u], nrm[u], uv, inv.reshape(-1, 3).astype(np.uint32)))
    return res


LANDUSE_COL = {
    'grass': (118, 150, 78), 'park': (112, 148, 76), 'garden': (112, 148, 76), 'village_green': (118, 150, 78),
    'meadow': (128, 152, 84), 'wood': (84, 118, 60), 'forest': (84, 118, 60), 'scrub': (104, 128, 70),
    'flowerbed': (140, 120, 90), 'playground': (196, 170, 128), 'pitch': (102, 140, 72),
    'parking': (98, 99, 100), 'construction': (150, 132, 104), 'industrial': (150, 146, 138),
    'railway': (128, 120, 108), 'water': (72, 112, 150), 'sand': (210, 196, 150), 'bare_rock': (150, 146, 140),
    'cemetery': (110, 135, 80), 'allotments': (126, 140, 80), 'square': (176, 172, 162),
}


def landuse_key(t):
    for k in ('natural', 'leisure', 'landuse', 'amenity', 'place'):
        v = t.get(k)
        if v in LANDUSE_COL:
            return v
    if t.get('water') or t.get('natural') == 'water':
        return 'water'
    return None


def pitch_color(t):
    s = t.get('surface', '')
    if s in ('tartan', 'clay'):
        return (172, 86, 64)
    if s in ('asphalt', 'concrete', 'paved', 'paving_stones'):
        return (110, 112, 112)
    if s in ('sand', 'dirt', 'ground'):
        return (190, 168, 128)
    return (88, 138, 70)

# ----------------------------------------------------------------------------- buildings


STYLE_FH = {'res': 3.0, 'panel': 2.8, 'brick': 3.2, 'house': 3.0, 'office': 3.6, 'ind': 4.5, 'school': 3.6,
            'shop': 4.0, 'stalinka': 3.4, 'glass': 4.2, 'tower': 2.8}
PAL = {
    'res': ['#e8dcc4', '#efe6d2', '#d9c9a8', '#e6d3b3', '#f0e8d8', '#d8d0c0', '#e9d8b0', '#cfc2ac', '#e4ddd0'],
    'panel': ['#d8d8d2', '#cfd2d0', '#e2e0d8', '#c9ccc8', '#dcd6c8'],
    'brick': ['#b9785a', '#a8664b', '#c48a68', '#ddc9a6', '#e6d6b8', '#cfb58e'],
    'house': ['#efe3c8', '#e8d6b8', '#f2eee4', '#d9c7a3', '#e3cfb0', '#c9b496', '#e6e0d2'],
    'office': ['#b8c4cc', '#c8cfd4', '#aab6bf', '#d4d6d6'],
    'ind': ['#bdb8ae', '#a9a69e', '#c4beb2', '#b3b5b2'],
    'school': ['#e9d6a8', '#f0e2c2', '#e8dcc8'],
    'stalinka': ['#e8d3a0', '#efe0b8', '#e6c9a8', '#dcd2bc', '#f0e6cc', '#e3c48f', '#d9b99a'],
    'glass': ['#f4f4f2'],
    'tower': ['#d2c9b6', '#cbc4b4', '#d6cdb9', '#c5beaf', '#cfc8ba', '#cdbfa6'],
}
ROOF_FLAT = ['#7f807c', '#8a8a86', '#75766f', '#92918b']
ROOF_PITCH = ['#7d4a3a', '#8a8f94', '#5f6a72', '#9a5a45', '#6e6e6e', '#4f6b5a', '#8b3f2f']
SHOP_KEYS = ('shop', 'amenity', 'office', 'craft')
SHOP_AMENITY = {'cafe', 'restaurant', 'fast_food', 'pharmacy', 'bank', 'bar', 'pub', 'post_office', 'dentist',
                'clinic', 'doctors', 'veterinary', 'atm', 'bureau_de_change', 'ice_cream', 'beauty'}


# Советская многоэтажка 1970–80-х (10–16 эт.) с облицовкой плиткой, пилонами и полосами лоджий — по фото
# пользователя (Набережна Перемоги 44/1 и соседние секции). Стиль ставится по признакам, это оценка:
# жилой дом/общежитие 10–16 эт., без start_date >= 1992, без building:colour / building:material,
# без названия (названные дома — обычно новые ЖК; «Гуртожиток ...» допускается).
# Ручная правка: style = tower (принудительно) или другой стиль.
TOWER_LEVELS = (10, 16)


def soviet_tower(t, levels):
    if t.get('building') not in ('apartments', 'residential', 'dormitory') or t.get('building:part'):
        return False
    if not (TOWER_LEVELS[0] <= levels <= TOWER_LEVELS[1]):
        return False
    sd = num((t.get('start_date') or '')[:4])
    if sd and sd >= 1992:
        return False
    if t.get('building:colour') or t.get('building:material') or t.get('building:cladding'):
        return False
    nm = t.get('name', '')
    if nm and 'уртожит' not in nm:
        return False
    return True


def classify(t, levels, area):
    if t.get('_style') in STYLE_FH:
        return t['_style']
    b = t.get('building:part') if t.get('building:part') not in (None, 'yes') else t.get('building', 'yes')
    if b in ('apartments', 'residential', 'dormitory', 'hotel'):
        if levels is None:
            return 'res'
        if levels >= 17:
            return 'res'
        if soviet_tower(t, levels):
            return 'tower'
        if levels >= 9:
            return 'panel'
        if levels >= 5:
            return pick(['panel', 'brick', 'res'], t.get('_series') or t.get('addr:housenumber', '') + str(area))
        if levels >= 2:
            return 'stalinka'   # 2–4-этажный многоквартирный: в Днепре это почти всегда 1940–50-е (предположение)
        return pick(['brick', 'res'], str(area))
    if b in ('house', 'detached', 'semidetached_house', 'terrace', 'bungalow', 'cabin'):
        return 'house'
    if b in ('commercial', 'office', 'retail', 'mall', 'supermarket', 'kiosk'):
        return 'office' if (levels or 1) >= 2 else 'shop'
    if b in ('industrial', 'warehouse', 'service', 'garage', 'garages', 'shed', 'transformer_tower', 'hut',
             'storage_tank', 'roof', 'carport', 'construction'):
        return 'ind'
    if b in ('school', 'kindergarten', 'university', 'college', 'hospital', 'public', 'civic', 'government'):
        return 'school' if b != 'hospital' else 'res'
    if levels and levels >= 5:
        return 'res'
    if area < 60:
        return 'ind'
    if (levels or 1) <= 2 and area < 250:
        return 'house'
    return 'res'


DEFAULT_LEVELS = {'house': 1, 'detached': 1, 'semidetached_house': 1, 'bungalow': 1, 'garage': 1, 'garages': 1,
                  'shed': 1, 'kiosk': 1, 'service': 1, 'transformer_tower': 1, 'hut': 1, 'retail': 1,
                  'commercial': 2, 'industrial': 1, 'warehouse': 1, 'school': 3, 'kindergarten': 2,
                  'hospital': 3, 'apartments': 5, 'residential': 5, 'church': 1, 'office': 3}


def heights(t, style, area):
    """-> (levels, wall_floors_height, total_height, method)."""
    H = num(t.get('height'))
    lv = num(t.get('building:levels'))
    minh = num(t.get('min_height'))
    minlv = num(t.get('building:min_level'))
    b = t.get('building', t.get('building:part', 'yes'))
    fh = STYLE_FH[style]
    if b in ('garage', 'garages', 'shed', 'kiosk', 'hut', 'transformer_tower') or (b == 'yes' and area < 40):
        fh = 2.8
    if H:
        method = 'ручная правка: height' if 'height' in t.get('_manual', ()) else 'osm:height'
        if not lv:
            lv = max(1, round((H - (minh or 0)) / fh))
            method += '; levels≈height/' + str(fh)
    elif lv:
        src = 'ручная правка' if 'building:levels' in t.get('_manual', ()) else (
            'оценка по соседним домам той же серии' if t.get('_levels_series') else 'osm')
        method = '%s: building:levels x %.1f м' % (src, fh)
    else:
        lv = DEFAULT_LEVELS.get(b)
        if lv is None:
            lv = 1 if area < 250 else 2
        method = 'оценка по типу «%s»: %d эт.' % (b, lv)
    if minh is None and minlv:
        minh = minlv * fh
    return lv, fh, H, minh or 0.0, method


# ----------------------------------------------------------------------------- типовые модели
# Хрущёвка: processed/models/khrushchyovka.glb (tools/gen_khrushchyovka.py), меши khr_2..khr_6 —
# N подъездов по 15 м, глубина 12 м, 5 этажей; фасад с подъездами смотрит в +Z glTF.
KHR_SECTION, KHR_DEPTH, KHR_HEIGHT = 15.0, 12.0, 17.0


def khrushchyovka_fit(t, pg):
    """Подходит ли пятно под типовую хрущёвку. -> dict или None.

    Автоматически: building=apartments/residential/yes, ровно 5 этажей в OSM (или apartments/residential
    без этажности — тогда 5 этажей и так берётся по умолчанию), прямоугольник (заполнение >= 0.9)
    10.5–15 x 25–100 м. Ручная правка: _model = khrushchyovka (принудительно) | none (запретить).
    """
    m = t.get('_model')
    if m == 'none' or not isinstance(pg, Polygon):
        return None
    forced = m == 'khrushchyovka'
    b = t.get('building')
    lv = num(t.get('building:levels'))
    if not forced:
        if b not in ('apartments', 'residential', 'yes') or t.get('roof:shape') not in (None, 'flat', 'gabled', 'hipped'):
            return None
        if not (lv == 5 or (lv is None and b in ('apartments', 'residential'))):
            return None
    mrr = pg.minimum_rotated_rectangle
    if not isinstance(mrr, Polygon) or (not forced and pg.area / mrr.area < 0.9):
        return None
    c = list(mrr.exterior.coords)[:4]
    if math.dist(c[0], c[1]) < math.dist(c[1], c[2]):
        c = c[1:] + c[:1]
    L, W = math.dist(c[0], c[1]), math.dist(c[1], c[2])
    if not forced and not (10.5 <= W <= 15.0 and 25.0 <= L <= 100.0):
        return None
    ux, uy = (c[1][0] - c[0][0]) / L, (c[1][1] - c[0][1]) / L
    n = int(min(6, max(2, round(L / KHR_SECTION))))
    return {'n': n, 'L': L, 'W': W, 'u': (ux, uy), 'c': (mrr.centroid.x, mrr.centroid.y), 'auto': not forced,
            'levels_src': ('оценка по соседним домам той же серии' if t.get('_levels_series') else 'osm')
            if lv == 5 else ('ручная правка' if forced else 'оценка')}


# ----------------------------------------------------------------------------- серии похожих домов
# Ряд одинаковых домов (типовая серия) должен выглядеть как серия, а соседний ряд другой серии — иначе.
# Дома считаются одной серией, если стоят рядом (<= SERIES_GAP м), это прямоугольные пластины одной ширины
# (±SERIES_DW м), одинаковой формы крыши и не противоречат друг другу по этажности.
# Серия получает общий цвет, рисунок окон, балконы и крышу; если этажность известна у большинства домов
# серии, она переносится на остальные (помечается как оценка).
SERIES_GAP, SERIES_DW = 40.0, 1.2
SERIES_TYPES = ('apartments', 'residential', 'yes', 'dormitory')


def find_series(bl, skip):
    items = []
    for k, (e, t, pg) in enumerate(bl):
        if k in skip or t.get('building') not in SERIES_TYPES or not isinstance(pg, Polygon) or pg.area < 180:
            continue
        mrr = pg.minimum_rotated_rectangle
        if not isinstance(mrr, Polygon):
            continue
        c = list(mrr.exterior.coords)[:4]
        a, b = math.dist(c[0], c[1]), math.dist(c[1], c[2])
        L, W = max(a, b), min(a, b)
        if L < 18 or pg.area / mrr.area < 0.85:
            continue
        items.append({'k': k, 'pg': pg, 'W': W, 'lv': num(t.get('building:levels')),
                      'roof': t.get('roof:shape') or 'flat', 'H': num(t.get('height'))})
    if not items:
        return {}
    tree = shapely.STRtree([it['pg'] for it in items])
    parent = list(range(len(items)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, a in enumerate(items):
        for j in tree.query(a['pg'].buffer(SERIES_GAP)):
            j = int(j)
            if j <= i:
                continue
            b = items[j]
            if abs(a['W'] - b['W']) > SERIES_DW or a['roof'] != b['roof']:
                continue
            if a['lv'] and b['lv'] and a['lv'] != b['lv']:
                continue
            if a['pg'].distance(b['pg']) > SERIES_GAP:
                continue
            parent[root(i)] = root(j)
    groups = {}
    for i in range(len(items)):
        groups.setdefault(root(i), []).append(items[i])
    out = {}
    for g in groups.values():
        if len(g) < 2:
            continue
        key = 'series/%d' % min(bl[it['k']][0]['id'] for it in g)
        known = [it['lv'] for it in g if it['lv']]
        lv = None
        if known:
            best = max(set(known), key=known.count)
            if known.count(best) >= 0.75 * len(known):
                lv = best
        for it in g:
            out[it['k']] = {'key': key, 'size': len(g), 'levels': lv}
    return out


# ----------------------------------------------------------------------------- уникальные здания-модели
# Готовые детальные модели вместо контура OSM. pos — центр контура OSM, высота — по рельефу под контуром;
# az — азимут оси −Z модели (по часовой от севера). hide — узлы модели, которые на карте не нужны.
# parts — соседние контуры OSM, которые уже есть в модели (узел модели -> OSM id или список id): сами они не
# строятся, а клик по такому узлу показывает карточку своего здания (первого в списке).
# cover — контур OSM территории, которую модель занимает целиком: здания, большая часть которых лежит в нём,
# не строятся (их карточки остаются и указывают на модель), деревья внутри не ставятся.
# offset [dx, dy] — точка установки модели сдвинута от центра контура; ключ node/... — ориентир по точке
# (не здание): карточка для него собирается синтетически после цикла зданий, модель ставится в точку.
MODEL_LANDMARKS = {
    'way/207172085': {
        'file': '../buildings/ozerka/ozerka.glb', 'node': 'Market_Ozerka', 'az': 0.0, 'hide': ['Ground'],
        'height': 17.1, 'levels': 2, 'z': 'min', 'cover': 'way/61335323',
        'note': 'Центральний міський ринок «Озерка»: отдельная модель buildings/ozerka на всю территорию рынка '
                '(по фото пользователя: ангар с полукруглой крышей, витраж-арка с надписью «Озерка» и ангелом, '
                'жёлтый пояс «ЦЕНТРАЛЬНИЙ РИНОК», крылья с красным зубчатым фризом, «eva», «Эра цветов», '
                '«ОБУВЬ / ЛЮСТРЫ», ротонда на углу Майдану Озерного, плотные крытые ряды восток — запад, '
                'по периметру глухие тыльные стены рядов и киоски); расположение рядов условное, высоты — оценка',
    },
    'way/148692040': {
        'file': '../buildings/trc/trc.glb', 'node': 'TRC_Priozerny', 'az': 0.0, 'hide': ['Ground'],
        'height': 25.8, 'levels': 6, 'z': 'min',
        'parts': {'Teremok': 'way/148691989', 'Annex': 'way/148692003'},
        'part_info': {'Teremok': {'levels': 2, 'height': 10.5}, 'Annex': {'levels': 1, 'height': 4.2}},
        'note': 'ТРЦ «Приозерний»: отдельная модель buildings/trc (по фото пользователя: стеклянный восточный фасад '
                'с белой ступенчатой «лестницей», стеклянный цилиндр на СВ углу, вход с красным порталом и '
                'вертикальной надписью на северном фасаде, красный объём крытого бассейна на крыше до ~37 м, '
                'рекламные щиты обобщённые); положение деталей — оценка по фото. В модель входят магазин '
                '«Теремок» и одноэтажная пристройка',
    },
'way/32202705': {
        'file': '../buildings/theatre/theatre.glb', 'node': 'Theatre_Mushlia', 'az': 113.0, 'hide': ['Water'],
        'height': 21.7, 'z': 'max',
        'note': 'Літній театр «Мушля» (парк ім. Л. Глоби): отдельная модель buildings/theatre (оболонка-сідло, '
                'высоты — оценка по фото); поставлена по центру контура OSM, вода модели скрыта',
    },
    'way/1211198125': {
        'file': '../buildings/theatre2/theatre2.glb', 'node': 'Academic_Theatre', 'az': 0.0, 'hide': [],
        'height': 20.3, 'levels': 3, 'z': 'min', 'cover': 'way/30889180', 'cover_buffer': 2.0,
        'note': 'Дніпровський академічний театр: план и направление из OSM way/1211198125; '
                'перекрывающиеся контуры корпуса, сцены и колонн объединены отдельной моделью. '
                'Высоты объёмов из OSM; фасады, капители, фронтон и обобщённые скульптуры — оценка по трём фото пользователя',
    },
    'way/1479977683': {
        'file': '../buildings/athlant/athlant.glb', 'node': 'ZhK_Atlant', 'az': 0.0, 'hide': ['Ground'],
        'height': 39.8, 'levels': 12, 'z': 'min',
        'parts': {'Atlant_K': 'way/1221531503', 'Atlant_B': 'way/1479977682', 'Atlant_A': 'way/1479977681',
                  'Atlant_M': 'way/1479977680'},
        'part_info': {k: {'levels': 12, 'height': 39.8} for k in ('Atlant_K', 'Atlant_B', 'Atlant_A', 'Atlant_M')},
        'note': 'ЖК «Атлант» (вул. Володимира Антоновича, 36): отдельная модель buildings/athlant по фото '
                'пользователя на пять смыкающихся корпусов 36-К, 36-Д, 36-Б, 36-А, 36-М вокруг двора. Светлые '
                'кирпичные пилястры, эркеры с деревянными рамами и коваными ограждениями, зеркальные витражи, '
                'коричневые простенки, ступенчатые надстройки на углах; на улицу (восток, юг) — стеклянный подиум '
                'магазинов. Этажность (12), высоты и состав модулей фасадов — оценка по фото',
    },
    'way/1153608329': {
        'file': '../buildings/mayak/mayak.glb', 'node': 'ZhK_Mayak', 'az': 0.0, 'hide': ['Ground'],
        'height': 127.0, 'levels': 36, 'z': 'min',
        'note': 'ЖК «MAYAK» (вул. Січеславська Набережна, 53-А), самое высокое здание города: отдельная модель '
                'buildings/mayak по фото пользователя. Башня из высокого корпуса с косым верхом (серые кассеты '
                'с «шахматными» окнами, кирпичный северный фасад с колонной балконов) и низкого корпуса с коньком; '
                'стилобат из тёмного кирпича с навесом-поясом на колоннах к набережной. Высота 127 м — из открытых '
                'источников, не из документации; раскладка корпусов, уклоны кровель и детали — оценка по фото',
    },
    'relation/3206479': {
        'file': '../buildings/menorah/menorah.glb', 'node': 'Menorah_Center', 'az': 0.0, 'hide': ['Ground'],
        'height': 80.0, 'levels': 20, 'z': 'min',
        'parts': {'Golden_Rose': ['way/83052069', 'way/1209178619', 'way/1209178620', 'way/1209178621',
                                  'way/1209178622', 'way/1209178623'],
                  'Annex_East': 'way/83052074', 'Annex_South': 'way/313806026', 'Wing_North': 'way/1209178624'},
        'part_info': {'Golden_Rose': {'levels': 2, 'height': 14.8}, 'Annex_East': {'levels': 4, 'height': 13.6},
                      'Annex_South': {'levels': 2, 'height': 8.0}, 'Wing_North': {'levels': 2, 'height': 8.0}},
        'note': 'Многофункциональный центр «Менора» (вул. Шолом-Алейхема, 4): отдельная модель buildings/menorah '
                'по фото пользователя. Семь башен-«свечей» буквой «Г» (квадраты 20 м и высоты 24.5/42/59.5/77 м — '
                'из building:part OSM) с кремовой облицовкой, лентами зеркальных окон, двумя рядами узких окон с '
                'бронзовыми решётками и тёмными утопленными углами; на башнях стеклянные «короны» (контуры OSM). '
                'Во дворе — синагога «Золота Роза» с коринфским портиком и фронтоном со звездой Давида, белые '
                'пристройки. Ритм этажей 3.5 м, высоты синагоги и восточной пристройки, детали — оценка по фото',
    },
    'way/1331908773': {
        'file': '../buildings/most/most.glb', 'node': 'Most_City', 'az': 0.0, 'hide': ['Ground'],
        'height': 45.1, 'levels': 8, 'z': 'min',
        'parts': {'Tower_North': 'way/82817333', 'Tower_South': 'relation/20271340'},
        'part_info': {'Tower_North': {'levels': 27, 'height': 105.0}, 'Tower_South': {'levels': 20, 'height': 83.4}},
        'note': 'Комплекс «Мост-Сити» (вул. Королеви Єлизавети ІІ, 2): отдельная модель buildings/most по фото '
                'пользователя. ТРЦ по 12 частям building:part OSM (6–8 эт.): облицовка из серо-бежевых плит, низ из '
                'тёмного кирпича, витрины с вывесками магазинов OSM, рекламные щиты; консоль над входом на углу с '
                'буквами «МОСТ / СИТИ ЦЕНТР», стеклянная пирамида и куб «МОСТ» на крыше, парковка на крыше '
                'восточных корпусов, мостик над проездом. Две круглые башни на кольцевых паркингах: южная '
                '(бизнес-центр, барабан с вывеской «РАДАБАНК», ~82 м) и северная (ЖК «Мост-сіті», решётчатая '
                'корона, колонна балконов, крыша ~99 м по открытым источникам). Этаж ТРЦ 3.8 м, состав этажей '
                'башен, расстановка витрин и щитов, тексты щитов — оценка по фото',
    },
    'node/2403137493': {
        'file': '../buildings/wheel/wheel.glb', 'node': 'Wheel_Globy', 'az': 0.0, 'hide': ['Ground'],
        'height': 29.0, 'levels': 1, 'z': 'centre',
        'parts': {'Rotunda': 'way/1176471503'},
        'part_info': {'Rotunda': {'levels': 1, 'height': 5.6}},
        'note': 'Оглядове колесо (парк ім. Л. Глоби): отдельная модель buildings/wheel по фото пользователя '
                '(верхняя дорожка на краю парка; второе фото — склон и ротонда). Двойной обод R12.5 м, ось '
                '16.5 м (верх ~29 м; высота колеса 28 м — из открытых источников), 18 кабинок, две синие '
                'А-опоры, посадочная платформа; цвета кабинок условны. Плоскость колеса — азимут 111° '
                '(ось 21°): параллельно длинным фасадам соседних домов; со стороны парка на второй фотографии '
                'колесо видно почти с ребра — так и должно быть. Стоит по точке node/2403137493 внутри парка '
                'у его границы, на гребне холма (контур way/1176471503 — не колесо, а круглая ротонда '
                'в ~18 м к юго-западу внизу склона: отдельный узел Rotunda той же модели, клик по ней '
                'показывает карточку way/1176471503). Холм: гребень вдоль стороны парка (азимут 21°) и '
                'площадка под колесом приподняты над DEM на ~3.4 м (Terrain.raise_wheel_hill, оценка по '
                'фото). Периметр огорожен: проходы только по концам плоскости колеса с грунтовых троп от '
                'парковых дорожек (картовые дорожки рядом ведут не к колесу); внутри ограждения деревья '
                'не ставятся, за ним в зелёной зоне — плотный рассеянный лес, коридоры подходов чистые '
                '(trees в build_scene)',
    },
    'way/89596718': {
        'file': '../buildings/firestation/firestation.glb', 'node': 'Fire_Station', 'az': 0.0, 'hide': ['Ground'],
        'height': 18.8, 'levels': 2, 'z': 'min',
        'parts': {'FS_Wing_S': 'way/89596750', 'FS_Wing_N': 'way/89596843', 'FS_Rear': 'way/89596717',
                  'FS_Rear_69': 'way/89596841'},
        'part_info': {'FS_Wing_S': {'levels': 1, 'height': 8.0}, 'FS_Wing_N': {'levels': 1, 'height': 8.0},
                      'FS_Rear': {'levels': 2, 'height': 7.1}, 'FS_Rear_69': {'levels': 2, 'height': 9.0}},
        'note': 'Пожарная часть (amenity=fire_station, адрес «2», фасад на проезд бульв. Батальйону «Дніпро»): '
                'отдельная модель buildings/firestation по фото пользователя. Двухэтажное депо из крашеного '
                'кремового кирпича: шесть арочных ворот с эмблемами, пары окон с кирпичными сандриками, шахматный '
                'пояс и карниз с сухариками, розовый ризалит с фигурным щипцом; над ним башня со срезанными углами '
                '(транспарант «ЗАПОБІГТИ. ВРЯТУВАТИ. ДОПОМОГТИ.», «101», круглое окно), шиферная вальмовая кровля. '
                'В модель входят одноэтажные крылья с красной металлочерепицей (южное — гаражи, северное — музей) и '
                'два корпуса во дворе: низкий с плоской кровлей и серый бетонный Старокозацька, 69 с мачтой связи. '
                'Высоты, уклоны кровель, задние фасады и высота мачты — оценка по фото',
    },
    'way/90224171': {
        'file': '../buildings/arena/arena.glb', 'node': 'Arena_Tower', 'az': 0.0, 'hide': ['Ground'],
        'height': 86.0, 'levels': 24, 'z': 'min',
        'parts': {'Arena_Stadium': ['relation/9080596', 'relation/18271473', 'relation/18271474'], 'Arena_West': 'way/1332602769',
                  'Arena_North': 'way/1332628949'},
        'part_info': {'Arena_Stadium': {'levels': 5, 'height': 24.5}, 'Arena_West': {'levels': 4, 'height': 15.3},
                      'Arena_North': {'levels': 1, 'height': 5.0}},
        'note': 'Бизнес-центр «Арена-Тауер» (вул. Костомарівська, 4): отдельная модель buildings/arena по фото '
                'пользователя. Три стеклянные пластины по глубине ступенями вверх к стадиону (69.9 / 76.5 / 83.1 м, '
                'надстройка до 86 м — height OSM), тёмное зеркальное стекло, торцы в серебристых алюминиевых '
                'лопатках, на фасаде к улице десять серебристых рёбер с подсветкой, расходящихся дугами у земли; '
                'террасы с зонтами на кровлях. В модель упрощённо входит стадион «Дніпро-Арена» (relation/9080596 '
                'и кровля relation/18271473 со стеклянной полосой relation/18271474): белая кровля-кольцо, синий фриз, белая ферма с V-опорами, чаша синих '
                'трибун с буквами «FC DNIPRO», западный корпус трибуны и терраса у северного входа. Высоты пластин, '
                'отметка поля, высота кровли, число рядов и детали — оценка по фото',
    },
    'way/879673388': {
        'file': '../buildings/novodvoryansky/novodvoryansky.glb', 'node': 'ZhK_Novodvoryansky', 'az': 0.0,
        'hide': ['Ground'], 'height': 84.3, 'levels': 26, 'z': 'min',
        'note': 'ЖК «Новодворянський» (вул. Володимира Вернадського, 29-К): отдельная модель buildings/novodvoryansky '
                'по фото пользователя. Башня ~32 × 32 м: коричневые пилястры делят каждый фасад на колонки окон в '
                'кремовой облицовке и среднюю колонку лоджий со стеклянными ограждениями, угловые балконы выступают '
                'за оба фасада, остеклённые «рамы» ярко-оранжевого цвета на 2–3 этажа в шахматном порядке, '
                'коричневые пояса, два верхних этажа сплошь остеклены, на крыше терраса с перголой. С юга и запада — '
                'подиум с двусветными магазинами и террасой на кровле. Высоты этажей (магазины 6 м, далее 3.1 м), '
                'размер башни и положение подиума в контуре OSM, рамы на восточном и западном фасадах — оценка по фото',
    },    'way/1221527240': {
        'file': '../buildings/iq-house/iq_house.glb', 'node': 'ZhK_iQ_House', 'az': 0.0, 'hide': ['Ground'],
        'height': 73.9, 'levels': 20, 'z': 'min',
        'parts': {'IQ_House5': 'way/1290954329'},
        'part_info': {'IQ_House5': {'levels': 11, 'height': 38.8}},
        'note': 'ЖК «iQ-House» (вул. Володимира Моссаковського, 7): отдельная модель buildings/iq-house по фото '
                'пользователя. Дом переменной этажности буквой «П» с двором на северо-восток (по ЛУН: 5 секций, 9–11, '
                '15 и 20 этажей; третье крыло вдоль вул. Моссаковського — дом 5, way/1290954329, 11 эт.): на южном '
                'углу блок 11 эт. с витринами в оранжевой раме, синим поясом-козырьком и террасой с белыми перголами, '
                'за ним по длинному крылу башня 20 эт. (оранжевый верх, синяя вертикаль «лесенкой», синяя крышная '
                'котельная), дальше секция 15 эт.; короткое крыло — серый корпус 9 эт. и уступ 11 эт. с оранжевым '
                'поясом. Белая облицовка вентфасада: снаружи горизонтальные синие и оранжевые пояса, во дворе — высокие '
                'вертикальные синие рамы лоджий, красные и тёмно-серые пластины; выносные балконы. '
                'Какая секция какой высоты и где, высоты этажей (4.2 + 3.3 м), дворовые фасады — оценка по фото',
    },
    'way/151360605': {
        'file': '../buildings/amsterdam/amsterdam.glb', 'node': 'ZhK_Amsterdam', 'az': 0.0, 'hide': ['Ground'],
        'height': 41.1, 'levels': 7, 'z': 'min',
        'parts': {'Amsterdam_2': 'way/228895352', 'Amsterdam_Office': 'way/151360601'},
        'part_info': {'Amsterdam_2': {'levels': 4, 'height': 20.5}, 'Amsterdam_Office': {'levels': 3, 'height': 14.2}},
        'note': 'Комплекс «Амстердам» (у парка Шевченко, addr 15): отдельная модель buildings/amsterdam по фото '
                'пользователя. «Псевдосредневековый» голландский облик среди современных башен: Г-образный корпус из '
                'красного кирпича — ряд узких домов-щипцов с крутыми кровлями из тёмного фальцевого металла и '
                'дымниками, между ними утопленные стеклянные эркеры со стеклянными щипцами и чёрными балконами, окна '
                'с серыми рамами крестом, французские балконы в чердаках; на северо-западном углу квадратная башня '
                'со шпилем. Выше по склону — второй ряд домов-щипцов «Амстердам 2» (way/228895352), вдоль набережной — '
                'трёхэтажный кирпичный офисный подиум (Січеславська Набережна, 53, way/151360601) со стеклянными '
                'лестничными вставками, павильонами на кровле и сквозным проездом. 7 этажей — SkyscraperPage '
                '(в OSM 4); раскладка щипцов и эркеров, высоты этажей и цоколя, этажность «Амстердама 2» (3 по OSM '
                '+ мансарда) и подиума, невидимые на фото фасады — оценка по фото',
    },
    'way/32202196': {
        'file': '../buildings/railway/railway.glb', 'node': 'Railway_Station', 'az': 0.0, 'hide': ['Ground'],
        'height': 26.0, 'levels': 3, 'z': 'min',
        # навесы над платформами (building=roof OSM, 45 контуров) — узел Platforms модели, на карте не строятся
        'parts': {'Platforms': ['way/1333696569', 'way/1333696570', 'way/1333696571', 'way/1333696572',
                                 'way/1333696573', 'way/1333696574', 'way/1333760738', 'way/1333760739',
                                 'way/1333760740', 'way/1334181254', 'way/1334181255', 'way/1334181256',
                                 'way/1334183253', 'way/1334183254', 'way/1334183255', 'way/1334183256',
                                 'way/1334183257', 'way/1334183258', 'way/1334183259', 'way/1334183260',
                                 'way/1334183261', 'way/1334183262', 'way/1334183263', 'way/1334183264',
                                 'way/1334183265', 'way/1334183266', 'way/1334183267', 'way/1334183268',
                                 'way/1334183269', 'way/1334183270', 'way/1334183271', 'way/1334183272',
                                 'way/1334183273', 'way/1334183479', 'way/1334183480', 'way/1334183481',
                                 'way/1334183482', 'way/1334183483', 'way/1334183484', 'way/1334185203',
                                 'way/1334185204', 'way/1334185205', 'way/1334277142', 'way/1334277143',
                                 'way/1334277144']},
        'part_info': {'Platforms': {'levels': 1, 'height': 5.6}},
        'note': 'Вокзал Дніпро-Головний: отдельная модель buildings/railway по фото пользователя и 80 частям '
                'building:part OSM (высоты башен, зала, колоннад, крыльев, павильонов; колонны — по точкам OSM). '
                'Две башни 26 м с верхним ярусом в пилястрах и рёбрах; между ними арка с рустованным архивольтом, '
                'витражом с часами, портиком из 6 столбов и широкой лестницей, над ней золотой тризуб, аттик '
                'с фронтоном и флагом; по сторонам колоннады с коринфскими капителями на стилобате, за ними '
                'крылья с полукруглыми окнами в аттике, буквами «ВОКЗАЛ» и тёмными вальмовыми кровлями; '
                'переходы и торцевые павильоны с большим арочным окном (к восточному — лестница). С тыла — такая же '
                'арка и буквы «ДНІПРО». В модель входят платформы (OSM railway=platform), навесы над ними '
                '(building=roof: стеклянные своды и плоские полосы, клик показывает их карточку) и синий '
                'ферменный пешеходный мост над путями (way/64580256, только часть в границах карты) с лестницами на платформы (highway=steps). Высота навесов и моста, кровли, окна невидимых фасадов, тыльные '
                'буквы — оценка по фото',
    },
}


# Особые объекты: общими средствами их не построить, нужна отдельная модель (как buildings/trc). Пока они строятся
# как есть (по building:part OSM или простым объёмом), а на карте помечены подписью «на доработку» и записью
# в карточке. also — другие контуры OSM того же объекта (мосты из нескольких линий, группа ракет);
# style — стиль простого объёма вместо подобранного по тегам (без окон жилого дома).
UNIQUE_TODO = {
    'relation/6428027': {'name': 'Спасо-Преображенський собор',
                         'note': 'собор с куполом и колоннадой; сейчас — по building:part OSM'},
    'way/81127799': {'name': 'Свято-Троїцький собор', 'note': 'собор с куполами; сейчас — по building:part OSM'},
    'relation/2828442': {'name': 'Готель «Парус»', 'note': 'недостроенная высотка-«парус»; сейчас — по building:part OSM'},
    'relation/19249338': {'name': 'Театр опери та балету', 'note': 'здание театра; сейчас — по building:part OSM'},
    'way/1211225765': {'name': 'Ракети (Циклон-3, 8К99, 8К11)', 'style': 'ind',
                       'also': ['way/1211225766', 'way/1211225767'],
                       'note': 'ракеты-экспонаты; сейчас — простые объёмы по контуру и высоте OSM'},
    'way/27015123': {'name': 'Центральний міст', 'also': ['way/32301175'],
                     'note': 'мост через Дніпро; над рекой мосты пока не строятся (на воде не нарисованы)'},
    'way/83922270': {'name': 'Старий міст', 'also': ['way/83922273', 'way/46490370'],
                     'note': 'автомобильно-железнодорожный мост через Дніпро; над рекой пока не строится'},
    'way/27831123': {'name': 'Мерефо-Херсонський міст',
                     'note': 'железнодорожный мост на Монастирський острів; над рекой пока не строится'},
}
UNIQUE_OF = {a: k for k, v in UNIQUE_TODO.items() for a in [k] + v.get('also', [])}

class Builder:
    def __init__(self, T):
        self.T = T
        self.tiles = {}
        self.fp_tree, self.fp, self.fp_bid = None, [], []

    def mesher(self, x, y, tier):
        sz = TILE_CONTEXT if tier == 'context' else TILE
        k = (sz, int(math.floor(x / sz)), int(math.floor(y / sz)))
        t = self.tiles.setdefault(k, {})
        if tier not in t:
            t[tier] = Mesher()
        return t[tier]

    # --- примитивы
    def wall_band(self, M, a, b, z0, z1, mat, col, bid, bay=None, vbase=None, fh=None, offset=0.0, cells=(1, 1),
                  uoff=0.0, voff=0.0):
        (x0, y0), (x1, y1) = a, b
        dx, dy = x1 - x0, y1 - y0
        L = math.hypot(dx, dy)
        if L < 0.05 or z1 - z0 < 0.02:
            return
        nx, ny = dy / L, -dx / L
        if offset:
            x0, y0, x1, y1 = x0 + nx * offset, y0 + ny * offset, x1 + nx * offset, y1 + ny * offset
        if bay:
            nb = max(1, round(L / bay))
            u0, u1 = uoff, uoff + nb / cells[0]
            v0 = voff + 1 - (z0 - vbase) / (fh * cells[1])
            v1 = voff + 1 - (z1 - vbase) / (fh * cells[1])
        else:
            u0, u1 = 0.0, L / 3.0
            v0, v1 = -z0 / 3.0, -z1 / 3.0
        M.quad(mat, (x0, y0, z0), (x1, y1, z0), (x1, y1, z1), (x0, y0, z1),
               (u0, v0), (u1, v0), (u1, v1), (u0, v1), col, bid, normal=(nx, ny, 0.0))

    def flat(self, M, poly, z, mat, col, bid, up=True, uvs=4.0):
        poly = orient(poly, 1.0)
        rings = [list(poly.exterior.coords)[:-1]] + [list(r.coords)[:-1] for r in poly.interiors]
        rings = [r for r in rings if len(r) >= 3]
        if not rings:
            return
        verts = np.array([p for r in rings for p in r])
        ends = np.cumsum([len(r) for r in rings]).astype(np.uint32)
        tri = earcut.triangulate_float64(verts, ends)
        nrm = (0, 0, 1.0) if up else (0, 0, -1.0)
        for i in range(0, len(tri), 3):
            pts = [(verts[k][0], verts[k][1], z) for k in tri[i:i + 3]]
            uv = [(verts[k][0] / uvs, -verts[k][1] / uvs) for k in tri[i:i + 3]]
            M.tri(mat, pts, uv, col, bid, normal=nrm)

    def ring_tri(self, M, outer, inner, z, mat, col, bid):
        """Плоское кольцо (полигон с дыркой) — верх парапета."""
        try:
            g = outer.difference(inner)
        except Exception:
            return
        for p in polys_of(g):
            self.flat(M, p, z, mat, col, bid)

    def box(self, M, cx, cy, ax, w, d, z0, z1, mat, col, bid, roof_mat=None, roof_col=None):
        ux, uy = math.cos(ax), math.sin(ax)
        vx, vy = -uy, ux
        c = [(cx + ux * sw * w / 2 + vx * sd * d / 2, cy + uy * sw * w / 2 + vy * sd * d / 2)
             for sw, sd in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        for i in range(4):
            self.wall_band(M, c[i], c[(i + 1) % 4], z0, z1, mat, col, bid)
        self.flat(M, Polygon(c), z1, roof_mat or mat, roof_col or col, bid)

    def cornice(self, M, poly, z0, z1, out, col, bid):
        try:
            g = poly.buffer(out, join_style='mitre', mitre_limit=2.0)
        except Exception:
            return
        if not isinstance(g, Polygon):
            return
        g = orient(g, 1.0)
        ring = list(g.exterior.coords)
        for i in range(len(ring) - 1):
            self.wall_band(M, ring[i], ring[i + 1], z0, z1, 'wall_plain', col, bid)
        for p in polys_of(g.difference(poly)):
            self.flat(M, p, z1, 'wall_plain', col, bid)
            self.flat(M, p, z0, 'wall_plain', mul(col, 0.8), bid, up=False)

    def balconies(self, M, rec, poly, style, lv, fl0, fh, wall, bid):
        """Вертикальные «стояки» балконов/лоджий на длинных фасадах. Шаг, доля остеклённых и т.п. —
        детерминированно по id здания (это стилизация: реальное положение балконов не известно)."""
        hh = h32(rec.get('series') or rec['id'] + 'balc')
        rnd = random.Random(hh)
        bay = textures.BAY_W[style]
        period = [2, 3, 2, 4, 3][hh % 5]
        phase = (hh >> 4) % period
        glz = 0.0 if style == 'stalinka' else [0.35, 0.6, 0.85][(hh >> 8) % 3]
        dep = 0.85 if style == 'stalinka' else (1.2 if style == 'panel' else 1.05)
        ring = list(orient(poly, 1.0).exterior.coords)
        edges = sorted(((math.dist(ring[i], ring[i + 1]), i) for i in range(len(ring) - 1)), reverse=True)
        if not edges or edges[0][0] < 9:
            return
        use = [i for L, i in edges if L >= max(9.0, 0.75 * edges[0][0])][:4]
        c_glz, c_open, c_slab = lin((0.92, 0.92, 0.91)), lin(mul(wall, 0.9)), lin(mul(wall, 0.8))
        budget = 180
        for i in use:
            a, b = ring[i], ring[i + 1]
            L = math.dist(a, b)
            ux, uy = (b[0] - a[0]) / L, (b[1] - a[1]) / L
            nx, ny = uy, -ux
            mx, my = (a[0] + b[0]) / 2 + nx * 4, (a[1] + b[1]) / 2 + ny * 4
            if self.blocked(mx, my, rec['bid']):     # глухая стена к соседнему зданию
                continue
            nb = max(1, round(L / bay))
            be = L / nb
            w = min(be * 0.86, 3.2) if style != 'stalinka' else min(be * 0.6, 1.9)
            for k in range(nb):
                if (k - phase) % period or (nb > 3 and k in (0, nb - 1)):
                    continue
                s = (k + 0.5) * be
                px, py = a[0] + ux * s, a[1] + uy * s
                p0, p1 = (px - ux * w / 2, py - uy * w / 2), (px + ux * w / 2, py + uy * w / 2)
                q0, q1 = (p0[0] + nx * dep, p0[1] + ny * dep), (p1[0] + nx * dep, p1[1] + ny * dep)
                stack_glz = rnd.random() < glz
                for f in range(1, lv):
                    if budget <= 0:
                        return
                    budget -= 1
                    z = fl0 + f * fh
                    g = stack_glz if rnd.random() > 0.15 else not stack_glz
                    slab = Polygon([p0, p1, q1, q0])
                    self.flat(M, slab, z - 0.14, 'wall_plain', c_slab, bid, up=False)
                    for A, B in ((q0, q1), (p0, q0), (q1, p1)):
                        self.wall_band(M, A, B, z - 0.14, z, 'wall_plain', c_slab, bid)
                    if g:
                        zt = z + fh - 0.18
                        self.wall_band(M, q0, q1, z, zt, 'balcony_glz', c_glz, bid, bay=w, vbase=z, fh=zt - z)
                        self.wall_band(M, p0, q0, z, zt, 'balcony_glz', c_glz, bid, bay=dep, vbase=z, fh=zt - z)
                        self.wall_band(M, q1, p1, z, zt, 'balcony_glz', c_glz, bid, bay=dep, vbase=z, fh=zt - z)
                        self.flat(M, slab, zt, 'wall_plain', c_slab, bid)
                    else:
                        self.flat(M, slab, z, 'wall_plain', c_slab, bid)
                        zt = z + 1.0
                        for A, B in ((q0, q1), (p0, q0), (q1, p1)):
                            self.wall_band(M, A, B, z, zt, 'wall_plain', c_open, bid)
                            self.wall_band(M, B, A, z, zt, 'wall_plain', mul(c_open, 0.85), bid, offset=0.08)

    def tower_fins(self, M, rec, poly, z0, wall_top, wall, bid):
        """Пилоны «советской многоэтажки»: вертикальные рёбра по границам пролётов фасада (совпадают с сеткой
        текстуры facade_tower) на всю высоту и выше парапета — гребёнка по верху, как на фото. Углы контура
        и стыки с соседними секциями (глухие стены) без рёбер."""
        bay = textures.BAY_W['tower']
        w, dep, over = 0.34, 0.42, 0.75
        c_fin, c_top = lin(mul(wall, 1.02)), lin(mul(wall, 0.9))
        ring = list(orient(poly, 1.0).exterior.coords)
        for i in range(len(ring) - 1):
            a, b = ring[i], ring[i + 1]
            L = math.dist(a, b)
            nb = max(1, round(L / bay))
            if nb < 2:
                continue
            ux, uy = (b[0] - a[0]) / L, (b[1] - a[1]) / L
            nx, ny = uy, -ux
            mx, my = (a[0] + b[0]) / 2 + nx * 4, (a[1] + b[1]) / 2 + ny * 4
            if self.blocked(mx, my, rec['bid']):
                continue
            ax = math.atan2(uy, ux)
            for k in range(1, nb):
                s = k * L / nb
                px, py = a[0] + ux * s + nx * dep / 2, a[1] + uy * s + ny * dep / 2
                self.box(M, px, py, ax, w, dep, z0, wall_top + over, 'wall_plain', c_fin, bid, 'wall_plain', c_top)

    def hexa(self, M, c, mat, col, bid):
        """Выпуклый шестигранник: c — 8 точек (x, y, z): 0-3 низ, 4-7 верх в том же порядке."""
        c = [np.asarray(p, float) for p in c]
        cen = np.mean(c, axis=0)
        for f in ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
            P = [tuple(c[i]) for i in f]
            n = tuple(np.mean([c[i] for i in f], axis=0) - cen)
            M.quad(mat, *P, (0, 0), (1, 0), (1, 1), (0, 1), col, bid, normal=n)

    def slab(self, M, p0, p1, z0a, z0b, depth, thick, mat, col, bid, out=0.0):
        """Плита вдоль фасада от p0 до p1 (наружу на depth), низ на z0a у p0 и z0b у p1, толщина thick."""
        L = math.dist(p0, p1)
        ux, uy = (p1[0] - p0[0]) / L, (p1[1] - p0[1]) / L
        nx, ny = uy, -ux
        a0 = (p0[0] + nx * out, p0[1] + ny * out)
        a1 = (p1[0] + nx * out, p1[1] + ny * out)
        b0 = (a0[0] + nx * depth, a0[1] + ny * depth)
        b1 = (a1[0] + nx * depth, a1[1] + ny * depth)
        self.hexa(M, [(*a0, z0a), (*a1, z0b), (*b1, z0b), (*b0, z0a),
                      (*a0, z0a + thick), (*a1, z0b + thick), (*b1, z0b + thick), (*b0, z0a + thick)], mat, col, bid)

    def blocked(self, x, y, bid):
        if self.fp_tree is None:
            return False
        q = Point(x, y)
        for k in self.fp_tree.query(q):
            if self.fp_bid[k] != bid and self.fp[k].contains(q):
                return True
        return False

    # --- крыши
    def pitched(self, M, poly, z, rh, shape_, col, wall_col, bid):
        mrr = poly.minimum_rotated_rectangle
        rect = isinstance(mrr, Polygon) and poly.area / max(mrr.area, 1e-6) > 0.75
        if rect and shape_ in ('gabled', 'hipped', 'skillion', 'half-hipped', 'gambrel', 'mansard', 'saltbox'):
            c = list(mrr.exterior.coords)[:4]
            e0 = math.dist(c[0], c[1])
            e1 = math.dist(c[1], c[2])
            if e0 < e1:
                c = c[1:] + c[:1]
                e0, e1 = e1, e0
            # c0->c1 длинная сторона (L = e0), c1->c2 короткая (W = e1); выносим карниз на 0.3 м
            cx, cy = mrr.centroid.x, mrr.centroid.y
            ux, uy = (c[1][0] - c[0][0]) / e0, (c[1][1] - c[0][1]) / e0
            vx, vy = (c[2][0] - c[1][0]) / e1, (c[2][1] - c[1][1]) / e1
            L, W = e0 / 2 + 0.3, e1 / 2 + 0.3

            def Pt(s, t, zz):
                return (cx + ux * s + vx * t, cy + uy * s + vy * t, zz)
            A, B, C, D = Pt(-L, -W, z), Pt(L, -W, z), Pt(L, W, z), Pt(-L, W, z)
            top = z + rh
            if shape_ == 'skillion':
                Ct, Dt = Pt(L, W, top), Pt(-L, W, top)
                M.quad('roof_pitched', A, B, Ct, Dt, (0, 0), (L, 0), (L, W), (0, W), col, bid,
                       normal=(-vx, -vy, 1.0))
                M.tri('wall_plain', (B, C, Ct), ((0, 0), (1, 0), (1, 1)), wall_col, bid, normal=(ux, uy, 0))
                M.tri('wall_plain', (A, D, Dt), ((0, 0), (1, 0), (1, 1)), wall_col, bid, normal=(-ux, -uy, 0))
                M.quad('wall_plain', D, C, Ct, Dt, (0, 0), (1, 0), (1, 1), (0, 1), wall_col, bid,
                       normal=(vx, vy, 0))
                self.flat(M, Polygon([A[:2], B[:2], C[:2], D[:2]]), z, 'roof_flat', col, bid, up=False)
                return
            r = 0.0 if shape_ == 'gabled' else min(W, L * 0.9)
            R1, R2 = Pt(-L + r, 0, top), Pt(L - r, 0, top)
            sl = math.hypot(W, rh) / 2
            M.quad('roof_pitched', A, B, R2, R1, (0, 0), (L, 0), (L - r / 2, sl), (r / 2, sl), col, bid,
                   normal=(-vx, -vy, 1.0))
            M.quad('roof_pitched', C, D, R1, R2, (0, 0), (L, 0), (L - r / 2, sl), (r / 2, sl), col, bid,
                   normal=(vx, vy, 1.0))
            if r > 0:
                M.tri('roof_pitched', (B, C, R2), ((0, 0), (W, 0), (W / 2, sl)), col, bid, normal=(ux, uy, 1.0))
                M.tri('roof_pitched', (D, A, R1), ((0, 0), (W, 0), (W / 2, sl)), col, bid, normal=(-ux, -uy, 1.0))
            else:
                M.tri('wall_plain', (B, C, R2), ((0, 0), (W / 1.5, 0), (W / 3, rh / 3)), wall_col, bid,
                      normal=(ux, uy, 0))
                M.tri('wall_plain', (D, A, R1), ((0, 0), (W / 1.5, 0), (W / 3, rh / 3)), wall_col, bid,
                      normal=(-ux, -uy, 0))
            self.flat(M, Polygon([A[:2], B[:2], C[:2], D[:2]]), z, 'roof_flat', col, bid, up=False)
            return
        # непрямоугольный контур: «шатёр»/купол из колец, масштабированных к центру
        cpt = poly.point_on_surface() if shape_ not in ('dome', 'onion', 'round') else poly.centroid
        cx, cy = cpt.x, cpt.y
        ring = list(orient(poly, 1.0).exterior.coords)[:-1]
        if shape_ in ('dome', 'onion', 'round'):
            steps = [(math.cos(a), math.sin(a)) for a in np.linspace(0, math.pi / 2, 7)]
        elif shape_ == 'hipped':
            steps = [(1.0, 0.0), (0.35, 1.0)]
        else:
            steps = [(1.0, 0.0), (0.0, 1.0)]
        rings = [[(cx + (x - cx) * s, cy + (y - cy) * s, z + rh * k) for x, y in ring] for s, k in steps]
        for r0, r1 in zip(rings[:-1], rings[1:]):
            n = len(r0)
            for i in range(n):
                a, b = r0[i], r0[(i + 1) % n]
                c2, d2 = r1[(i + 1) % n], r1[i]
                # нормаль: наружу и вверх
                ex, ey = b[0] - a[0], b[1] - a[1]
                nrm = (ey, -ex, math.hypot(ex, ey))
                uvs = [(p[0] / 2, -p[1] / 2) for p in (a, b, c2, d2)]
                if steps[-1][0] == 0.0 and r1 is rings[-1]:
                    M.tri('roof_pitched', (a, b, c2), uvs[:3], col, bid, normal=nrm)
                else:
                    M.quad('roof_pitched', a, b, c2, d2, *uvs, col, bid, normal=nrm)
        if steps[-1][0] > 0.01:
            last = Polygon([p[:2] for p in rings[-1]])
            if last.is_valid and last.area > 0.1:
                self.flat(M, last, rings[-1][0][2], 'roof_pitched', col, bid)

    # --- здание
    def building(self, rec, poly, t, tier, shops, entrances):
        T = self.T
        bid = rec['bid']
        area = poly.area
        lv0 = num(t.get('building:levels'))
        style = classify(t, lv0, area)
        lv, fh, H, minh, method = heights(t, style, area)
        b = t.get('building', t.get('building:part', 'yes'))
        rp = poly.representative_point()
        M = self.mesher(rp.x, rp.y, tier)

        ext = list(orient(poly, 1.0).exterior.coords)
        samp = np.array(ext[:-1] + [(rp.x, rp.y)])
        hs = T.h(samp[:, 0], samp[:, 1])
        zmin, zmax, zc = float(hs.min()), float(hs.max()), float(hs[-1])
        zg = zc + (0.25 if style not in ('ind',) else 0.05)
        if zmax - zmin > 2.5:   # склон: первый этаж — по нижней отметке, остальное уходит в цоколь
            zg = zmin + 0.4

        roof_shape = t.get('roof:shape')
        if roof_shape is None and (style == 'house' and lv <= 2 or style == 'stalinka') and t.get('roof:levels') != '0':
            roof_shape = 'hipped'
            roof_assumed = True
        else:
            roof_assumed = False
        if roof_shape in (None, 'flat') or b == 'roof':
            roof_shape = 'flat'
        mrr = poly.minimum_rotated_rectangle
        cs = list(mrr.exterior.coords) if isinstance(mrr, Polygon) else [(0, 0), (1, 0), (1, 1)]
        short = min(math.dist(cs[0], cs[1]), math.dist(cs[1], cs[2])) if len(cs) >= 3 else 6
        rh = num(t.get('roof:height'))
        if roof_shape != 'flat' and rh is None:
            rl = num(t.get('roof:levels'))
            if rl:
                rh = rl * 2.6
            elif roof_shape in ('dome', 'onion', 'round'):
                rh = min(short * 0.5, 12)
            elif style == 'stalinka':
                rh = min(short * 0.28, 3.2)
            else:
                rh = min(short * 0.4, 3.5)
        rh = rh or 0.0
        parapet = 0.6 if (roof_shape == 'flat' and lv >= 2 and style != 'house') else 0.0
        if style == 'tower' and roof_shape == 'flat':
            parapet = 1.1

        base = zg - (0.25 if style != 'ind' else 0.05)
        if H:
            top = base + H
            wall_top = top - (rh if roof_shape != 'flat' else 0)
            floors_top = wall_top - parapet
            fh_eff = max(2.4, min(6.0, (wall_top - parapet - max(zg, base + minh)) / max(1, lv)))
        else:
            fh_eff = fh
            floors_top = zg + lv * fh
            wall_top = floors_top + parapet
            top = wall_top + (rh if roof_shape != 'flat' else 0)
        z_start = base + minh if minh else zmin - 0.4
        fl0 = max(zg, base + minh) if minh else zg

        # цвета
        cc = parse_color(t.get('building:colour'))
        col_src = 'osm:building:colour' if cc else 'палитра по типу'
        skey = t.get('_series') or rec['id']       # дома одной серии — один цвет, рисунок окон и крыша
        wall = cc or srgb_hex(pick(PAL[style if style in PAL else 'res'], skey))
        rc = parse_color(t.get('roof:colour'))
        roof = rc or srgb_hex(pick(ROOF_FLAT if roof_shape == 'flat' else ROOF_PITCH, skey + 'r'))
        if tier == 'context':   # лёгкая воздушная перспектива, но с окнами
            wall = mix(wall, (0.86, 0.86, 0.84), 0.15)
        Lw, Lr = lin(wall), lin(roof)
        Lplinth = lin(mul(wall, 0.72))

        mat = 'facade_' + style if style != 'shop' else 'facade_shop'
        bay = textures.BAY_W[style]
        cells = textures.CELLS[style]
        hh = h32(skey)
        uo, vo = (hh % cells[0]) / cells[0], ((hh >> 8) % cells[1]) / cells[1]
        has_shop = bool(shops) and style not in ('house', 'ind', 'glass')
        rings = [list(orient(poly, 1.0).exterior.coords)] + [list(r.coords) for r in orient(poly, 1.0).interiors]
        for ring in rings:
            for i in range(len(ring) - 1):
                a, bb = ring[i], ring[i + 1]
                L = math.dist(a, bb)
                ue = uo + (i % cells[0]) / cells[0]
                mat_e, bay_e, cells_e = mat, bay, cells
                if z_start < fl0:
                    self.wall_band(M, a, bb, z_start, fl0, 'wall_plain', Lplinth, bid)
                textured = L >= 0.6 * bay_e
                zf = fl0
                if has_shop and textured and not minh:
                    zs = min(zg + 4.0, floors_top)
                    self.wall_band(M, a, bb, zg, zs, 'facade_shop', Lw, bid, bay=4.0, vbase=zg, fh=4.0,
                                   cells=textures.CELLS['shop'], uoff=ue)
                    zf = zs
                if floors_top > zf:
                    if textured:
                        self.wall_band(M, a, bb, zf, floors_top, mat_e, Lw, bid, bay=bay_e,
                                       vbase=fl0 if zf == fl0 else zf, fh=fh_eff, cells=cells_e, uoff=ue, voff=vo)
                    else:
                        self.wall_band(M, a, bb, zf, floors_top, 'wall_plain', Lw, bid)
                if wall_top > floors_top:
                    self.wall_band(M, a, bb, floors_top, wall_top, 'wall_plain', Lw, bid)

        # карниз под парапетом / под скатной крышей
        if tier in ('near', 'core') and style in ('res', 'brick', 'stalinka', 'school') and lv >= 2 and b != 'roof':
            out = 0.55 if style == 'stalinka' else 0.3
            ch = 0.45 if style == 'stalinka' else 0.3
            self.cornice(M, poly, floors_top - 0.05, floors_top - 0.05 + ch, out, lin(mul(wall, 1.04)), bid)
        # балконы и лоджии
        if tier in ('near', 'core') and style in ('res', 'panel', 'brick', 'stalinka') and 3 <= lv <= 25 and not minh:
            self.balconies(M, rec, poly, style, int(lv), fl0, fh_eff, wall, bid)
        if style == 'tower' and not minh:
            self.tower_fins(M, rec, poly, z_start, wall_top, wall, bid)

        # крыша
        roof_kind = roof_shape
        if b == 'roof':
            self.flat(M, poly, wall_top, 'roof_flat', Lr, bid)
            self.flat(M, poly, wall_top - 0.3, 'wall_plain', Lplinth, bid, up=False)
        elif roof_shape == 'flat':
            inner = None
            if parapet:
                try:
                    g = poly.buffer(-0.35, join_style='mitre')
                    if isinstance(g, Polygon) and g.area > 4:
                        inner = g
                except Exception:
                    inner = None
            if inner is not None:
                self.ring_tri(M, poly, inner, wall_top, 'wall_plain', lin(mul(wall, 0.9)), bid)
                ir = [list(orient(inner, 1.0).exterior.coords)] + [list(r.coords) for r in orient(inner, 1.0).interiors]
                for ring in ir:
                    for i in range(len(ring) - 1):
                        # внутренняя сторона парапета: нормаль внутрь
                        self.wall_band(M, ring[i + 1], ring[i], wall_top - parapet, wall_top, 'wall_plain',
                                       lin(mul(wall, 0.85)), bid)
                self.flat(M, inner, wall_top - parapet, 'roof_flat', Lr, bid)
                roof_poly, roof_z = inner, wall_top - parapet
            else:
                self.flat(M, poly, wall_top, 'roof_flat', Lr, bid)
                roof_poly, roof_z = poly, wall_top
            # машинные помещения лифтов / выходы на крышу
            if (tier in ('near', 'core') or style == 'tower') and lv >= 9 and style in ('panel', 'res', 'brick', 'tower') \
                    and isinstance(mrr, Polygon):
                c = list(mrr.exterior.coords)[:4]
                e0, e1 = math.dist(c[0], c[1]), math.dist(c[1], c[2])
                if e0 < e1:
                    c = c[1:] + c[:1]
                    e0, e1 = e1, e0
                ax = math.atan2(c[1][1] - c[0][1], c[1][0] - c[0][0])
                n = max(1, round(e0 / 28))
                mc = mrr.centroid
                for k in range(n):
                    s = (k + 0.5) / n - 0.5
                    px = mc.x + math.cos(ax) * s * e0
                    py = mc.y + math.sin(ax) * s * e0
                    bx = Polygon([(px - 3, py - 3), (px + 3, py - 3), (px + 3, py + 3), (px - 3, py + 3)])
                    if roof_poly.contains(bx):
                        self.box(M, px, py, ax, 5.0, 3.6, roof_z, roof_z + 2.8, 'wall_plain', lin(mul(wall, 0.88)),
                                 bid, 'roof_flat', Lr)
        else:
            self.pitched(M, poly, wall_top, rh, roof_shape, Lr, Lw, bid)

        # входы (ближняя зона и участок)
        if tier in ('near', 'core'):
            for ex, ey in entrances:
                ring = list(orient(poly, 1.0).exterior.coords)
                best = None
                for i in range(len(ring) - 1):
                    d = LineString([ring[i], ring[i + 1]]).distance(Point(ex, ey))
                    if best is None or d < best[0]:
                        best = (d, i)
                if best is None or best[0] > 1.5:
                    continue
                a, bb = ring[best[1]], ring[best[1] + 1]
                L = math.dist(a, bb)
                if L < 2.0:
                    continue
                ux, uy = (bb[0] - a[0]) / L, (bb[1] - a[1]) / L
                s = (ex - a[0]) * ux + (ey - a[1]) * uy
                s = min(max(s, 1.0), L - 1.0)
                px, py = a[0] + ux * s, a[1] + uy * s
                p0 = (px - ux * 0.75, py - uy * 0.75)
                p1 = (px + ux * 0.75, py + uy * 0.75)
                self.wall_band(M, p0, p1, zg - 0.2, zg + 2.3, 'wall_plain', lin((0.22, 0.2, 0.19)), bid, offset=0.04)
                nx, ny = uy, -ux
                self.box(M, px + nx * 0.6, py + ny * 0.6, math.atan2(uy, ux), 2.4, 1.2, zg + 2.6, zg + 2.78,
                         'wall_plain', lin((0.75, 0.75, 0.74)), bid)

        rec.update({
            'tier': tier, 'style': style, 'levels': int(lv), 'height_m': round(top - base, 1),
            'height_method': method, 'roof': roof_kind + (' (предположение)' if roof_assumed else ''),
            'colour_source': col_src, 'ground_floor_shops': bool(has_shop),
            **({'style_note': 'советская многоэтажка 1970–80-х — оценка по этажности и типу здания '
                              '(образец — фото Набережна Перемоги 44/1)'} if style == 'tower' and '_style' not in t else {}),
            'base_z': round(z_start, 2), 'top_z': round(top, 2),
        })
        return rec

# ----------------------------------------------------------------------------- main


def main():
    os.makedirs(os.path.join(OUT, 'tiles'), exist_ok=True)
    os.makedirs(os.path.join(OUT, 'textures'), exist_ok=True)
    for f in os.listdir(os.path.join(OUT, 'tiles')):
        os.remove(os.path.join(OUT, 'tiles', f))

    osm = load_osm()
    els = osm['elements']

    def local_poly(fn):
        g = shape(json.load(open(path('boundary', fn), encoding='utf-8'))['features'][0]['geometry'])

        def f(xy):
            x, y = to_local(xy[:, 1], xy[:, 0])
            return np.column_stack([x, y])
        return shapely.transform(g, f)
    core = local_poly('area.geojson')
    load = orient(local_poly('load_area.geojson'), 1.0)
    shapely.prepare(core)
    shapely.prepare(load)
    isl_keep, isl_drown = river_islands(els, load)
    if not isl_drown.is_empty:
        n0 = len(els)
        els = [e for e in els if not on_drowned_island(e, isl_drown)]
        print('острова Дніпра: внутри целиком (суша) %d, пересечены краем (вода) %d; объектов на них убрано: %d' % (
            len(polys_of(isl_keep)), len(polys_of(isl_drown)), n0 - len(els)))
    bx0, by0, bx1, by1 = load.bounds
    # углы — на сетке рельефа, размер — целое число тайлов текстуры земли (см. ground_tiles)
    gx0, gy0 = math.floor((bx0 - 2) / GRID) * GRID, math.floor((by0 - 2) / GRID) * GRID
    tex_bounds = (gx0, gy0, gx0 + math.ceil((bx1 + 2 - gx0) / GTILE) * GTILE,
                  gy0 + math.ceil((by1 + 2 - gy0) / GTILE) * GTILE)

    ways = {e['id']: e for e in els if e['type'] == 'way'}
    home_polys = [element_polygon(ways[w]) for w in HOME_WAYS]
    home = unary_union(home_polys)
    yard = next((element_polygon(e) for e in els if e['type'] == 'way' and e['id'] == 337071837), None)
    cover = unary_union([Polygon(home_rect(*r)) for r in HOME_COVER_ST] + [home.buffer(1.0)])
    pit = Polygon(home_rect(*HOME_PIT_ST))
    home_zone = unary_union([home.buffer(3), cover.buffer(2)] + ([yard] if yard is not None else []))

    # ---------------- buildings (сбор контуров: нужен и для земли)
    bl, parts = [], []
    for e in els:
        t = e.get('tags', {})
        if e['type'] == 'node':
            continue
        is_b = 'building' in t and t['building'] not in ('no',)
        is_p = 'building:part' in t and t['building:part'] not in ('no',)
        if not (is_b or is_p):
            continue
        if t.get('location') == 'underground' or num(t.get('layer')) and num(t.get('layer')) < 0:
            continue
        pg = element_polygon(e)
        if pg is None:
            continue
        rp = pg.representative_point()
        if not load.contains(rp):
            continue
        (bl if is_b else parts).append((e, t, pg))

    # площадки под зданиями: все контуры, кроме дома ЖК, ориентиров-моделей и навесов
    lm_skip = set(MODEL_LANDMARKS) | {po for L_ in MODEL_LANDMARKS.values() for v_ in L_.get('parts', {}).values()
                                      for po in (v_ if isinstance(v_, list) else [v_])}
    lm_area = unary_union([element_polygon(ways[int(L_['cover'].split('/')[1])]).buffer(L_.get('cover_buffer', 0)) for L_ in MODEL_LANDMARKS.values()
                           if L_.get('cover') and int(L_['cover'].split('/')[1]) in ways] or [Polygon()])
    pad_polys = [pg for e, t, pg in bl if '%s/%d' % (e['type'], e['id']) not in lm_skip and t.get('building') != 'roof'
                 and not cover.contains(pg.representative_point()) and not lm_area.contains(pg.representative_point())]

    print('terrain...')
    T = Terrain(tex_bounds, home_zone)
    print('  площадок под зданиями: %d (точек сетки выровнено: %d)' % (len(pad_polys), T.level_pads(pad_polys)))
    _wheel_pg = element_polygon(ways[1176471503]) if 1176471503 in ways else None
    _wheel_node = next((e for e in els if e['type'] == 'node' and e['id'] == 2403137493), None)
    if _wheel_pg is not None:
        # центр холма и колеса — точка node в парке у границы, а не контур между домами к западу
        _wc = Point(to_local(_wheel_node['lat'], _wheel_node['lon'])) if _wheel_node else _wheel_pg.centroid
        print('  холм колеса обозрения: площадка %.2f м (оценка по фото, raise_wheel_hill)' % T.raise_wheel_hill(_wc.x, _wc.y))
    # Дніпро: крупная вода в области
    river = []
    for e in els:
        t = e.get('tags', {})
        if e['type'] != 'node' and (t.get('natural') == 'water' or t.get('waterway') == 'riverbank'):
            pg = element_polygon(e)
            if pg is not None and pg.area > RIVER_MIN_AREA and pg.intersects(load):
                # островки внутри реки (дыры контура) считаем водой: суши у края области на воде не делаем
                river.append(unary_union([Polygon(q.exterior) for q in polys_of(pg)]).intersection(load.buffer(200)))
    river = unary_union(river) if river else Polygon()
    river = river.difference(isl_keep)      # острова, целиком вошедшие в область, — суша
    shapely.prepare(river)
    lvl = T.flatten_water(river)
    if lvl is not None and not isl_keep.is_empty:
        # суша острова не ниже воды (в DSM низкий остров местами ниже уровня, выглядел бы ямой)
        X_, Y_ = np.meshgrid(T.x0 + np.arange(T.nx) * GRID, T.y0 + np.arange(T.ny) * GRID)
        T.H = np.where(shapely.contains_xy(isl_keep, X_, Y_) & (T.H < lvl + 0.5), lvl + 0.5, T.H)
    if lvl is not None:
        print('  Дніпро: %.2f км2 в области, уровень воды %.1f м от e0' % (river.intersection(load).area / 1e6, lvl))
    (tpos, tnrm, tuv, tidx), (spos, snrm, suv), hmin, hmax = build_terrain_mesh(T, load, tex_bounds, holes=[pit])
    print('  e0=%.1f м, рельеф в сцене %.1f..%.1f м, вершин %d' % (T.e0, hmin, hmax, len(tpos)))
    skirt = Mesher()
    skirt.add_arrays('soil', spos.astype(np.float32), snrm.astype(np.float32), suv.astype(np.float32),
                     np.ones((len(spos), 3), np.float32), np.full(len(spos), -1, np.float32))
    gtiles = ground_tiles(tex_bounds, core.buffer(160).union(Point(55, 40).buffer(420)))
    tparts = split_terrain(tpos, tnrm, tidx, gtiles)
    gtiles = [p[0] for p in tparts]
    print('  тайлов земли: %d (%d детальных)' % (len(gtiles), sum(g['res'] == GROUND_RES for g in gtiles)))
    write_glb(os.path.join(OUT, 'terrain.glb'), [('skirt', skirt)],
              mat_colors={'soil': (0.36, 0.28, 0.2)},
              indexed=[('terrain_' + g['name'][7:], g['name'], p_, n_, uv_, i_) for g, p_, n_, uv_, i_ in tparts])

    # ---------------- ground texture
    print('ground texture...')
    G = Ground(tex_bounds)
    areas = []
    load30 = load.buffer(30)
    load60 = load.buffer(60)
    shapely.prepare(load30)
    for e in els:
        t = e.get('tags', {})
        if 'building' in t or 'building:part' in t:
            continue
        k = landuse_key(t)
        if k is None and not (t.get('highway') and t.get('area') == 'yes') and t.get('amenity') != 'parking' \
                and t.get('leisure') != 'pitch':
            continue
        pg = element_polygon(e)
        if pg is None or not pg.intersects(load30):
            continue
        if pg.area > 1e6:      # водохранилище, крупные массивы — только часть у области
            pg = pg.intersection(load60)
        areas.append((pg.area, e, t, k, pg))
    areas.sort(key=lambda a: -a[0])   # крупные снизу, мелкие поверх
    # сады частных домов (в частном секторе всё вокруг дома — огород/сад, а не асфальт).
    # Частный дом: building=house/detached..., либо мелкое (<250 м², <=2 эт.) building=yes вне ядра участка
    # в скоплении таких же (>=4 в радиусе 40 м) — так размечен частный сектор к западу от Бандери.
    small = [(e, t, pg) for e, t, pg in bl if t.get('building') in GARDEN_HOUSES + ('yes',) and pg.area < 250
             and (num(t.get('building:levels')) or 1) <= 2 and not core.contains(pg.representative_point())]
    tree_ = shapely.STRtree([pg.centroid for _, _, pg in small])
    garden_polys = []
    for i, (e, t, pg) in enumerate(small):
        cnt = len(tree_.query(pg.centroid.buffer(40.0)))
        if t.get('building') in GARDEN_HOUSES or cnt >= 5:
            garden_polys.append(pg.buffer(9.0, join_style='round'))
    gardens = unary_union(garden_polys) if garden_polys else Polygon()
    G.poly(gardens, GARDEN_COL)
    for _, e, t, k, pg in areas:
        if t.get('leisure') == 'pitch':
            G.poly(pg, pitch_color(t))
        elif t.get('amenity') == 'parking' and t.get('parking') not in ('underground', 'multi-storey'):
            G.poly(pg, LANDUSE_COL['parking'])
        elif t.get('highway') and t.get('area') == 'yes':
            G.poly(pg, PAVING_COL)
        elif k:
            if k != 'water' and river.contains(pg.representative_point()):
                continue      # растительность островков в реке не рисуем: там вода
            G.poly(pg, LANDUSE_COL[k])
    if not river.is_empty:
        G.poly(river.intersection(load60), LANDUSE_COL['water'])   # поверх: островки внутри реки — вода

    lines = [(e, e['tags']) for e in els if e['type'] == 'way' and e.get('tags', {}).get('highway')
             and e['tags'].get('area') != 'yes' and e['tags'].get('layer', '0') in ('0', '1', '-1')
             and e['tags'].get('tunnel') is None]
    near_load = load.buffer(60)
    lines = [(e, t) for e, t in lines if LineString(way_coords(e)).intersects(near_load)] if lines else []

    def on_land(e):
        """Части линии вне Дніпра: мосты над рекой на землю (воду) не рисуются — это отдельные сооружения."""
        c = way_coords(e)
        if len(c) < 2:
            return []
        if river.is_empty or not e.get('tags', {}).get('bridge'):
            return [c]
        g = LineString(c)
        if not g.intersects(river):
            return [c]
        g = g.difference(river)
        return [list(p.coords) for p in getattr(g, 'geoms', [g]) if p.geom_type == 'LineString' and p.length > 0.5]
    # тротуары: у магистральных улиц по умолчанию, у жилых — только если отмечены в OSM
    for e, t in lines:
        if has_sidewalk(t):
            for c in on_land(e):
                G.line(c, road_width(t) + 5.0, PAVING_COL)
    for e, t in lines:
        if t['highway'] in FOOT:
            col = (140, 126, 104) if t['highway'] in ('path', 'track') or t.get('surface') in (
                'dirt', 'ground', 'unpaved', 'gravel', 'grass') else PAVING_COL
            for c in on_land(e):
                G.line(c, road_width(t), col)
    for e, t in lines:
        if t['highway'] in VEHICLE or t['highway'] == 'service':
            for c in on_land(e):
                G.line(c, road_width(t), (84, 86, 88) if t['highway'] != 'service' else (100, 101, 102))
    # трамвай и железная дорога (мосты над Дніпром — нет)
    for e in els:
        t = e.get('tags', {})
        if e['type'] == 'way' and t.get('railway') in ('tram', 'narrow_gauge', 'rail', 'light_rail'):
            c = way_coords(e)
            if len(c) < 2 or not LineString(c).intersects(near_load):
                continue
            g = 0.76 if t['railway'] != 'narrow_gauge' else 0.375
            for c in on_land(e):
                ls = LineString(c)
                G.line(c, 2.8, (110, 108, 102))
                for s_ in (-g, g):
                    off = ls.offset_curve(s_)
                    for part in getattr(off, 'geoms', [off]):
                        if part.length > 0:
                            G.line(list(part.coords), 0.12, (58, 56, 54))
    # разметка
    for e, t in lines:
        hw = t['highway']
        if hw not in VEHICLE or hw in ('residential', 'living_street'):
            continue
        lanes = int(num(t.get('lanes')) or 2)
        w = road_width(t)
        offs = [(-w / 2 + w * i / lanes) for i in range(1, lanes)]
        for c in on_land(e):
            ls = LineString(c)
            for o in offs:
                part = ls.offset_curve(o) if abs(o) > 0.01 else ls
                for p in getattr(part, 'geoms', [part]):
                    if p.length > 1:
                        G.dashed(p, 0.15, (232, 232, 226))
    # пешеходные переходы
    node_dir = {}
    for e, t in lines:
        if t['highway'] not in VEHICLE and t['highway'] != 'service':
            continue
        c = way_coords(e)
        for i, nid in enumerate(e.get('nodes', [])):
            a = c[max(0, i - 1)]
            b = c[min(len(c) - 1, i + 1)]
            node_dir[nid] = (a, b, road_width(t))
    for e in els:
        t = e.get('tags', {})
        if e['type'] == 'node' and t.get('highway') == 'crossing' and t.get('crossing') not in ('unmarked', 'no') \
                and e['id'] in node_dir:
            (a, b, w) = node_dir[e['id']]
            x, y = to_local(e['lat'], e['lon'])
            L = math.dist(a, b) or 1
            ux, uy = (b[0] - a[0]) / L, (b[1] - a[1]) / L
            vx, vy = -uy, ux
            o = -w / 2 + 0.4
            while o < w / 2 - 0.3:
                cx, cy = x + vx * o, y + vy * o
                pts = [(cx - ux * 1.5 - vx * 0.25, cy - uy * 1.5 - vy * 0.25), (cx + ux * 1.5 - vx * 0.25, cy + uy * 1.5 - vy * 0.25),
                       (cx + ux * 1.5 + vx * 0.25, cy + uy * 1.5 + vy * 0.25), (cx - ux * 1.5 + vx * 0.25, cy - uy * 1.5 + vy * 0.25)]
                G.poly(Polygon(pts), (226, 226, 220))
                o += 1.0

    # точки магазинов/входов
    shop_pts, ent_pts = [], []
    for e in els:
        t = e.get('tags', {})
        if e['type'] != 'node':
            continue
        if any(k in t for k in ('shop', 'office', 'craft')) or t.get('amenity') in SHOP_AMENITY:
            shop_pts.append((to_local(e['lat'], e['lon']), t.get('name') or t.get('shop') or t.get('amenity')))
        if 'entrance' in t:
            ent_pts.append(to_local(e['lat'], e['lon']))

    B = Builder(T)
    records = []
    home_cover = home.buffer(2.0)
    # подложка под зданиями на земле
    for e, t, pg in bl:
        G.poly(pg.buffer(0.7, join_style='mitre'), (150, 148, 142))

    ovf = path('custom', 'overrides.json')
    overrides = {k: v for k, v in json.load(open(ovf, encoding='utf-8')).items()
                 if not k.startswith('_')} if os.path.exists(ovf) else {}
    part_used = set()
    models = []
    veh_lines = [LineString(way_coords(e)) for e, t in lines if t['highway'] in VEHICLE]
    B.fp = [pg for e, t, pg in bl]
    B.fp_bid = list(range(len(bl)))
    B.fp_tree = shapely.STRtree(B.fp)
    series = find_series(bl, {k for k, (e, t, pg) in enumerate(bl) if e['id'] in HOME_WAYS})
    print('  серий похожих домов: %d (домов в них: %d, этажность по серии: %d)' % (
        len({v['key'] for v in series.values()}), len(series),
        sum(1 for k, v in series.items() if v['levels'] and not num(bl[k][1].get('building:levels')))))
    landmarks = []
    lm_cover = {lo: element_polygon(ways[int(L_['cover'].split('/')[1])]).buffer(L_.get('cover_buffer', 0)) for lo, L_ in MODEL_LANDMARKS.items()
                if L_.get('cover') and int(L_['cover'].split('/')[1]) in ways}
    part_of = {po: (lo, node) for lo, L_ in MODEL_LANDMARKS.items() for node, v_ in L_.get('parts', {}).items()
               for po in (v_ if isinstance(v_, list) else [v_])}
    part_first = {(lo, node): (v_[0] if isinstance(v_, list) else v_) for lo, L_ in MODEL_LANDMARKS.items()
                  for node, v_ in L_.get('parts', {}).items()}
    part_bids = {}
    home_part_of = {v['osm']: k for k, v in HOME_PARTS.items()}
    home_part_bids = {}
    # Владелец каждой building:part: часть должна строиться ровно один раз. Если её точка попадает
    # в несколько контуров building (дубли в OSM, напр. «Дом на Катеринославском» внутри контура
    # «Енігми»), копии в одних плоскостях дают z-fighting — дом «мигает» при перерисовке.
    # Владелец — контур, покрывающий часть полнее (доля площади части внутри контура), при равной
    # доле — самый тесный (меньший по площади). Контуры, которые сами не строятся из частей
    # (дом, ориентир-модель, часть ориентира, контур под моделью), владельцами не бывают.
    def _covered_by_lm(bpg, oid_):
        return any(lo != oid_ and bpg.intersection(cg).area > 0.5 * bpg.area for lo, cg in lm_cover.items())
    _owners, _lost = {}, {}
    _fp_tree = shapely.STRtree([pg for _, _, pg in bl])
    for pi_, (pe, ptg, ppg) in enumerate(parts):
        rp_ = ppg.representative_point()
        best_, best_key = None, None
        for bi_ in _fp_tree.query(rp_.buffer(0.6)):
            be, bt, bpg = bl[int(bi_)]
            boid = '%s/%d' % (be['type'], be['id'])
            if boid in part_of or boid in MODEL_LANDMARKS or be['id'] in HOME_WAYS:
                continue
            if not (ppg.area < bpg.area * 1.05 and bpg.buffer(0.5).contains(rp_)):
                continue
            if _covered_by_lm(bpg, boid) or bpg.intersection(cover).area / max(bpg.area, 1e-6) > 0.4:
                continue
            cov_ = ppg.intersection(bpg).area / ppg.area if ppg.area else 0.0
            _lost.setdefault(int(bi_), []).append(pi_)   # все претенденты — для контура-дубля ниже
            key = (cov_, -bpg.area)
            if best_key is None or key > best_key:
                best_, best_key = int(bi_), key
        if best_ is not None:
            _owners[pi_] = best_
    _parts_of = {}
    for pi_, bi_ in _owners.items():
        _parts_of.setdefault(bi_, []).append(pi_)
    for k_, (e, t, pg) in enumerate(bl):
        oid = '%s/%d' % (e['type'], e['id'])
        ov = overrides.get(oid)
        sr = series.get(k_)
        if sr:
            t = dict(t)
            t['_series'] = sr['key']
            if sr['levels'] and not num(t.get('building:levels')) and not num(t.get('height')):
                t['building:levels'] = str(int(sr['levels']))
                t['_levels_series'] = '1'
        if ov:
            t = dict(t)
            t.update({k: str(v) for k, v in ov.items() if k not in ('style', 'note', 'model', 'front')})
            if 'model' in ov:
                t['_model'] = ov['model']
            if 'front' in ov:
                t['_front'] = ov['front']
            if 'style' in ov:
                t['_style'] = ov['style']
            t['_manual'] = tuple(ov.keys())
        if oid in UNIQUE_OF and UNIQUE_TODO[UNIQUE_OF[oid]].get('style'):
            t = dict(t)
            t['_style'] = UNIQUE_TODO[UNIQUE_OF[oid]]['style']
        cov = pg.intersection(cover).area / max(pg.area, 1e-6)
        is_home = e['id'] in HOME_WAYS or (cov > 0.4 and oid not in home_part_of)
        dist = float(pg.distance(home))
        tier = 'home' if is_home else ('near' if dist <= NEAR_M else
                                       ('core' if core.contains(pg.representative_point()) else 'context'))
        rec = {'bid': len(records), 'id': oid, 'dist_to_home_m': round(dist), 'tier': tier,
               'tags': {k: v for k, v in t.items() if not k.startswith('_')}, 'override': ov or None,
               'footprint': [[round(x, 2), round(y, 2)] for x, y in orient(pg, 1.0).exterior.coords]
               if isinstance(pg, Polygon) else
               [[round(x, 2), round(y, 2)] for x, y in max(pg.geoms, key=lambda g: g.area).exterior.coords]}
        records.append(rec)
        if oid in UNIQUE_OF:
            u_ = UNIQUE_TODO[UNIQUE_OF[oid]]
            rec['unique_todo'] = '%s: особый объект, нужна отдельная модель (%s)' % (u_['name'], u_['note'])
        if sr:
            rec['series'] = sr['key']
            rec['series_size'] = sr['size']
        if is_home:
            rec['model'] = 'buildings/home/model.glb'
            continue
        if oid in home_part_of:
            node = home_part_of[oid]
            hp_ = HOME_PARTS[node]
            home_part_bids[node] = rec['bid']
            rec.update({'style': 'landmark', 'model': 'buildings/home/model.glb',
                        'model_fit': 'входит в модель дома ЖК «Баку» (узел %s): %s' % (node, hp_['note']),
                        'levels': hp_.get('levels'), 'height_m': hp_.get('height'),
                        'height_method': 'отдельная модель (оценка по фото)',
                        'base_z': YARD_Z, 'top_z': round(YARD_Z + hp_.get('height', 6.0), 2)})
            continue
        if oid in part_of:
            lo, node = part_of[oid]
            if part_first[(lo, node)] == oid:
                part_bids.setdefault(lo, {})[node] = rec['bid']
            pi_ = MODEL_LANDMARKS[lo].get('part_info', {}).get(node, {})
            cs = np.array(list(orient(pg, 1.0).exterior.coords))
            z0 = float(T.h(cs[:, 0], cs[:, 1]).min())
            rec.update({'style': 'landmark', 'model': MODEL_LANDMARKS[lo]['file'].replace('../', ''),
                        'model_fit': 'входит в модель соседнего ориентира (%s, узел %s)' % (lo, node),
                        'levels': pi_.get('levels'), 'height_m': pi_.get('height'),
                        'height_method': 'отдельная модель (оценка автора модели)',
                        'base_z': round(z0, 2), 'top_z': round(z0 + (pi_.get('height') or 6.0), 2)})
            continue
        covered_by = next((lo for lo, cg in lm_cover.items()
                           if lo != oid and pg.intersection(cg).area > 0.5 * pg.area), None)
        if covered_by:
            cs = np.array(list(orient(pg, 1.0).exterior.coords)) if isinstance(pg, Polygon) else \
                np.array(list(pg.envelope.exterior.coords))
            z0 = float(T.h(cs[:, 0], cs[:, 1]).min())
            rec.update({'style': 'landmark', 'model': MODEL_LANDMARKS[covered_by]['file'].replace('../', ''),
                        'model_fit': 'входит в модель территории (%s, %s): отдельно не строится' % (
                            covered_by, MODEL_LANDMARKS[covered_by]['cover']),
                        'height_method': 'отдельная модель', 'base_z': round(z0, 2)})
            continue
        if oid in MODEL_LANDMARKS:
            L_ = MODEL_LANDMARKS[oid]
            c_ = pg.centroid
            _off = L_.get('offset')   # модель ставится не в центр контура, а со сдвигом (напр. колесо — в точку node)
            if _off:
                c_ = Point(c_.x + _off[0], c_.y + _off[1])
            cs = np.array(list(orient(pg, 1.0).exterior.coords))
            hz = T.h(cs[:, 0], cs[:, 1])
            if L_.get('z') == 'centre':
                z0 = float(T.h(c_.x, c_.y))
            else:
                z0 = float(hz.max() if L_.get('z') == 'max' else hz.min())
            landmarks.append({'file': L_['file'], 'node': L_.get('node'), 'hide': L_.get('hide', []),
                              'pos': [round(c_.x, 2), round(z0, 2), round(-c_.y, 2)],
                              'yaw': round(-math.radians(L_['az']), 4), 'bid': rec['bid'], 'tier': tier,
                              'oid': oid})
            rec.update({'style': 'landmark', 'model': L_['file'].replace('../', ''), 'model_fit': L_['note'],
                        'height_m': L_['height'], 'height_method': 'отдельная модель (оценка автора модели)',
                        'levels': L_.get('levels', 1), 'base_z': round(z0, 2), 'top_z': round(z0 + L_['height'], 2)})
            continue
        my_parts = [parts[pi_] for pi_ in _parts_of.get(k_, [])]
        lost_idx = [pi_ for pi_ in _lost.get(k_, []) if _owners.get(pi_) != k_]
        lost_parts = [parts[pi_] for pi_ in lost_idx]
        if not my_parts and lost_parts and t.get('building') != 'roof':
            # все части ушли соседним контурам; если они покрывают почти весь этот контур,
            # строить его отдельно — тот же дубль (мигание), контур в OSM лишний
            cov_all = unary_union([ppg for _, _, ppg in lost_parts]).intersection(pg).area / max(pg.area, 1e-6)
            if cov_all >= 0.75:
                cs = np.array(list(orient(pg, 1.0).exterior.coords)) if isinstance(pg, Polygon) else \
                    np.array(list(pg.envelope.exterior.coords))
                z0 = float(T.h(cs[:, 0], cs[:, 1]).min())
                hs, lvs = [], []
                for pi_, (pe, ptg, ppg) in zip(lost_idx, lost_parts):
                    tt = dict(ptg)
                    tt.setdefault('building', bl[_owners[pi_]][1].get('building'))
                    st_ = classify(tt, num(tt.get('building:levels')), ppg.area)
                    lv_, fh_, H_, minh_, _ = heights(tt, st_, ppg.area)
                    hs.append((H_ or lv_ * fh_) + minh_)
                    lvs.append(lv_)
                rec.update({'style': 'parts', 'parts': len(lost_parts), 'levels': int(max(lvs)),
                            'height_m': round(max(hs), 1),
                            'height_method': 'building:part построена от соседнего контура (дубль в OSM), '
                                             'этот контур отдельно не строится',
                            'base_z': round(z0, 2), 'top_z': round(z0 + max(hs), 2)})
                continue
        sp = [s for (xy, s) in shop_pts if pg.contains(Point(xy))]
        ep = [xy for xy in ent_pts if pg.exterior.distance(Point(xy)) < 1.5] if isinstance(pg, Polygon) else []
        fit = None if my_parts else khrushchyovka_fit(t, pg)
        if not fit and not my_parts and t.get('building') != 'roof':
            # Контур-объединение: footprint целиком собран из нескольких меньших соседних
            # зданий (напр. relation/4818259 поверх relation/4818260+4818261+4818287).
            # Отдельная призма поверх них даёт совпадающие стены — мигание всего комплекса.
            cov_idx = []
            for bi_ in _fp_tree.query(pg):
                if int(bi_) == k_:
                    continue
                be, bt, bpg = bl[int(bi_)]
                boid = '%s/%d' % (be['type'], be['id'])
                if boid in part_of or boid in MODEL_LANDMARKS or be['id'] in HOME_WAYS:
                    continue
                if bpg.area >= pg.area:
                    continue
                if _covered_by_lm(bpg, boid) or bpg.intersection(cover).area / max(bpg.area, 1e-6) > 0.4:
                    continue
                if bpg.intersection(pg).area > 0.5:
                    cov_idx.append(int(bi_))
            if len(cov_idx) >= 2:
                pieces = [bl[j][2] for j in cov_idx]
                disjoint = all(pieces[a].intersection(pieces[b]).area <= 1.0
                               for a in range(len(pieces)) for b in range(a + 1, len(pieces)))
                cov_all = unary_union(pieces).intersection(pg).area / max(pg.area, 1e-6) if disjoint else 0.0
                if cov_all >= 0.99:
                    cs = np.array(list(orient(pg, 1.0).exterior.coords)) if isinstance(pg, Polygon) else \
                        np.array(list(pg.envelope.exterior.coords))
                    z0 = float(T.h(cs[:, 0], cs[:, 1]).min())
                    st_ = classify(t, num(t.get('building:levels')), pg.area)
                    lv_, fh_, H_, minh_, _ = heights(t, st_, pg.area)
                    hh = (H_ or lv_ * fh_) + minh_
                    rec.update({'style': st_, 'levels': int(lv_), 'height_m': round(hh, 1),
                                'height_method': 'контур — объединение соседних зданий (дубль в OSM), '
                                                 'отдельно не строится',
                                'roof': t.get('roof:shape') or 'flat', 'colour_source': 'палитра по типу',
                                'base_z': round(z0, 2), 'top_z': round(z0 + hh, 2)})
                    continue
        if fit:
            ux, uy = fit['u']
            cx, cy = fit['c']
            nx, ny = -uy, ux
            # какой длинный фасад — с подъездами: по точкам entrance из OSM, иначе — дворовый
            # (дальний от проезжей улицы; типично для микрорайонов, но это предположение)
            side = sum(1 if (ex - cx) * nx + (ey - cy) * ny > 0 else -1 for ex, ey in ep)
            if side:
                front_src = 'по входам из OSM'
            else:
                def road_d(px, py):
                    q = Point(px, py)
                    return min((ls.distance(q) for ls in veh_lines), default=1e9)
                off = fit['W'] / 2 + 8
                side = 1 if road_d(cx + nx * off, cy + ny * off) > road_d(cx - nx * off, cy - ny * off) else -1
                front_src = 'предположение: подъезды со стороны двора'
            if t.get('_front') == 'flip':
                side = -side
                front_src = 'ручная правка'
            fx, fy = nx * side, ny * side
            cs = list(orient(pg, 1.0).exterior.coords)[:-1] + [(cx, cy)]
            hz = T.h(np.array([p[0] for p in cs]), np.array([p[1] for p in cs]))
            z0 = float(hz.min()) - 0.05
            sx = fit['L'] / (KHR_SECTION * fit['n'])
            sz = min(1.2, max(0.92, fit['W'] / KHR_DEPTH))
            models.append({'mesh': 'khr_%d' % fit['n'], 'bid': rec['bid'], 'tier': tier,
                           'pos': [round(cx, 2), round(z0, 2), round(-cy, 2)],
                           'yaw': round(math.atan2(fx, -fy), 4), 'scale': [round(sx, 3), 1.0, round(sz, 3)]})
            rec.update({'style': 'khrushchyovka', 'levels': 5, 'height_m': KHR_HEIGHT,
                        'height_method': 'типовая модель «хрущёвка», 5 эт. (этажность: %s)' % fit['levels_src'],
                        'model': 'processed/models/khrushchyovka.glb#khr_%d' % fit['n'],
                        'model_fit': '%s; пятно %.0f x %.0f м -> %d подъезда(ов), масштаб по длине %.2f; фасад с '
                                     'подъездами: %s' % ('подобрано автоматически по форме и этажности' if fit['auto']
                                                         else 'задано вручную', fit['L'], fit['W'], fit['n'], sx,
                                                         front_src),
                        'roof': 'скатная низкая (модель)', 'colour_source': 'текстура модели',
                        'base_z': round(z0, 2), 'top_z': round(z0 + KHR_HEIGHT, 2)})
            continue
        if my_parts and t.get('building') != 'roof':
            rec['parts'] = len(my_parts)
            subs = []
            for pe, ptg, ppg in my_parts:
                part_used.add(pe['id'])
                tt = dict(ptg)
                tt.setdefault('building', t.get('building'))
                for k in ('building:colour', 'roof:colour'):
                    if k in t and k not in tt:
                        tt[k] = t[k]
                for ppoly in polys_of(ppg):
                    sub = dict(rec)
                    B.building(sub, ppoly, tt, tier, sp if not num(tt.get('min_height')) else [], ep)
                    subs.append(sub)
            rec.update({'height_method': 'building:part (%d)' % len(my_parts), 'style': 'parts',
                        'base_z': min(x['base_z'] for x in subs), 'top_z': max(x['top_z'] for x in subs),
                        'levels': max(x['levels'] for x in subs)})
            hs = [num(pt.get('height')) or 0 for _, pt, _ in my_parts]
            rec['height_m'] = max(hs) if any(hs) else None
        else:
            for ppoly in polys_of(pg):
                B.building(rec, ppoly, t, tier, sp, ep)
        if sp:
            rec['pois'] = sp[:12]

    # ориентиры по точке (node): здания нет — карточка собирается по точке, модель ставится в неё же
    _nodes = {e['id']: e for e in els if e['type'] == 'node'}
    for oid_, L_ in MODEL_LANDMARKS.items():
        if not oid_.startswith('node/') or int(oid_.split('/')[1]) not in _nodes:
            continue
        e_ = _nodes[int(oid_.split('/')[1])]
        x_, y_ = to_local(e_['lat'], e_['lon'])
        z0_ = float(T.h(x_, y_))
        dist = float(Point(x_, y_).distance(home))
        tier = 'near' if dist <= NEAR_M else ('core' if core.contains(Point(x_, y_)) else 'context')
        fp = [[round(x_ + 13.5 * math.cos(a), 2), round(y_ + 13.5 * math.sin(a), 2)]
              for a in [2 * math.pi * k / 24 for k in range(25)]]
        rec = {'bid': len(records), 'id': oid_, 'dist_to_home_m': round(dist), 'tier': tier,
               'tags': e_.get('tags', {}), 'override': None, 'footprint': fp}
        records.append(rec)
        landmarks.append({'file': L_['file'], 'node': L_.get('node'), 'hide': L_.get('hide', []),
                          'pos': [round(x_, 2), round(z0_, 2), round(-y_, 2)],
                          'yaw': round(-math.radians(L_['az']), 4), 'bid': rec['bid'], 'tier': tier,
                          'oid': oid_})
        rec.update({'style': 'landmark', 'model': L_['file'].replace('../', ''), 'model_fit': L_['note'],
                    'height_m': L_['height'], 'height_method': 'отдельная модель (оценка автора модели)',
                    'levels': L_.get('levels', 1), 'base_z': round(z0_, 2), 'top_z': round(z0_ + L_['height'], 2)})

    print('  типовых моделей:', len(models), [m['mesh'] for m in models])
    print('  зданий:', len(records), 'по зонам:',
          {k: sum(1 for r in records if r['tier'] == k) for k in ('home', 'near', 'core', 'context')})

    tiles = []
    mat_cols = {'wall_plain': (0.9, 0.9, 0.9), 'roof_flat': (0.5, 0.5, 0.5), 'roof_pitched': (0.6, 0.4, 0.35)}
    for (sz, i, j), ms in sorted(B.tiles.items()):
        meshes = [('%s_%d_%d' % (tier, i, j), M) for tier, M in sorted(ms.items()) if not M.empty()]
        if not meshes:
            continue
        fn = ('b_%d_%d.glb' if sz == TILE else 'c_%d_%d.glb') % (i, j)
        write_glb(os.path.join(OUT, 'tiles', fn), meshes, mat_colors=mat_cols)
        tiles.append({'file': 'tiles/' + fn, 'x0': i * sz, 'y0': j * sz, 'size': sz})

    # ---------------- trees
    print('trees...')
    trees = []
    rng = np.random.default_rng(11)
    hard = []
    for e, t in lines:
        hard.append(LineString(way_coords(e)).buffer(road_width(t) / 2 + (2.5 if t['highway'] in VEHICLE else 0.8)))
    for e, t, pg in bl:
        hard.append(pg.buffer(3.0))
    for _, e, t, k, pg in areas:
        if t.get('amenity') == 'parking' or t.get('leisure') in ('pitch', 'playground') or k in ('water', 'square'):
            hard.append(pg)
    for e in els:
        t = e.get('tags', {})
        if e['type'] == 'way' and t.get('railway'):
            c = way_coords(e)
            if len(c) > 1:
                hard.append(LineString(c).buffer(2.5))
    _wl = next((lm for lm in landmarks if 'wheel' in lm['file']), None)
    _wc = Point(_wl['pos'][0], -_wl['pos'][2]) if _wl else None
    if _wc is not None:
        hard.append(_wc.buffer(18.0))   # внутри ограждения колеса деревьев нет (периметр модели ±17 м по плоскости)
        # коридоры подходов без деревьев: к двум проходам по концам плоскости колеса (оси модели, азимут 21°/111°)
        # и видовая поляна перед лицом колеса со стороны парка (t>0), как на фото с верхней дорожки
        _wa = (math.sin(math.radians(21.0)), math.cos(math.radians(21.0)))
        _wu = (math.sin(math.radians(111.0)), math.cos(math.radians(111.0)))

        def _wrect(t0, t1, s0, s1):
            return Polygon([(_wc.x + _wa[0] * t + _wu[0] * s, _wc.y + _wa[1] * t + _wu[1] * s)
                            for t, s in ((t0, s0), (t1, s0), (t1, s1), (t0, s1))])

        hard.append(_wrect(0.0, 34.0, -11.0, 11.0))
        hard.append(_wrect(-4.5, 4.5, 16.0, 42.0))
        hard.append(_wrect(-4.5, 4.5, -42.0, -16.0))
    hard = unary_union(hard + [home_zone])
    shapely.prepare(hard)

    def add_tree(x, y, src, h=None, kind=0):
        if not load.contains(Point(x, y)) or home_zone.contains(Point(x, y)) or river.contains(Point(x, y)) or \
                any(cg.contains(Point(x, y)) for cg in lm_cover.values()):
            return
        h = h or float(rng.uniform(7, 15))
        trees.append([round(x, 2), round(y, 2), round(float(T.h(x, y)), 2), round(h, 1),
                      round(h * float(rng.uniform(0.28, 0.4)), 2), kind, src])
    for e in els:
        t = e.get('tags', {})
        if e['type'] == 'node' and t.get('natural') == 'tree':
            x, y = to_local(e['lat'], e['lon'])
            add_tree(x, y, 0, num(t.get('height')), 1 if t.get('leaf_type') == 'needleleaved' else 0)
        elif e['type'] == 'way' and t.get('natural') == 'tree_row':
            ls = LineString(way_coords(e))
            n = max(1, int(ls.length / 7))
            for k in range(n + 1):
                p = ls.interpolate(ls.length * k / n)
                add_tree(p.x, p.y, 0)

    def scatter(pg, step, prob, src):
        if pg.is_empty:
            return
        x0, y0, x1, y1 = pg.bounds
        xs = np.arange(x0, x1, step)
        ys = np.arange(y0, y1, step)
        if not len(xs) or not len(ys):
            return
        X, Y = np.meshgrid(xs, ys)
        X = X + rng.uniform(-step * 0.4, step * 0.4, X.shape)
        Y = Y + rng.uniform(-step * 0.4, step * 0.4, Y.shape)
        m = shapely.contains_xy(pg, X, Y) & ~shapely.contains_xy(hard, X, Y) & (rng.random(X.shape) < prob)
        for x, y in zip(X[m], Y[m]):
            add_tree(float(x), float(y), src, kind=1 if rng.random() < 0.08 else 0)
    for _, e, t, k, pg in areas:
        if k in ('wood', 'forest'):
            scatter(pg.intersection(load), 5.5, 0.85, 1)
        elif k in ('park', 'garden', 'village_green', 'scrub'):
            scatter(pg.intersection(load), 8.0, 0.6, 1)
        elif k in ('grass',) and pg.area > 300:
            scatter(pg.intersection(load), 10.0, 0.35, 1)
    # городские дворы — асфальт/плитка: случайных деревьев нет; редкие деревья только в садах частных домов
    if not gardens.is_empty:
        scatter(gardens.intersection(load), 9.0, 0.35, 2)
    if _wc is not None:
        # за ограждением колеса — зелёная зона парка: деревья здесь плотнее обычного паркового рассева
        _park_pg = next((pg for _, e, t, k, pg in areas if k == 'park' and pg.contains(_wc)), None)
        if _park_pg is not None:
            scatter(_park_pg.intersection(_wc.buffer(52.0)).difference(_wc.buffer(18.0)).intersection(load), 7.0, 0.7, 1)
    print('  деревьев:', len(trees), '(из OSM: %d)' % sum(1 for t in trees if t[6] == 0))
    # подсветка крон на земле не рисуем — тени даёт рендер

    # ---------------- заборы и стены (barrier=* из OSM)
    print('barriers...')
    BM = Mesher()
    nb = {}
    clip_out = cover.buffer(0.5)
    for e in els:
        t = e.get('tags', {})
        bar = t.get('barrier')
        if e['type'] != 'way' or bar not in ('fence', 'wall', 'retaining_wall', 'hedge', 'city_wall', 'guard_rail'):
            continue
        c = way_coords(e)
        if len(c) < 2:
            continue
        g = LineString(c).intersection(load).difference(clip_out)
        if g.is_empty:
            continue
        ft = (t.get('fence_type') or '').lower()
        h = num(t.get('height'))
        if bar == 'hedge' or ft == 'hedge':
            kind, h, th = 'hedge', h or 1.3, 0.8
        elif bar in ('wall', 'city_wall') or ft in ('wall', 'brick', 'stone'):
            kind, h, th = 'wall', h or 2.2, 0.25
        elif bar == 'retaining_wall':
            kind, h, th = 'wall', h or 1.0, 0.4
        elif bar == 'guard_rail' or ft == 'railing':
            kind, h, th = 'fence_metal', h or 0.9, 0
        elif ft in ('chain_link', 'mesh', 'wire'):
            kind, h, th = 'fence_mesh', h or 2.0, 0
        elif ft in ('concrete', 'panel'):
            kind, h, th = 'fence_concrete', h or 2.2, 0
        elif ft in ('metal_sheet', 'sheet', 'wood', 'boards', 'corrugated'):
            kind, h, th = 'fence_sheet', h or 2.0, 0
        else:
            kind, h, th = 'fence_metal', h or 1.8, 0
        nb[kind] = nb.get(kind, 0) + 1
        wall_col = {'stone': (0.62, 0.6, 0.56), 'brick': (0.55, 0.33, 0.25)}.get(t.get('material'), (0.68, 0.67, 0.64))
        for part in getattr(g, 'geoms', [g]):
            if not isinstance(part, LineString) or part.length < 0.5:
                continue
            n = max(1, int(math.ceil(part.length / 3.0)))
            pts = [part.interpolate(part.length * k / n) for k in range(n + 1)]
            xs = np.array([p.x for p in pts])
            ys = np.array([p.y for p in pts])
            zs = T.h(xs, ys)
            dist = 0.0
            for k in range(n):
                ax, ay, bx, by = xs[k], ys[k], xs[k + 1], ys[k + 1]
                L = math.hypot(bx - ax, by - ay)
                if L < 1e-3:
                    continue
                za, zb = float(zs[k]) - 0.1, float(zs[k + 1]) - 0.1
                nx, ny = (by - ay) / L, -(bx - ax) / L
                if th == 0:
                    u0, u1 = dist / 2.5, (dist + L) / 2.5
                    BM.quad(kind, (ax, ay, za), (bx, by, zb), (bx, by, zb + h + 0.1), (ax, ay, za + h + 0.1),
                            (u0, 1), (u1, 1), (u1, 0), (u0, 0), (1.0, 1.0, 1.0), -1, normal=(nx, ny, 0))
                else:
                    col = lin((0.3, 0.45, 0.22)) if kind == 'hedge' else lin(wall_col)
                    mat = 'hedge' if kind == 'hedge' else 'wall_plain'
                    o = th / 2
                    A1, B1 = (ax + nx * o, ay + ny * o), (bx + nx * o, by + ny * o)
                    A2, B2 = (ax - nx * o, ay - ny * o), (bx - nx * o, by - ny * o)
                    ztop_a, ztop_b = za + h + 0.1, zb + h + 0.1
                    uv = [(dist / 3, 1), ((dist + L) / 3, 1), ((dist + L) / 3, 1 - h / 3), (dist / 3, 1 - h / 3)]
                    BM.quad(mat, (*A1, za), (*B1, zb), (*B1, ztop_b), (*A1, ztop_a), *uv, col, -1, normal=(nx, ny, 0))
                    BM.quad(mat, (*B2, zb), (*A2, za), (*A2, ztop_a), (*B2, ztop_b), *uv, col, -1, normal=(-nx, -ny, 0))
                    BM.quad(mat, (*A1, ztop_a), (*B1, ztop_b), (*B2, ztop_b), (*A2, ztop_a),
                            (0, 0), (L / 3, 0), (L / 3, th / 3), (0, th / 3), mul(col, 0.95), -1, normal=(0, 0, 1))
                dist += L
    write_glb(os.path.join(OUT, 'barriers.glb'), [('barriers', BM)],
              mat_colors={'wall_plain': (0.7, 0.7, 0.68), 'hedge': (0.3, 0.45, 0.22)})
    print('  заборов/стен:', nb)

    # ---------------- уличные детали: фонари, опоры и провода трамвая, подписи
    print('street furniture & labels...')
    SM = Mesher()
    c_pole, c_lamp = lin((0.33, 0.35, 0.36)), lin((0.92, 0.92, 0.86))
    bld_union = unary_union([pg for _, _, pg in bl])
    shapely.prepare(bld_union)

    def pole(x, y, h, w=0.22, col=c_pole):
        z = float(T.h(x, y)) - 0.1
        B.hexa(SM, [(x - w / 2, y - w / 2, z), (x + w / 2, y - w / 2, z), (x + w / 2, y + w / 2, z), (x - w / 2, y + w / 2, z),
                    (x - w / 3, y - w / 3, z + h), (x + w / 3, y - w / 3, z + h), (x + w / 3, y + w / 3, z + h),
                    (x - w / 3, y + w / 3, z + h)], 'wall_plain', col, -1)
        return z

    lamp_heads = []   # светильники для ночного режима просмотрщика (glTF: x, y вверх, -y)

    def lamp(x, y, dx, dy):
        z = pole(x, y, 9.0, 0.2)
        ex, ey = x + dx * 1.8, y + dy * 1.8
        lamp_heads.append([round(ex, 1), round(z + 8.65, 1), round(-ey, 1)])
        hw = 0.05
        px, py = -dy * hw, dx * hw
        B.hexa(SM, [(x + px, y + py, z + 8.8), (ex + px, ey + py, z + 8.8), (ex - px, ey - py, z + 8.8), (x - px, y - py, z + 8.8),
                    (x + px, y + py, z + 8.95), (ex + px, ey + py, z + 8.95), (ex - px, ey - py, z + 8.95),
                    (x - px, y - py, z + 8.95)], 'wall_plain', c_pole, -1)
        hx, hy, k = ex, ey, 0.25
        B.hexa(SM, [(hx - k, hy - k, z + 8.7), (hx + k, hy - k, z + 8.7), (hx + k, hy + k, z + 8.7), (hx - k, hy + k, z + 8.7),
                    (hx - k, hy - k, z + 8.85), (hx + k, hy - k, z + 8.85), (hx + k, hy + k, z + 8.85),
                    (hx - k, hy + k, z + 8.85)], 'wall_plain', c_lamp, -1)

    lamp_pts = []
    for e in els:   # фонари из OSM
        t = e.get('tags', {})
        if e['type'] == 'node' and t.get('highway') == 'street_lamp':
            x, y = to_local(e['lat'], e['lon'])
            if load.contains(Point(x, y)):
                lamp_pts.append((x, y, None))
    n_osm_lamps = len(lamp_pts)
    for e, t in lines:   # процедурно: вдоль магистральных улиц, шаг ~32 м с обеих сторон
        if t['highway'] not in MAIN_ROADS:
            continue
        ls = LineString(way_coords(e))
        off = road_width(t) / 2 + 1.3
        for side in (-1, 1):
            o = ls.offset_curve(side * off)
            for part in getattr(o, 'geoms', [o]):
                if part.length < 10:
                    continue
                for dd in np.arange(8.0, part.length, 32.0):
                    q = part.interpolate(dd)
                    if not load.contains(q) or bld_union.distance(q) < 1.5 or home_zone.contains(q) \
                            or any(math.hypot(q.x - a, q.y - b) < 14 for a, b, _ in lamp_pts):
                        continue
                    nq = ls.interpolate(ls.project(q))
                    dx, dy = nq.x - q.x, nq.y - q.y
                    dl = math.hypot(dx, dy) or 1
                    lamp_pts.append((q.x, q.y, (dx / dl, dy / dl)))
    for x, y, dirn in lamp_pts:
        if dirn is None:   # из OSM: кронштейн к ближайшей проезжей части
            q = Point(x, y)
            near = min(veh_lines, key=lambda l: l.distance(q)) if veh_lines else None
            if near is None:
                dirn = (1, 0)
            else:
                nq = near.interpolate(near.project(q))
                dl = math.hypot(nq.x - x, nq.y - y) or 1
                dirn = ((nq.x - x) / dl, (nq.y - y) / dl)
        lamp(x, y, *dirn)
    # трамвай: опоры по краям коридора путей + контактный провод над каждым путём
    tram = [LineString(way_coords(e)) for e in els if e['type'] == 'way' and e.get('tags', {}).get('railway') == 'tram'
            and len(e.get('nodes', [])) > 1]
    tram = [l for l in tram if l.intersects(load)]
    wires, n_tpoles = [], 0
    if tram:
        corridor = unary_union([l.buffer(2.9, cap_style='flat') for l in tram])
        for pgc in polys_of(corridor):
            r = pgc.exterior
            for dd in np.arange(0, r.length, 34.0):
                q = r.interpolate(dd)
                if load.contains(q) and bld_union.distance(q) > 1.0 and not home_zone.contains(q):
                    pole(q.x, q.y, 8.0, 0.26)
                    n_tpoles += 1
        for l in tram:
            g = l.intersection(load)
            for part in getattr(g, 'geoms', [g]):
                if part.geom_type != 'LineString' or part.length < 5:
                    continue
                pts = [part.interpolate(dd) for dd in list(np.arange(0, part.length, 8.0)) + [part.length]]
                wires.append([[round(q.x, 2), round(float(T.h(q.x, q.y)) + 6.2, 2), round(-q.y, 2)] for q in pts])
    write_glb(os.path.join(OUT, 'street.glb'), [('street', SM)], mat_colors={'wall_plain': (0.8, 0.8, 0.8)})
    print('  фонарей: %d (из OSM %d), опор трамвая: %d, проводов: %d' % (len(lamp_pts), n_osm_lamps, n_tpoles, len(wires)))

    # подписи
    labels = []
    by_name = {}
    for e, t in lines:
        if t.get('name') and (t['highway'] in VEHICLE or t['highway'] == 'pedestrian'):
            by_name.setdefault(t['name'], []).append(LineString(way_coords(e)))
    for name, lss in by_name.items():
        u = unary_union(lss)
        g = (linemerge(u) if u.geom_type == 'MultiLineString' else u).intersection(load.buffer(-15))
        parts = sorted((p for p in getattr(g, 'geoms', [g]) if p.geom_type == 'LineString'), key=lambda p: -p.length)
        if not parts or parts[0].length < 50:
            continue
        P0 = parts[0]
        nlab = max(1, int(P0.length // 380))
        for k in range(nlab):
            q = P0.interpolate((k + 0.5) / nlab, normalized=True)
            labels.append({'text': name, 'kind': 'street', 'pos': [round(q.x, 1), round(float(T.h(q.x, q.y)) + 3.0, 1),
                                                                    round(-q.y, 1)]})
    rec_by_id = {r['id']: r for r in records}
    seen = set()
    for e in els:
        t = e.get('tags', {})
        name = t.get('name')
        if not name or 'highway' in t:
            continue
        kind = None
        if t.get('railway') == 'tram_stop' or (t.get('public_transport') == 'platform' and t.get('tram') == 'yes'):
            kind = 'stop'
        elif t.get('leisure') in ('park', 'garden', 'stadium') or t.get('natural') == 'water' or t.get('water') == 'lake':
            kind = 'area'
        elif t.get('amenity') in ('place_of_worship', 'theatre', 'cinema', 'marketplace', 'university', 'arts_centre') \
                or t.get('tourism') in ('attraction', 'museum') or t.get('shop') == 'mall' \
                or (e['type'] != 'node' and 'building' in t):
            kind = 'poi'
        if not kind:
            continue
        if e['type'] == 'node':
            x, y = to_local(e['lat'], e['lon'])
            pg = None
        else:
            pg = element_polygon(e)
            if pg is None:
                continue
            q = pg.representative_point()
            x, y = q.x, q.y
        if not load.contains(Point(x, y)) or (name, kind) in seen:
            continue
        if kind == 'area' and pg is not None and pg.area < 3000:
            continue
        if kind == 'poi' and pg is not None and pg.area < 400 and not t.get('tourism'):
            continue   # киоски/павильоны с названием
        seen.add((name, kind))
        oid = '%s/%d' % (e['type'], e['id'])
        if oid in UNIQUE_OF:
            continue   # у особых объектов — своя подпись «на доработку» ниже
        if oid in rec_by_id and rec_by_id[oid]['tier'] == 'home':
            continue   # у дома — одна общая подпись ниже
        z = rec_by_id[oid]['top_z'] + 4 if oid in rec_by_id and 'top_z' in rec_by_id[oid] else float(T.h(x, y)) + (
            4 if kind == 'stop' else 10)
        labels.append({'text': name, 'kind': kind, 'pos': [round(x, 1), round(z, 1), round(-y, 1)]})
    labels.append({'text': 'ЖК «Баку»', 'kind': 'home', 'pos': [55.0, 78.0, -40.0]})
    # особые объекты на доработку: подпись над объектом и список в scene.json
    by_oid = {'%s/%d' % (e['type'], e['id']): e for e in els}
    todo = []
    for oid, u_ in UNIQUE_TODO.items():
        e = by_oid.get(oid)
        if e is None:
            print('  ! особый объект %s (%s) не найден в OSM' % (oid, u_['name']))
            continue
        if e['type'] == 'node':
            x, y = to_local(e['lat'], e['lon'])
            g = Point(x, y)
        else:
            g = element_polygon(e)
            if g is None:
                g = unary_union([LineString(way_coords(by_oid[a])) for a in [oid] + u_.get('also', [])
                                 if a in by_oid and len(way_coords(by_oid[a])) > 1])
        gi = g.intersection(load)
        if gi.is_empty:
            print('  ! особый объект %s (%s) вне области' % (oid, u_['name']))
            continue
        if gi.geom_type in ('LineString', 'MultiLineString'):
            ln = max(getattr(gi, 'geoms', [gi]), key=lambda q: q.length)
            q = ln.interpolate(0.5, normalized=True)
        else:
            q = gi.representative_point() if gi.geom_type != 'Point' else gi
        r_ = rec_by_id.get(oid)
        z = r_['top_z'] + 6 if r_ and 'top_z' in r_ else float(T.h(q.x, q.y)) + (30 if e['type'] == 'node' else 14)
        labels.append({'text': '⚑ ' + u_['name'], 'kind': 'todo', 'pos': [round(q.x, 1), round(z, 1), round(-q.y, 1)]})
        todo.append({'id': oid, 'also': u_.get('also', []), 'name': u_['name'], 'note': u_['note'],
                     'bid': r_['bid'] if r_ else None, 'pos': [round(q.x, 1), round(z, 1), round(-q.y, 1)]})
    print('  особых объектов на доработку:', len(todo))
    print('  подписей:', len(labels))

    for f in os.listdir(os.path.join(OUT, 'textures')):
        if f.startswith('ground'):
            os.remove(os.path.join(OUT, 'textures', f))
    G.finish(gtiles, os.path.join(OUT, 'textures'))
    textures.make_all(os.path.join(OUT, 'textures'))

    # ---------------- sidecars
    json.dump(records, open(os.path.join(OUT, 'buildings.json'), 'w', encoding='utf-8'), ensure_ascii=False)
    # список зданий ближней зоны для ручной проверки (что взято из OSM, что оценено)
    import csv
    with open(os.path.join(OUT, 'review_near.csv'), 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f, delimiter=';')
        w.writerow(['osm_id', 'до дома, м', 'адрес', 'название', 'тип', 'этажей', 'высота, м', 'метод высоты',
                    'крыша', 'фасад', 'правка'])
        for r in sorted((r for r in records if r['tier'] == 'near'), key=lambda r: r['dist_to_home_m']):
            t = r['tags']
            w.writerow([r['id'], r['dist_to_home_m'], ' '.join(filter(None, [t.get('addr:street'), t.get('addr:housenumber')])),
                        t.get('name', ''), t.get('building', ''), r.get('levels'), r.get('height_m'),
                        r.get('height_method'), r.get('roof'), r.get('style'), 'да' if r.get('override') else ''])
    json.dump({'fields': ['x', 'y', 'z', 'height', 'crown_r', 'kind(0 лиственное,1 хвойное)',
                          'source(0 OSM, 1 процедурно в парке/лесу/на газоне, 2 процедурно в садах частных домов)'],
               'trees': trees},
              open(os.path.join(OUT, 'trees.json'), 'w', encoding='utf-8'), ensure_ascii=False)

    def ring(g):
        g = max(polys_of(g), key=lambda p: p.area)
        r = g.exterior
        pts = [r.interpolate(d) for d in np.arange(0, r.length, 3.0)] + [Point(r.coords[0])]
        return [[round(p.x, 1), round(p.y, 1), round(float(T.h(p.x, p.y)), 2)] for p in pts]
    # ночной режим просмотрщика: у фасадов маска стёкол — альфа текстуры (tools/textures.py), окно = ячейка
    # текстуры (пролёт x этаж); cells — ячеек в текстуре по u и v; kind — какая кривая доли горящих окон по часам
    win_kind = {'office': 'office', 'glass': 'office', 'shop': 'shop', 'school': 'office', 'ind': 'office'}
    facade_mats = {}
    for st in textures.CELLS:
        name = 'facade_' + st
        facade_mats[name] = {'map': 'textures/%s.png' % name,
                             'win': {'cells': list(textures.CELLS[st]), 'kind': win_kind.get(st, 'res')}}
    facade_mats['facade_office']['roughness'] = 0.5
    facade_mats['facade_shop']['roughness'] = 0.6
    facade_mats['facade_glass'].update({'roughness': 0.12, 'metalness': 0.5})
    scene = {
        'name': 'Днепр — участок 1: ЖК «Баку»',
        'origin': {'lat': LAT0, 'lon': LON0},
        'elevation_origin_m': round(T.e0, 2),
        'axes': 'glTF/three: X = восток, Y = вверх, Z = юг (-север); 2D-данные (footprint, trees): x = восток, y = север',
        'terrain': {'file': 'terrain.glb', 'textures': {g['name']: g['file'] for g in gtiles}, 'min': hmin,
                    'max': hmax, 'bounds': tex_bounds},
        'tiles': tiles,
        'buildings': 'buildings.json',
        'trees': 'trees.json',
        'home': {'model': '../buildings/home/model.glb', 'metadata': '../buildings/home/metadata.json', 'position': [0, 0, 0],
                 'center': [55, 40], 'osm_ways': list(HOME_WAYS), 'parts': home_part_bids},
        'boundary': {'core': ring(core), 'load': ring(load)},
        'materials': {
            **facade_mats,
            # балкон: одна ячейка на балкон, поэтому окно задаёт сетка по положению (world)
            'balcony_glz': {'map': 'textures/balcony_glz.png', 'roughness': 0.5, 'win': {'world': True, 'kind': 'res'}},
            'wall_plain': {'map': 'textures/wall_plain.png'}, 'roof_flat': {'map': 'textures/roof_flat.png'},
            'roof_pitched': {'map': 'textures/roof_pitched.png'},
            'fence_metal': {'map': 'textures/fence_metal.png', 'alpha': True, 'vertexColors': False},
            'fence_mesh': {'map': 'textures/fence_mesh.png', 'alpha': True, 'vertexColors': False},
            'fence_concrete': {'map': 'textures/fence_concrete.png', 'vertexColors': False, 'doubleSide': True},
            'fence_sheet': {'map': 'textures/fence_sheet.png', 'vertexColors': False, 'doubleSide': True},
            'hedge': {'map': 'textures/wall_plain.png', 'roughness': 1.0},
        },
        'barriers': 'barriers.glb',
        'models': {'file': 'models/khrushchyovka.glb', 'instances': models, 'window_uv': khr_window_uv()},
        'landmarks': [{**{k: v for k, v in lm.items() if k != 'oid'}, 'parts': part_bids.get(lm['oid'], {})}
                      for lm in landmarks],
        # азимут сетки главных улиц (Бандери, Філософська, Алексєєнко ~19.6°; Лесі Українки, Яворницького ~110°)
        'street_axis_az': 19.6,
        'street': 'street.glb',
        'wires': wires,
        'lamps': lamp_heads,
        'labels': labels,
        'todo': todo,
        'detail': {'near_m': NEAR_M, 'tiers': {
            'near': 'окна (атлас 4x4 вариантов), витрины, парапет, карниз, балконы/лоджии, надстройки на крыше, входы',
            'core': 'то же, что near',
            'context': 'окна и витрины, парапет; без балконов, карнизов и входов'}},
    }
    json.dump(scene, open(os.path.join(OUT, 'scene.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    import datetime
    stamp = lambda p: datetime.datetime.fromtimestamp(os.path.getmtime(p)).strftime('%Y-%m-%d')  # noqa: E731
    project = {
        'name': 'Локальная 3D-карта: Днепр, центр от вокзала до Монастирського острова (ЖК «Баку»)',
        'crs': {'exchange': 'EPSG:4326 (WGS84)',
                'scene': 'локальная равнопромежуточная проекция вокруг origin, метры; x восток, y север, z вверх',
                'origin': {'lat': LAT0, 'lon': LON0, 'note': 'совпадает с origin модели buildings/home/model.glb'},
                'elevation_origin_m': round(T.e0, 2)},
        'boundary': {'core': 'boundary/area.geojson', 'load_area': 'boundary/load_area.geojson',
                     'builder': 'tools/build_boundary.py',
                     'sketch': 'boundary/sketch_ext3.geojson (набросок пользователя 2026-12-30, привязан по 4 точкам; '
                               'ориентир, граница проведена по улицам и воде)',
                     'sketch_ext4': 'boundary/sketch_ext4.geojson (линия пользователя на карте Google 2027-01-01 — '
                                    'юго-восточный угол до вул. Набережна Перемоги, 56-А и аквапарку Happy Day; привязана '
                                    'по метке адреса и прежнему краю, ~50 м; ориентир, край по улицам и воде)',
                     'previous': 'boundary/load_area_v2.geojson (область до расширения 2026-12-30), '
                                 'boundary/load_area_v3.geojson (до расширения 2027-01-01)'},
        'datasets': [
            {'id': 'osm', 'file': 'source/osm/raw_bbox.json', 'source': 'OpenStreetMap via Overpass API',
             'osm_base_timestamp': osm.get('osm3s', {}).get('timestamp_osm_base'),
             'downloaded': stamp(path('source', 'osm', 'raw_bbox.json')), 'license': 'ODbL 1.0',
             'attribution': '© участники OpenStreetMap',
             'importer': 'tools/fetch_osm.py (bbox 48.424,34.995 — 48.497,35.095; прежняя выгрузка сохраняется '
                         'как raw_bbox_<дата>.json)'},
            {'id': 'dem', 'file': 'source/terrain/' + T.src, 'source': 'Copernicus DEM GLO-30 (AWS open data)',
             'downloaded': stamp(path('source', 'terrain', T.src)),
             'license': 'Copernicus DEM licence (свободное использование с атрибуцией)',
             'attribution': '© DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by the European Union and ESA',
             'note': 'это DSM (с крышами и кронами); рельеф получен фильтром 15-го перцентиля 5x5 + сглаживание — оценка'},
            {'id': 'home', 'file': 'buildings/home/model.glb', 'source': 'индивидуальная модель (buildings/home/build_baku.py)',
             'metadata': 'buildings/home/metadata.json',
             'note': 'включает дом вул. Старокозацька, 71 (узел Starokozatska_71, OSM way/89596846): уличный фасад — '
                     'по снимку панорамы улиц от пользователя (buildings/home/starokozatska71_front.webp, только '
                     'образец, в сайт не входит), тыл — по фото 1, 8, 9; высоты и линия среза тыла — оценка'},
            {'id': 'overrides', 'file': 'custom/overrides.json', 'source': 'ручные правки пользователя'},
            {'id': 'khrushchyovka', 'file': 'buildings/khrushchyovka/khrushchyovka.py',
             'source': 'типовая модель пользователя (процедурный генератор Blender); варианты длины — '
                       'tools/gen_khrushchyovka.py -> processed/models/khrushchyovka.glb'},
            {'id': 'trc', 'file': 'buildings/trc/trc.glb',
             'source': 'модель ТРЦ «Приозерний» с магазином «Теремок» и пристройкой (buildings/trc/build_trc.py) по фото '
                       'пользователя; контуры и рельеф — вырезка из карты buildings/trc/site.json; детали и высоты — '
                       'оценка по фото, рекламные щиты обобщённые'},
            {'id': 'ozerka', 'file': 'buildings/ozerka/ozerka.glb',
             'source': 'модель рынка «Озерка» на всю территорию OSM way/61335323 (buildings/ozerka/build_ozerka.py) по '
                       'фото пользователя: главный корпус, крылья и магазины фасада, ротонда, павильоны по контурам '
                       'OSM, процедурные крытые ряды; контуры и рельеф — вырезка из карты buildings/ozerka/site.json; '
                       'высоты и расположение рядов — оценка, вывески рядов обобщённые'},
            {'id': 'theatre', 'file': 'buildings/theatre/theatre.glb',
             'source': 'модель пользователя: Літній театр «Мушля», парк ім. Л. Глоби (buildings/theatre/build_theatre.py); '
                       'высоты — оценка по фотографиям (см. buildings/theatre/README.md)'},
            {'id': 'theatre2', 'file': 'buildings/theatre2/theatre2.glb',
             'source': 'модель Дніпровського академічного театру, OSM way/1211198125 и перекрывающиеся контуры way/30889180 '
                       '(buildings/theatre2/build_theatre2.py) по трём фото пользователя: главный '
                       'фасад с колоннадой, боковой рустованный фасад, сценический объём; контур '
                       'и рельеф — вырезка из карты buildings/theatre2/site.json; габариты, '
                       'этажность, высоты и декоративные детали — оценка по фото (см. '
                       'buildings/theatre2/README.md)',
             'created': '2026-12-30'},
            {'id': 'athlant', 'file': 'buildings/athlant/athlant.glb',
             'source': 'модель ЖК «Атлант», вул. Володимира Антоновича, 36: пять смыкающихся '
                       'корпусов 36-К, 36-Д, 36-Б, 36-А, 36-М (OSM way/1221531503, 1479977683, '
                       '1479977682, 1479977681, 1479977680; buildings/athlant/build_athlant.py) '
                       'по фото пользователя; контуры и рельеф — вырезка из карты '
                       'buildings/athlant/site.json; этажность (12), высоты, выносы эркеров и '
                       'витражей, состав модулей фасадов — оценка по фото (см. '
                       'buildings/athlant/README.md)',
             'created': '2026-12-30'},
            {'id': 'mayak', 'file': 'buildings/mayak/mayak.glb',
             'source': 'модель ЖК (БФК) «MAYAK», вул. Січеславська Набережна, 53-А, OSM way/1153608329 '
                       '(buildings/mayak/build_mayak.py) по фото пользователя: башня (высокий корпус с косым верхом, '
                       'кирпичный северный фасад с колонной балконов, низкий корпус с коньком) на стилобате с '
                       'кирпичным навесом на колоннах; контур, части building:part и рельеф — вырезка из карты '
                       'buildings/mayak/site.json; общая высота 127 м — из открытых источников в интернете (не '
                       'проектная документация), этажность 36 (4 уровня стилобата + 32 этажа башни) — по данным '
                       'пользователя и объявлений; раскладка корпусов в плане, уклоны кровель и детали — оценка по фото',
             'created': '2026-12-30'},
            {'id': 'menorah', 'file': 'buildings/menorah/menorah.glb',
             'source': 'модель многофункционального центра «Менора», вул. Шолом-Алейхема, 4, OSM relation/3206479 '
                       '(семь башен building:part relation/3206480–3206486 и «короны» way/237950927–237950933), с '
                       'синагогой «Золота Роза» (way/83052069, портик way/1209178619, колонны way/1209178620–23) и '
                       'пристройками way/83052074, 313806026, 1209178624 (buildings/menorah/build_menorah.py) по фото '
                       'пользователя; контуры, высоты башен и корон, рельеф — вырезка из карты '
                       'buildings/menorah/site.json; ритм этажей 3.5 м, состав фасадов, высоты синагоги (OSM 10 м) и '
                       'восточной пристройки (OSM 8 м), окна невидимых фасадов — оценка по фото (см. '
                       'buildings/menorah/README.md)',
             'created': '2026-12-31'},
            {'id': 'most', 'file': 'buildings/most/most.glb',
             'source': 'модель комплекса «Мост-Сити», вул. Королеви Єлизавети ІІ, 2: ТРЦ «Мост-Сіті центр» OSM '
                       'way/1331908773 (12 частей building:part, в т. ч. пирамида way/1319890736, куб way/1319890737, '
                       'консоль way/1331908777, мостик way/1331733675) и башни way/82817333 и relation/20271340 с '
                       'ядрами way/1331733673, 1331733674 (buildings/most/build_most.py) по фото пользователя; '
                       'контуры, этажность частей ТРЦ, точки магазинов (тексты вывесок) и рельеф — вырезка из карты '
                       'buildings/most/site.json; крыша северной башни ~99 м — SkyscraperPage (не проектная '
                       'документация); этаж ТРЦ 3.8 м, состав колец и этажей башен (счёт по фото), высота южной '
                       'башни, расстановка витрин и щитов, тексты щитов — оценка (см. buildings/most/README.md)',
             'created': '2026-12-31'},
            {'id': 'wheel', 'file': 'buildings/wheel/wheel.glb',
             'source': 'модель колеса обозрения парка ім. Л. Глоби, ориентир по точке OSM '
                       'node/2403137493 (buildings/wheel/site.json; ротонда way/1176471503 — узел Rotunda '
                       'той же модели) (buildings/wheel/build_wheel.py) по двум фото пользователя: двойной '
                       'обод, 18 кабинок, А-опоры, периметральное ограждение с проходами только по концам '
                       'плоскости колеса с грунтовых троп парка; контур и рельеф (с холмом raise_wheel_hill) — вырезка из '
                       'карты buildings/wheel/site.json; высота 28 м — из открытых источников, габариты, '
                       'фаза кабинок и цвета — оценка по фото (см. buildings/wheel/README.md)',
             'created': '2026-12-31'},
            {'id': 'firestation', 'file': 'buildings/firestation/firestation.glb',
             'source': 'модель пожарной части, OSM way/89596718 (amenity=fire_station, адрес «2»), с крыльями '
                       'way/89596750 и way/89596843 (tourism=museum) и корпусами во дворе way/89596717 и '
                       'way/89596841 (вул. Старокозацька, 69) (buildings/firestation/build_firestation.py) по пяти '
                       'фото пользователя (панорамы улиц и снимок с дрона): депо с арочными воротами, ризалитом и '
                       'башней, крылья с металлочерепицей, бетонный корпус 69 с плакатом и мачтой; контуры, рельеф и '
                       'уровни полов — вырезка из карты buildings/firestation/site.json; высоты этажей и башни, уклоны '
                       'кровель, задние фасады, высота корпусов во дворе и мачты, эмблемы и плакат (обобщённые) — '
                       'оценка по фото (см. buildings/firestation/README.md)',
             'created': '2027-01-01'},
            {'id': 'arena', 'file': 'buildings/arena/arena.glb',
             'source': 'модель бизнес-центра «Арена-Тауер», OSM way/90224171 (building=office, building:levels=24, '
                       'height=86), и упрощённая модель стадиона «Дніпро-Арена» (relation/9080596, кровля '
                       'relation/18271473 и её стеклянная полоса relation/18271474, корпус западной трибуны way/1332602769, терраса у северной трибуны '
                       'way/1332628949, поле way/1332602004) (buildings/arena/build_arena.py) по девяти фото '
                       'пользователя (снимки с дрона, с улицы, изнутри стадиона, проектный рендер башни; на двух — '
                       'башня недостроена); контуры и рельеф — вырезка из карты buildings/arena/site.json; высоты '
                       'пластин башни и их этажность, рёбра, террасы, отметка поля, высота кровли, ряды трибун, ферма '
                       'и этажность корпусов — оценка по фото (см. buildings/arena/README.md)',
             'created': '2027-01-01'},
            {'id': 'novodvoryansky', 'file': 'buildings/novodvoryansky/novodvoryansky.glb',
             'source': 'модель ЖК «Новодворянський», OSM way/879673388 (building=apartments, building:levels=26, '
                       'вул. Володимира Вернадського, 29-К) (buildings/novodvoryansky/build_novodvoryansky.py) по трём '
                       'фото пользователя (с севера сверху, с вул. Вернадського, рендер застройщика с сайта ЛУН); контур '
                       'и рельеф — вырезка из карты buildings/novodvoryansky/site.json; высоты этажей, размер башни и '
                       'положение подиума, раскладка рам на невидимых фасадах, кровля — оценка по фото '
                       '(см. buildings/novodvoryansky/README.md)',
             'created': '2027-01-01'},
            {'id': 'iq-house', 'file': 'buildings/iq-house/iq_house.glb',
             'source': 'модель ЖК «iQ-House», OSM way/1221527240 (building=apartments, building:levels=20, '
                       'вул. Володимира Моссаковського, 7) и дом 5 того же комплекса way/1290954329 (третье крыло «П») '
                       '(buildings/iq-house/build_iq_house.py) по фото пользователя '
                       '(с дрона с юга, сверху 2018, двор, рендер застройщика с сайта ЛУН) и его словам (наружные пояса '
                       'горизонтальные, во дворе вертикальные полосы); число секций и '
                       'этажность «9-11, 15, 20», потолки 3–3.3 м, крышная котельная — страница ЖК на lun.ua; контур '
                       'и рельеф — вырезка из карты buildings/iq-house/site.json; раскладка секций по этажности, '
                       'высоты этажей, цветовые вставки дворовых фасадов — оценка по фото (см. buildings/iq-house/README.md)',
             'created': '2027-01-02'},
            {'id': 'amsterdam', 'file': 'buildings/amsterdam/amsterdam.glb',
             'source': 'модель комплекса «Амстердам», OSM way/151360605 (building=terrace, building:levels=4, '
                       'name Амстердам, addr 15), «Амстердам 2» way/228895352 (building=terrace, building:levels=3) и '
                       'подиум way/151360601 (building=yes, Січеславська Набережна, 53) '
                       '(buildings/amsterdam/build_amsterdam.py) по шести фото пользователя (с набережной, с дрона с '
                       'севера и северо-запада, с востока, сверху с юга 2011); 7 этажей — SkyscraperPage (Amsterdam, '
                       '15 Shaumian St., 2004–2007); контуры и рельеф — вырезка из карты buildings/amsterdam/site.json; '
                       'раскладка щипцов и эркеров, высоты этажей, цоколя и башни, этажность «Амстердама 2» и подиума, '
                       'невидимые фасады — оценка по фото (см. buildings/amsterdam/README.md)',
             'created': '2027-01-02'},
            {'id': 'railway', 'file': 'buildings/railway/railway.glb',
             'source': 'модель вокзала Дніпро-Головний, OSM way/32202196 (building=train_station, addr 11) и его '
                       '80 частей building:part (высоты и контуры объёмов, точки колонн), платформы railway=platform, '
                       'навесы над ними — 45 контуров building=roof (стеклянные своды и плоские полосы), пешеходный мост way/64580256 и его лестницы highway=steps '
                       '(buildings/railway/build_railway.py) по четырём фото пользователя (главный фасад с площади, '
                       'колоннада, с высоты с юго-запада, со стороны путей); вырезка контуров и рельефа — '
                       'buildings/railway/site.json; отметки арки и аттиков, кровли, окна невидимых фасадов, высота '
                       'навесов, платформ и моста, расстановка опор моста, тыльные буквы «ДНІПРО» — оценка по фото '
                       '(см. buildings/railway/README.md)',
             'created': '2027-01-02'},
        ],
        'viewer': {'app': 'viewer/index.html', 'library': 'three.js 0.188.0 (MIT), локальная копия viewer/lib',
                   'run': 'python tools/serve.py  ->  http://localhost:8080/viewer/'},
        'processed': 'processed/scene.json',
        'not_yet_compared': ['Overture Maps Buildings', 'Microsoft Global ML Building Footprints',
                             'исторический импорт зданий Днепра (2015)'],
    }
    json.dump(project, open(path('project.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('готово:', OUT)


if __name__ == '__main__':
    main()
