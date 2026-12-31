"""Вырезка участка карты под модель комплекса «Мост-Сити» (вул. Королеви Єлизавети ІІ, 2): контур ТРЦ
«Мост-Сіті центр» и его части (building:part: корпуса по этажности, стеклянная пирамида, куб «МОСТ» на крыше,
консоль над входом и её колонны, мостик над проездом), две круглые башни (северная жилая way/82817333 и южная
бизнес-центр с паркингом relation/20271340 с частями), их ядра-«пластины», соседние проезды и рельеф сцены.

Запуск (из корня проекта или отсюда):  python buildings/most/extract_site.py  ->  buildings/most/site.json
Нужен только при изменении выгрузки OSM или рельефа: генератор модели build_most.py читает лишь site.json.

Координаты — локальные метры сцены (x восток, y север), высоты — метры от отметки e0 сцены.
origin — центр контура ТРЦ (way/1331908773) и минимальная отметка рельефа под его вершинами: ровно так карта
(tools/build_scene.py, MODEL_LANDMARKS) ставит модель.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'tools'))

import numpy as np                                   # noqa: E402
import shapely                                       # noqa: E402
from shapely.geometry import LineString, Point, Polygon, shape  # noqa: E402
from shapely.geometry.polygon import orient          # noqa: E402
from shapely.ops import unary_union                  # noqa: E402

import build_scene as S                              # noqa: E402

MAIN = ('way', 1331908773)          # building=yes shop=mall name=Мост-Сіті центр
TOWERS = {                           # круглые башни (отдельные здания OSM)
    'north': {'building': ('way', 82817333)},                  # ЖК «Мост-сіті», apartments, building:levels=25
    'south': {'building': ('relation', 20271340),              # building=parking (паркинг + бизнес-центр)
              'parts': [('relation', 20271342), ('relation', 20271341)]},   # 6 эт. паркинга; стекло min_level 6..28
}
CORES = {'north': 1331733674, 'south': 1331733673}            # «пластины» ядер у башен, building:levels=28
EXTRA_PARTS = [1331733675]          # мостик над проездом во двор (5 эт., min_level 2): вне контура ТРЦ, но его часть


def ring(p):
    return [[round(x, 3), round(y, 3)] for x, y in orient(p, 1.0).exterior.coords]


def main():
    els = S.load_osm()['elements']
    by = {(e['type'], e['id']): e for e in els}
    ways = {e['id']: e for e in els if e['type'] == 'way'}
    mp = orient(S.element_polygon(by[MAIN]), 1.0)

    # рельеф — тем же классом и в тех же границах, что и при сборке карты
    g = shape(json.load(open(S.path('boundary', 'load_area.geojson'), encoding='utf-8'))['features'][0]['geometry'])
    load = shapely.transform(g, lambda xy: np.column_stack(S.to_local(xy[:, 1], xy[:, 0])))
    bx0, by0, bx1, by1 = load.bounds
    gx0, gy0 = math.floor((bx0 - 2) / S.GRID) * S.GRID, math.floor((by0 - 2) / S.GRID) * S.GRID
    tb = (gx0, gy0, gx0 + math.ceil((bx1 + 2 - gx0) / S.GTILE) * S.GTILE,
          gy0 + math.ceil((by1 + 2 - gy0) / S.GTILE) * S.GTILE)
    home = unary_union([S.element_polygon(ways[w]) for w in S.HOME_WAYS])
    cover = unary_union([Polygon(S.home_rect(*r)) for r in S.HOME_COVER_ST] + [home.buffer(1.0)])
    zone = unary_union([home.buffer(3), cover.buffer(2), S.element_polygon(ways[337071837])])
    T = S.Terrain(tb, zone)

    cs = np.array(mp.exterior.coords)
    c = mp.centroid
    z0 = float(T.h(cs[:, 0], cs[:, 1]).min())

    # части ТРЦ: все building:part, лежащие в его контуре (кроме ядер башен — они отдельно)
    parts = []
    for e in els:
        t = e.get('tags', {})
        if e['type'] != 'way' or 'building:part' not in t or e['id'] in CORES.values():
            continue
        p = S.element_polygon(e)
        if p is None or p.is_empty or (not mp.buffer(0.5).contains(p.representative_point())
                                        and e['id'] not in EXTRA_PARTS):
            continue
        parts.append({'osm': 'way/%d' % e['id'], 'tags': t, 'area': round(p.area, 1), 'footprint': ring(p)})
    parts.sort(key=lambda q: -q['area'])

    towers = {}
    for k, d in TOWERS.items():
        e = by[d['building']]
        p = S.element_polygon(e)
        q = np.array(p.exterior.coords)
        towers[k] = {'osm': '%s/%d' % d['building'], 'tags': e.get('tags', {}), 'footprint': ring(p),
                     'center': [round(float(p.centroid.x), 3), round(float(p.centroid.y), 3)],
                     'radius_eq': round(math.sqrt(p.area / math.pi), 3),
                     'radius_max': round(float(np.max(np.hypot(q[:, 0] - p.centroid.x, q[:, 1] - p.centroid.y))), 3),
                     'parts': [{'osm': '%s/%d' % pk, 'tags': by[pk].get('tags', {}),
                                'footprint': ring(S.element_polygon(by[pk]))} for pk in d.get('parts', [])],
                     'core': {'osm': 'way/%d' % CORES[k], 'tags': ways[CORES[k]].get('tags', {}),
                              'footprint': ring(S.element_polygon(ways[CORES[k]]))}}

    allp = unary_union([mp] + [S.element_polygon(by[d['building']]) for d in TOWERS.values()])
    step = 2.0
    x0_, y0_, x1_, y1_ = allp.bounds
    xs = np.arange(math.floor(x0_ / step) * step - 50, x1_ + 50.01, step)
    ys = np.arange(math.floor(y0_ / step) * step - 50, y1_ + 50.01, step)
    X, Y = np.meshgrid(xs, ys)

    roads = {}
    for e in els:
        t = e.get('tags', {})
        if e['type'] == 'way' and (t.get('highway') or t.get('barrier')):
            co = S.way_coords(e)
            if len(co) >= 2 and LineString(co).distance(allp) < 60:
                roads['way/%d' % e['id']] = {'highway': t.get('highway'), 'barrier': t.get('barrier'),
                                             'name': t.get('name'),
                                             'pts': [[round(x, 2), round(y, 2)] for x, y in co]}
    ents, shops = [], []
    for e in els:
        t = e.get('tags', {})
        if e['type'] != 'node':
            continue
        x, y = S.P(e)
        if 'entrance' in t or t.get('amenity') == 'parking_entrance':
            if allp.exterior.distance(Point(x, y)) < 3.0 if allp.geom_type == 'Polygon' else \
                    allp.boundary.distance(Point(x, y)) < 3.0:
                ents.append({'osm': 'node/%d' % e['id'], 'tags': t, 'xy': [round(x, 2), round(y, 2)]})
        elif (t.get('shop') or t.get('amenity')) and t.get('name') and mp.contains(Point(x, y)):
            shops.append({'osm': 'node/%d' % e['id'], 'name': t['name'], 'level': t.get('level'),
                          'xy': [round(x, 2), round(y, 2)]})
    out = {
        'note': 'вырезка из карты (extract_site.py): контуры OSM в локальных метрах сцены (x восток, y север), '
                'рельеф сцены — метры от e0; origin — точка, в которую карта ставит начало координат модели',
        'osm': '%s/%d' % MAIN,
        'tags': by[MAIN].get('tags', {}),
        'origin': {'x': round(c.x, 3), 'y': round(c.y, 3), 'z': round(z0, 3)},
        'footprint': ring(mp),
        'parts': parts,
        'towers': towers,
        'entrances': ents,
        'shops': shops,
        'roads': roads,
        'terrain': {'x0': float(xs[0]), 'y0': float(ys[0]), 'step': step, 'h': np.round(T.h(X, Y), 3).tolist()},
    }
    dst = os.path.join(HERE, 'site.json')
    json.dump(out, open(dst, 'w', encoding='utf-8'), ensure_ascii=False)
    hz = T.h(cs[:, 0], cs[:, 1])
    print('site.json: origin (%.2f, %.2f), z0 %.2f; рельеф под контуром ТРЦ %.2f..%.2f; частей %d; проездов/оград %d; '
          'входов %d; магазинов %d' % (c.x, c.y, z0, hz.min(), hz.max(), len(parts), len(roads), len(ents), len(shops)))
    for k, d in towers.items():
        q = np.array(d['footprint'])
        h = T.h(q[:, 0], q[:, 1])
        print('  башня %s: центр (%.1f, %.1f) от origin, R экв. %.2f / макс. %.2f, рельеф %.2f..%.2f' % (
            k, d['center'][0] - c.x, d['center'][1] - c.y, d['radius_eq'], d['radius_max'], h.min() - z0, h.max() - z0))
    for p in parts:
        print('  %s  %6.0f м²  %s' % (p['osm'], p['area'], {k: v for k, v in p['tags'].items() if k != 'building:part'}))


if __name__ == '__main__':
    main()
