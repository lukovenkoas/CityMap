"""Вырезка участка карты под модель «Арена-Тауер» (вул. Костомарівська, 4) и стадиона «Дніпро-Арена»:
контур башни OSM, контуры стадиона (внешнее кольцо relation/9080596, кровля relation/18271473 и её стеклянная полоса у проёма
relation/18271474),
западный корпус трибуны, низкий корпус у северной трибуны, поле, проезды рядом и рельеф.

Запуск (из корня проекта или отсюда):  python buildings/arena/extract_site.py  ->  buildings/arena/site.json
Нужен только при изменении выгрузки OSM или рельефа: генератор build_arena.py читает лишь site.json.

Координаты — локальные метры сцены (x восток, y север), высоты — метры от отметки e0 сцены.
origin — центр контура башни (way/90224171) и минимальная отметка рельефа под его вершинами: ровно так
карта (tools/build_scene.py, MODEL_LANDMARKS) ставит модель. Стадион — части той же модели.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'tools'))

import numpy as np                                   # noqa: E402
import shapely                                       # noqa: E402
from shapely.geometry import LineString, Polygon, shape  # noqa: E402
from shapely.geometry.polygon import orient          # noqa: E402
from shapely.ops import unary_union                  # noqa: E402

import build_scene as S                              # noqa: E402

TOWER = 90224171           # building=office, building:levels=24, height=86, name=Арена-Тауер
STADIUM = 9080596          # relation building=stadium: outer way/79863232, inner = край кровли way/1332572866
ROOF = 18271473            # relation building=roof: outer way/1332572866, inner way/1332594889
ROOF_GLASS = 18271474      # relation building=roof, roof:material=glass: outer way/1332594889, inner way/1332572868
WAYS = {
    'ring_outer': 79863232,     # внешний контур стадиона (линия опор)
    'roof_outer': 1332572866,   # внешний край кровли
    'roof_inner': 1332594889,   # граница непрозрачной кровли и стеклянной полосы
    'roof_glass': 1332572868,   # край проёма над полем (внутренний край стеклянной полосы)
}
PARTS = {
    'west': 1332602769,         # building=yes, building:levels=3 — корпус западной (главной) трибуны
    'west_part': 1332602770,    # building:part, building:levels=4 — тот же корпус
    'north': 1332628949,        # building=yes, building:levels=1 — низкий корпус у северной трибуны
}
PITCH = 1332602004         # leisure=pitch, sport=soccer, surface=grass


def main():
    els = S.load_osm()['elements']
    ways = {e['id']: e for e in els if e['type'] == 'way'}
    rels = {e['id']: e for e in els if e['type'] == 'relation'}
    tp = orient(S.element_polygon(ways[TOWER]), 1.0)
    rings = {k: S.way_coords(ways[i]) for k, i in WAYS.items()}
    parts = {k: orient(S.element_polygon(ways[i]), 1.0) for k, i in PARTS.items()}
    pitch = orient(S.element_polygon(ways[PITCH]), 1.0)
    allp = unary_union([tp, Polygon(rings['ring_outer'])] + list(parts.values()))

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

    cs = np.array(tp.exterior.coords)
    c = tp.centroid
    z0 = float(T.h(cs[:, 0], cs[:, 1]).min())
    step = 2.0
    x0_, y0_, x1_, y1_ = allp.bounds
    xs = np.arange(math.floor(x0_ / step) * step - 40, x1_ + 40.01, step)
    ys = np.arange(math.floor(y0_ / step) * step - 40, y1_ + 40.01, step)
    X, Y = np.meshgrid(xs, ys)

    roads = {}
    for e in els:
        t = e.get('tags', {})
        if e['type'] != 'way' or not t.get('highway'):
            continue
        co = S.way_coords(e)
        if len(co) < 2 or LineString(co).distance(allp) > 35:
            continue
        roads['way/%d' % e['id']] = {'highway': t['highway'], 'name': t.get('name'),
                                     'pts': [[round(x, 2), round(y, 2)] for x, y in co]}

    def r3(co):
        return [[round(x, 3), round(y, 3)] for x, y in co]
    out = {
        'note': 'вырезка из карты (extract_site.py): контуры OSM в локальных метрах сцены (x восток, y север), '
                'рельеф сцены — метры от e0; origin — точка, в которую карта ставит начало координат модели',
        'osm': 'way/%d' % TOWER,
        'tags': ways[TOWER].get('tags', {}),
        'origin': {'x': round(c.x, 3), 'y': round(c.y, 3), 'z': round(z0, 3)},
        'footprint': r3(tp.exterior.coords),
        'stadium_osm': {'stadium': 'relation/%d' % STADIUM, 'roof': 'relation/%d' % ROOF,
                        'roof_glass': 'relation/%d' % ROOF_GLASS,
                        **{k: 'way/%d' % i for k, i in WAYS.items()}},
        'stadium_tags': rels[STADIUM].get('tags', {}),
        'roof_tags': rels[ROOF].get('tags', {}),
        'roof_glass_tags': rels[ROOF_GLASS].get('tags', {}),
        'rings': {k: r3(co) for k, co in rings.items()},
        'parts_osm': {k: 'way/%d' % i for k, i in PARTS.items()},
        'parts_tags': {k: ways[i].get('tags', {}) for k, i in PARTS.items()},
        'parts': {k: r3(p.exterior.coords) for k, p in parts.items()},
        'pitch_osm': 'way/%d' % PITCH,
        'pitch': r3(pitch.exterior.coords),
        'roads': roads,
        'terrain': {'x0': float(xs[0]), 'y0': float(ys[0]), 'step': step, 'h': np.round(T.h(X, Y), 3).tolist()},
    }
    dst = os.path.join(HERE, 'site.json')
    json.dump(out, open(dst, 'w', encoding='utf-8'), ensure_ascii=False)
    hz = T.h(cs[:, 0], cs[:, 1])
    print('site.json: origin (%.2f, %.2f), z0 %.2f; рельеф под башней %.2f..%.2f; проездов %d; сетка %d x %d' % (
        c.x, c.y, z0, hz.min(), hz.max(), len(roads), len(xs), len(ys)))
    for k, co in rings.items():
        q = np.array(co)
        h = T.h(q[:, 0], q[:, 1])
        print('  %s: %d точек, рельеф %.2f..%.2f' % (k, len(q), h.min(), h.max()))
    for k, p in list(parts.items()) + [('pitch', pitch)]:
        q = np.array(p.exterior.coords)
        h = T.h(q[:, 0], q[:, 1])
        print('  %s: площадь %.0f м², рельеф %.2f..%.2f' % (k, p.area, h.min(), h.max()))
    for k, r in roads.items():
        print('  %s %s %s' % (k, r['highway'], r['name'] or ''))


if __name__ == '__main__':
    main()
