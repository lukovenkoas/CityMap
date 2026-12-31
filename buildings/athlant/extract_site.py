"""Вырезка участка карты под модель ЖК «Атлант» (вул. Володимира Антоновича, 36): контуры OSM пяти смыкающихся
корпусов (36-К, 36-Д, 36-Б, 36-А, 36-М), контур территории ЖК, соседние улицы и рельеф сцены.

Запуск (из корня проекта или отсюда):  python buildings/athlant/extract_site.py  ->  buildings/athlant/site.json
Нужен только при изменении выгрузки OSM или рельефа: генератор модели build_athlant.py читает лишь site.json.

Координаты — локальные метры сцены (x восток, y север), высоты — метры от отметки e0 сцены.
origin — центр контура корпуса 36-Д (way/1479977683, главный объект на карте) и минимальная отметка рельефа под
его вершинами: ровно так карта (tools/build_scene.py, MODEL_LANDMARKS) ставит модель.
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

# корпуса ЖК: ключ — буква адреса (вул. Володимира Антоновича, 36-…)
IDS = {'D': 1479977683, 'K': 1221531503, 'B': 1479977682, 'A': 1479977681, 'M': 1479977680}
MAIN = 'D'
TERRITORY = 1158837768     # landuse=residential name=«ЖК Атлант»


def main():
    els = S.load_osm()['elements']
    ways = {e['id']: e for e in els if e['type'] == 'way'}
    polys = {k: orient(S.element_polygon(ways[i]), 1.0) for k, i in IDS.items()}
    terr = orient(S.element_polygon(ways[TERRITORY]), 1.0)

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

    mp = polys[MAIN]
    cs = np.array(mp.exterior.coords)
    c = mp.centroid
    z0 = float(T.h(cs[:, 0], cs[:, 1]).min())
    allp = unary_union(list(polys.values()))
    step = 2.0
    x0_, y0_, x1_, y1_ = allp.bounds
    xs = np.arange(math.floor(x0_ / step) * step - 40, x1_ + 40.01, step)
    ys = np.arange(math.floor(y0_ / step) * step - 40, y1_ + 40.01, step)
    X, Y = np.meshgrid(xs, ys)

    # улицы рядом (для README и проверки, с какой стороны «улица», а с какой — двор)
    roads = {}
    for e in els:
        t = e.get('tags', {})
        if e['type'] == 'way' and t.get('highway'):
            co = S.way_coords(e)
            if len(co) >= 2 and LineString(co).distance(allp) < 30:
                roads['way/%d' % e['id']] = {'highway': t['highway'], 'name': t.get('name'),
                                             'pts': [[round(x, 2), round(y, 2)] for x, y in co]}
    out = {
        'note': 'вырезка из карты (extract_site.py): контуры OSM в локальных метрах сцены (x восток, y север), '
                'рельеф сцены — метры от e0; origin — точка, в которую карта ставит начало координат модели',
        'osm': {k: 'way/%d' % i for k, i in IDS.items()},
        'addr': {k: ways[i]['tags'].get('addr:housenumber') for k, i in IDS.items()},
        'territory_osm': 'way/%d' % TERRITORY,
        'origin': {'x': round(c.x, 3), 'y': round(c.y, 3), 'z': round(z0, 3)},
        'footprints': {k: [[round(x, 3), round(y, 3)] for x, y in p.exterior.coords] for k, p in polys.items()},
        'territory': [[round(x, 3), round(y, 3)] for x, y in terr.exterior.coords],
        'roads': roads,
        'terrain': {'x0': float(xs[0]), 'y0': float(ys[0]), 'step': step, 'h': np.round(T.h(X, Y), 3).tolist()},
    }
    dst = os.path.join(HERE, 'site.json')
    json.dump(out, open(dst, 'w', encoding='utf-8'), ensure_ascii=False)
    ca = np.vstack([np.array(p.exterior.coords) for p in polys.values()])
    hz = T.h(ca[:, 0], ca[:, 1])
    print('site.json: origin (%.2f, %.2f), z0 %.2f; рельеф под корпусами %.2f..%.2f; улиц %d' % (
        c.x, c.y, z0, hz.min(), hz.max(), len(roads)))


if __name__ == '__main__':
    main()
