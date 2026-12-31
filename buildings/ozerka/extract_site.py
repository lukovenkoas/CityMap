"""Вырезка участка карты под модель рынка «Озерка»: контур территории рынка (OSM), контуры зданий внутри него,
части главного корпуса (building:part) и рельеф сцены.

Запуск (из корня проекта или отсюда):  python buildings/ozerka/extract_site.py  ->  buildings/ozerka/site.json
Нужен только при изменении выгрузки OSM или рельефа: генератор модели build_ozerka.py читает лишь site.json.

Координаты — локальные метры сцены (x восток, y север), высоты — метры от отметки e0 сцены.
origin — центр контура главного корпуса (way/207172085) и минимальная отметка рельефа под его вершинами:
ровно так карта (tools/build_scene.py, MODEL_LANDMARKS) ставит модель, поэтому начало координат модели совпадает с ним.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'tools'))

import numpy as np                                   # noqa: E402
import shapely                                       # noqa: E402
from shapely.geometry import Polygon, shape          # noqa: E402
from shapely.geometry.polygon import orient          # noqa: E402
from shapely.ops import unary_union                  # noqa: E402

import build_scene as S                              # noqa: E402

MARKET = 61335323          # amenity=marketplace «Центральний міський ринок «Озерка»»
MAIN = 207172085           # главный корпус (ангар с полукруглой крышей и крылья)


def main():
    els = S.load_osm()['elements']
    ways = {e['id']: e for e in els if e['type'] == 'way'}
    market = orient(S.element_polygon(ways[MARKET]), 1.0)

    # здания и части зданий, которые больше чем наполовину лежат в территории рынка
    bld, parts = {}, {}
    for e in els:
        if e['type'] == 'node':
            continue
        t = e.get('tags', {})
        if 'building' not in t and 'building:part' not in t:
            continue
        pg = S.element_polygon(e)
        if pg is None or pg.geom_type != 'Polygon' or pg.intersection(market).area < 0.5 * pg.area:
            continue
        rec = {'pts': [[round(x, 3), round(y, 3)] for x, y in orient(pg, 1.0).exterior.coords],
               'tags': {k: v for k, v in t.items() if k in ('building', 'building:part', 'building:levels', 'height',
                                                             'roof:shape', 'roof:height', 'roof:colour',
                                                             'addr:housenumber')}}
        (parts if 'building:part' in t else bld)['%s/%d' % (e['type'], e['id'])] = rec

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

    mp = S.element_polygon(ways[MAIN])
    cs = np.array(mp.exterior.coords)
    c = mp.centroid
    z0 = float(T.h(cs[:, 0], cs[:, 1]).min())
    step = 2.0
    x0_, y0_, x1_, y1_ = market.bounds
    xs = np.arange(math.floor(x0_ / step) * step - 30, x1_ + 30.01, step)
    ys = np.arange(math.floor(y0_ / step) * step - 30, y1_ + 30.01, step)
    X, Y = np.meshgrid(xs, ys)
    out = {
        'note': 'вырезка из карты (extract_site.py): контуры OSM в локальных метрах сцены (x восток, y север), '
                'рельеф сцены — метры от e0; origin — точка, в которую карта ставит начало координат модели',
        'osm': {'market': 'way/%d' % MARKET, 'main': 'way/%d' % MAIN},
        'origin': {'x': round(c.x, 3), 'y': round(c.y, 3), 'z': round(z0, 3)},
        'market': [[round(x, 3), round(y, 3)] for x, y in market.exterior.coords],
        'buildings': bld,
        'parts': parts,
        'terrain': {'x0': float(xs[0]), 'y0': float(ys[0]), 'step': step, 'h': np.round(T.h(X, Y), 3).tolist()},
    }
    dst = os.path.join(HERE, 'site.json')
    json.dump(out, open(dst, 'w', encoding='utf-8'), ensure_ascii=False)
    H = np.array(out['terrain']['h'])
    print('site.json: origin (%.2f, %.2f), z0 %.2f; зданий %d, частей %d; рельеф %.1f..%.1f' % (
        c.x, c.y, z0, len(bld), len(parts), H.min(), H.max()))


if __name__ == '__main__':
    main()
