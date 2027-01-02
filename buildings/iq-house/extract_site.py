"""Вырезка участка карты под модель ЖК «iQ-House» (вул. Володимира Моссаковського, 7):
Г-образный контур OSM, соседние дома (в т. ч. дом 5 того же комплекса) (для ориентации по фото), проезды, ограждения и рельеф.

Запуск (из корня проекта или отсюда):  python buildings/iq-house/extract_site.py  ->  site.json
Нужен только при изменении выгрузки OSM или рельефа: генератор build_iq_house.py читает лишь site.json.

Координаты — локальные метры сцены (x восток, y север), высоты — метры от отметки e0 сцены.
origin — центр контура way/1221527240 и минимальная отметка рельефа под его вершинами: ровно так
карта (tools/build_scene.py, MODEL_LANDMARKS) ставит модель.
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

MAIN = 1221527240          # building=apartments, building:levels=20, name ЖК iQ-House, вул. Моссаковського, 7
NEAR = 70                  # соседи, улицы и ограждения в пределах, м


def main():
    els = S.load_osm()['elements']
    ways = {e['id']: e for e in els if e['type'] == 'way'}
    mp = orient(S.element_polygon(ways[MAIN]), 1.0)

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
    step = 2.0
    x0_, y0_, x1_, y1_ = mp.bounds
    xs = np.arange(math.floor(x0_ / step) * step - 50, x1_ + 50.01, step)
    ys = np.arange(math.floor(y0_ / step) * step - 50, y1_ + 50.01, step)
    X, Y = np.meshgrid(xs, ys)

    roads, barriers, near = {}, {}, {}
    for e in els:
        t = e.get('tags', {})
        if e['type'] != 'way' or e['id'] == MAIN:
            continue
        if t.get('building'):
            try:
                pg = S.element_polygon(e)
            except Exception:
                continue
            if pg is None or pg.is_empty or pg.distance(mp) > NEAR:
                continue
            near['way/%d' % e['id']] = {
                'tags': {k: v for k, v in t.items() if k.startswith(('building', 'addr:', 'name'))},
                'pts': [[round(x, 2), round(y, 2)] for x, y in orient(pg, 1.0).exterior.coords]}
            continue
        if not (t.get('highway') or t.get('barrier')):
            continue
        co = S.way_coords(e)
        if len(co) < 2 or LineString(co).distance(mp) > NEAR:
            continue
        rec = {'name': t.get('name'), 'pts': [[round(x, 2), round(y, 2)] for x, y in co]}
        if t.get('highway'):
            rec['highway'] = t['highway']
            roads['way/%d' % e['id']] = rec
        else:
            rec['barrier'] = t['barrier']
            barriers['way/%d' % e['id']] = rec
    out = {
        'note': 'вырезка из карты (extract_site.py): контуры OSM в локальных метрах сцены (x восток, y север), '
                'рельеф сцены — метры от e0; origin — точка, в которую карта ставит начало координат модели',
        'osm': 'way/%d' % MAIN,
        'tags': ways[MAIN].get('tags', {}),
        'origin': {'x': round(c.x, 3), 'y': round(c.y, 3), 'z': round(z0, 3)},
        'footprint': [[round(x, 3), round(y, 3)] for x, y in mp.exterior.coords],
        'near': near,
        'roads': roads,
        'barriers': barriers,
        'terrain': {'x0': float(xs[0]), 'y0': float(ys[0]), 'step': step, 'h': np.round(T.h(X, Y), 3).tolist()},
    }
    dst = os.path.join(HERE, 'site.json')
    json.dump(out, open(dst, 'w', encoding='utf-8'), ensure_ascii=False)
    hz = T.h(cs[:, 0], cs[:, 1])
    print('site.json: origin (%.2f, %.2f), z0 %.2f; рельеф под контуром %.2f..%.2f; улиц %d, ограждений %d, домов %d' % (
        c.x, c.y, z0, hz.min(), hz.max(), len(roads), len(barriers), len(near)))
    for i in range(len(cs) - 1):
        a, b = cs[i], cs[i + 1]
        d = b - a
        print('  сторона %d: (%.1f, %.1f) -> (%.1f, %.1f), %.1f м, азимут нормали %.0f°' % (
            i, a[0], a[1], b[0], b[1], math.hypot(*d), math.degrees(math.atan2(d[1], -d[0])) % 360))
    for k, r in near.items():
        q = Polygon(r['pts'])
        print('  %s %s: центр (%.0f, %.0f), %.0f м²' % (k, r['tags'], q.centroid.x, q.centroid.y, q.area))
    for k, r in list(roads.items()) + list(barriers.items()):
        print('  %s %s %s: %s' % (k, r.get('highway') or r.get('barrier'), r['name'] or '',
                                  ' '.join('(%.0f,%.0f)' % tuple(p) for p in r['pts'])))


if __name__ == '__main__':
    main()
