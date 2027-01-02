"""Вырезка участка карты под модель комплекса «Амстердам» (Дніпро, у парка Шевченко):
Г-образный корпус «Амстердам» (way/151360605, главный), второй ряд «Амстердам 2» (way/228895352),
офисный подиум вдоль набережной (way/151360601, Січеславська Набережна, 53), соседние дома, проезды,
ограждения и рельеф.

Запуск (из корня проекта или отсюда):  python buildings/amsterdam/extract_site.py  ->  site.json
Нужен только при изменении выгрузки OSM или рельефа: генератор build_amsterdam.py читает лишь site.json.

Координаты — локальные метры сцены (x восток, y север), высоты — метры от отметки e0 сцены.
origin — центр контура way/151360605 и минимальная отметка рельефа под его вершинами: ровно так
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

MAIN = 151360605           # building=terrace, building:levels=4, name Амстердам, addr:housenumber 15
PARTS = {'A2': 228895352,  # building=terrace, building:levels=3, name Амстердам 2, addr:housenumber 13
         'POD': 151360601}  # building=yes, building:levels=2, Січеславська Набережна, 53
NEAR = 60                  # соседи, улицы и ограждения в пределах, м (от любого из трёх контуров)
PAD = 70                   # поле рельефа вокруг охвата трёх контуров, м


def main():
    els = S.load_osm()['elements']
    ways = {e['id']: e for e in els if e['type'] == 'way'}
    mp = orient(S.element_polygon(ways[MAIN]), 1.0)
    pp = {k: orient(S.element_polygon(ways[w]), 1.0) for k, w in PARTS.items()}
    allp = unary_union([mp] + list(pp.values()))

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
    x0_, y0_, x1_, y1_ = allp.bounds
    xs = np.arange(math.floor((x0_ - PAD) / step) * step, x1_ + PAD + 0.01, step)
    ys = np.arange(math.floor((y0_ - PAD) / step) * step, y1_ + PAD + 0.01, step)
    X, Y = np.meshgrid(xs, ys)

    skip = {MAIN} | set(PARTS.values())
    roads, barriers, near, areas = {}, {}, {}, {}
    for e in els:
        t = e.get('tags', {})
        if e['type'] != 'way' or e['id'] in skip:
            continue
        if t.get('building') or t.get('leisure') or t.get('amenity') in ('parking', 'fountain'):
            try:
                pg = S.element_polygon(e)
            except Exception:
                continue
            if pg is None or pg.is_empty or pg.distance(allp) > NEAR:
                continue
            rec = {'tags': {k: v for k, v in t.items() if k.startswith(('building', 'addr:', 'name', 'leisure',
                                                                          'sport', 'amenity', 'parking'))},
                   'pts': [[round(x, 2), round(y, 2)] for x, y in orient(pg, 1.0).exterior.coords]}
            (near if t.get('building') else areas)['way/%d' % e['id']] = rec
            continue
        if not (t.get('highway') or t.get('barrier')):
            continue
        co = S.way_coords(e)
        if len(co) < 2 or LineString(co).distance(allp) > NEAR:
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
        'parts': {k: {'osm': 'way/%d' % PARTS[k], 'tags': ways[PARTS[k]].get('tags', {}),
                      'pts': [[round(x, 3), round(y, 3)] for x, y in q.exterior.coords]} for k, q in pp.items()},
        'near': near,
        'areas': areas,
        'roads': roads,
        'barriers': barriers,
        'terrain': {'x0': float(xs[0]), 'y0': float(ys[0]), 'step': step, 'h': np.round(T.h(X, Y), 3).tolist()},
    }
    dst = os.path.join(HERE, 'site.json')
    json.dump(out, open(dst, 'w', encoding='utf-8'), ensure_ascii=False)
    print('site.json: origin (%.2f, %.2f), z0 %.2f; поле рельефа %d × %d; улиц %d, ограждений %d, домов %d, площадок %d' % (
        c.x, c.y, z0, len(xs), len(ys), len(roads), len(barriers), len(near), len(areas)))
    for nm, q in [('MAIN', mp)] + list(pp.items()):
        qc = np.array(q.exterior.coords)
        hz = T.h(qc[:, 0], qc[:, 1])
        print('%s: рельеф под контуром %.2f..%.2f (от z0: %.2f..%.2f)' % (nm, hz.min(), hz.max(), hz.min() - z0, hz.max() - z0))
        for i in range(len(qc) - 1):
            a, b = qc[i] - [c.x, c.y], qc[i + 1] - [c.x, c.y]
            d = b - a
            print('  %d: (%.1f, %.1f) -> (%.1f, %.1f), %.1f м, нормаль %.0f°, рельеф %.2f' % (
                i, a[0], a[1], b[0], b[1], math.hypot(*d), math.degrees(math.atan2(d[1], -d[0])) % 360, hz[i] - z0))
    for k, r in list(near.items()) + list(areas.items()):
        q = Polygon(r['pts'])
        print('  %s %s: центр (%.0f, %.0f), %.0f м²' % (k, r['tags'], q.centroid.x - c.x, q.centroid.y - c.y, q.area))
    for k, r in list(roads.items()) + list(barriers.items()):
        print('  %s %s %s: %s' % (k, r.get('highway') or r.get('barrier'), r['name'] or '',
                                  ' '.join('(%.0f,%.0f)' % (p[0] - c.x, p[1] - c.y) for p in r['pts'])))


if __name__ == '__main__':
    main()
