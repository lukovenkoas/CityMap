"""Вырезка участка карты под модель комплекса «Менора» (вул. Шолом-Алейхема, 4): контур центра OSM, его семь
башен (building:part с высотами) и стеклянные «короны» на них, синагога «Золота Роза» с портиком и колоннами,
белые пристройки во дворе, соседние проезды и рельеф сцены.

Запуск (из корня проекта или отсюда):  python buildings/menorah/extract_site.py  ->  buildings/menorah/site.json
Нужен только при изменении выгрузки OSM или рельефа: генератор модели build_menorah.py читает лишь site.json.

Координаты — локальные метры сцены (x восток, y север), высоты — метры от отметки e0 сцены.
origin — центр контура центра «Менора» (relation/3206479) и минимальная отметка рельефа под его вершинами: ровно
так карта (tools/build_scene.py, MODEL_LANDMARKS) ставит модель.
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

MAIN = ('relation', 3206479)        # building=office name=Центр «Менора»
TOWERS = [3206486, 3206481, 3206482, 3206485, 3206480, 3206483, 3206484]   # building:part (relation), с ЮЗ по С
CROWNS = [237950927, 237950932, 237950928, 237950929, 237950931, 237950933, 237950930]  # стеклянные «короны»
NEIGHBOURS = {                       # соседние здания OSM, входящие в модель комплекса
    'synagogue': 83052069,           # синагога «Золота Роза», height=10, roof gambrel
    'portico': 1209178619,           # фронтон портика: min_height=8, height=10
    'wing_n': 1209178624,            # северное крыло у улицы, height=8
    'annex_e': 83052074,             # белая пристройка к востоку от синагоги, height=8
    'annex_s': 313806026,            # пристройка между синагогой и южным крылом башен, height=8
}
COLUMNS = [1209178620, 1209178621, 1209178622, 1209178623]   # колонны портика (контуры ~1.2 м)


def ring(p):
    return [[round(x, 3), round(y, 3)] for x, y in orient(p, 1.0).exterior.coords]


def main():
    els = S.load_osm()['elements']
    by = {(e['type'], e['id']): e for e in els}
    mp = orient(S.element_polygon(by[MAIN]), 1.0)

    # рельеф — тем же классом и в тех же границах, что и при сборке карты
    g = shape(json.load(open(S.path('boundary', 'load_area.geojson'), encoding='utf-8'))['features'][0]['geometry'])
    load = shapely.transform(g, lambda xy: np.column_stack(S.to_local(xy[:, 1], xy[:, 0])))
    bx0, by0, bx1, by1 = load.bounds
    gx0, gy0 = math.floor((bx0 - 2) / S.GRID) * S.GRID, math.floor((by0 - 2) / S.GRID) * S.GRID
    tb = (gx0, gy0, gx0 + math.ceil((bx1 + 2 - gx0) / S.GTILE) * S.GTILE,
          gy0 + math.ceil((by1 + 2 - gy0) / S.GTILE) * S.GTILE)
    ways = {e['id']: e for e in els if e['type'] == 'way'}
    home = unary_union([S.element_polygon(ways[w]) for w in S.HOME_WAYS])
    cover = unary_union([Polygon(S.home_rect(*r)) for r in S.HOME_COVER_ST] + [home.buffer(1.0)])
    zone = unary_union([home.buffer(3), cover.buffer(2), S.element_polygon(ways[337071837])])
    T = S.Terrain(tb, zone)

    cs = np.array(mp.exterior.coords)
    c = mp.centroid
    z0 = float(T.h(cs[:, 0], cs[:, 1]).min())
    step = 2.0
    allp = unary_union([mp] + [S.element_polygon(ways[i]) for i in NEIGHBOURS.values()])
    x0_, y0_, x1_, y1_ = allp.bounds
    xs = np.arange(math.floor(x0_ / step) * step - 50, x1_ + 50.01, step)
    ys = np.arange(math.floor(y0_ / step) * step - 50, y1_ + 50.01, step)
    X, Y = np.meshgrid(xs, ys)

    towers = []
    for rid, wid in zip(TOWERS, CROWNS):
        t = by[('relation', rid)].get('tags', {})
        ct = ways[wid].get('tags', {})
        towers.append({'osm': 'relation/%d' % rid, 'tags': t, 'height': float(t['height']),
                       'footprint': ring(S.element_polygon(by[('relation', rid)])),
                       'crown_osm': 'way/%d' % wid, 'crown_tags': ct,
                       'crown': ring(S.element_polygon(ways[wid]))})
    roads = {}
    for e in els:
        t = e.get('tags', {})
        if e['type'] == 'way' and (t.get('highway') or t.get('barrier')):
            co = S.way_coords(e)
            if len(co) >= 2 and LineString(co).distance(allp) < 60:
                roads['way/%d' % e['id']] = {'highway': t.get('highway'), 'barrier': t.get('barrier'),
                                             'name': t.get('name'),
                                             'pts': [[round(x, 2), round(y, 2)] for x, y in co]}
    ents = []
    for e in els:
        t = e.get('tags', {})
        if e['type'] == 'node' and 'entrance' in t:
            x, y = S.P(e)
            if mp.exterior.distance(shapely.Point(x, y)) < 1.5:
                ents.append({'osm': 'node/%d' % e['id'], 'entrance': t['entrance'], 'xy': [round(x, 2), round(y, 2)]})
    out = {
        'note': 'вырезка из карты (extract_site.py): контуры OSM в локальных метрах сцены (x восток, y север), '
                'рельеф сцены — метры от e0; origin — точка, в которую карта ставит начало координат модели',
        'osm': '%s/%d' % MAIN,
        'tags': by[MAIN].get('tags', {}),
        'origin': {'x': round(c.x, 3), 'y': round(c.y, 3), 'z': round(z0, 3)},
        'footprint': ring(mp),
        'towers': towers,
        'neighbours': {k: {'osm': 'way/%d' % i, 'tags': ways[i].get('tags', {}),
                           'footprint': ring(S.element_polygon(ways[i]))} for k, i in NEIGHBOURS.items()},
        'columns': [{'osm': 'way/%d' % i, 'tags': ways[i].get('tags', {}),
                     'center': [round(S.element_polygon(ways[i]).centroid.x, 3),
                                round(S.element_polygon(ways[i]).centroid.y, 3)],
                     'diameter': round(2 * math.sqrt(S.element_polygon(ways[i]).area / math.pi), 2)}
                    for i in COLUMNS],
        'entrances': ents,
        'roads': roads,
        'terrain': {'x0': float(xs[0]), 'y0': float(ys[0]), 'step': step, 'h': np.round(T.h(X, Y), 3).tolist()},
    }
    dst = os.path.join(HERE, 'site.json')
    json.dump(out, open(dst, 'w', encoding='utf-8'), ensure_ascii=False)
    hz = T.h(cs[:, 0], cs[:, 1])
    print('site.json: origin (%.2f, %.2f), z0 %.2f; рельеф под контуром %.2f..%.2f; проездов/оград %d; входов %d' % (
        c.x, c.y, z0, hz.min(), hz.max(), len(roads), len(ents)))
    for k, i in NEIGHBOURS.items():
        q = np.array(S.element_polygon(ways[i]).exterior.coords)
        h = T.h(q[:, 0], q[:, 1])
        print('  %s: рельеф %.2f..%.2f' % (k, h.min() - z0, h.max() - z0))


if __name__ == '__main__':
    main()
