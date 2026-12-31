"""Вырезка участка карты под модель колеса обозрения парка Глобы: точка колеса
node/2403137493 (origin модели и регистрация ориентира на карте: внутри парка у границы,
на гребне холма), контур круглой ротонды way/1176471503 (отдельный объект у склона, узел
Rotunda модели) и рельеф сцены вокруг, с холмом колеса (Terrain.raise_wheel_hill — та же
логика в tools/build_scene.py).

Запуск (из корня проекта или отсюда):  python buildings/wheel/extract_site.py  ->  buildings/wheel/site.json
Нужен только при изменении выгрузки OSM или рельефа: генератор build_wheel.py читает лишь site.json.

Координаты — локальные метры сцены (x восток, y север), высоты — метры от отметки e0 сцены.
origin — точка node/2403137493 и отметка рельефа под ней после подъёма холма: ровно так карта
(tools/build_scene.py, MODEL_LANDMARKS offset от центра контура) ставит модель.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'tools'))

import numpy as np  # noqa: E402
import shapely  # noqa: E402
from shapely.geometry import Polygon, shape  # noqa: E402
from shapely.geometry.polygon import orient  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

import build_scene as S  # noqa: E402

MAIN = 1176471503        # building=yes, круглое пятно у основания колеса (место по пользователю)
WHEEL_NODE = 2403137493  # tourism=attraction big_wheel «Оглядове колесо» в OSM


def main():
    els = S.load_osm()['elements']
    ways = {e['id']: e for e in els if e['type'] == 'way'}
    nodes = {e['id']: e for e in els if e['type'] == 'node'}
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
    nd = nodes.get(WHEEL_NODE)
    node_xy = S.to_local(nd['lat'], nd['lon']) if nd else None
    c = mp.centroid
    ox, oy = (float(node_xy[0]), float(node_xy[1])) if node_xy else (c.x, c.y)
    T.raise_wheel_hill(ox, oy)   # холм колеса: тот же вызов, что и в сборке сцены

    cs = np.array(mp.exterior.coords)
    z0 = float(T.h(ox, oy))
    step = 2.0
    xs = np.arange(math.floor((ox - 60) / step) * step, ox + 60.01, step)
    ys = np.arange(math.floor((oy - 60) / step) * step, oy + 60.01, step)
    X, Y = np.meshgrid(xs, ys)

    out = {
        'note': 'вырезка из карты (extract_site.py): контур OSM в локальных метрах сцены (x восток, y север), '
                'рельеф сцены — метры от e0, с холмом колеса (raise_wheel_hill); origin — точка, '
                'в которую карта ставит начало координат модели',
        'osm': 'way/%d' % MAIN,
        'tags': ways[MAIN].get('tags', {}),
        'wheel_node_osm': 'node/%d' % WHEEL_NODE,
        'wheel_node_xy': [round(node_xy[0], 2), round(node_xy[1], 2)] if node_xy else None,
        'rotunda_osm': 'way/%d' % MAIN,
        'rotunda_centre_xy': [round(c.x, 3), round(c.y, 3)],
        'origin': {'x': round(ox, 3), 'y': round(oy, 3), 'z': round(z0, 3)},
        'footprint': [[round(x, 3), round(y, 3)] for x, y in mp.exterior.coords],
        'terrain': {'x0': float(xs[0]), 'y0': float(ys[0]), 'step': step, 'h': np.round(T.h(X, Y), 3).tolist()},
    }
    dst = os.path.join(HERE, 'site.json')
    json.dump(out, open(dst, 'w', encoding='utf-8'), ensure_ascii=False)
    hz = T.h(cs[:, 0], cs[:, 1])
    print('site.json: origin (узел колеса) (%.2f, %.2f), z0 %.2f; рельеф под контуром %.2f..%.2f' % (
        ox, oy, z0, hz.min(), hz.max()))


if __name__ == '__main__':
    main()
