"""Вырезка участка карты под модель вокзала Дніпро-Головний (OSM way/32202196) и его окрестностей:
контур вокзала и его building:part (высоты частей), платформы, навесы над ними (covered=yes), пешеходный мост
над путями и его лестницы, спуски в тоннель, соседние дома, улицы и рельеф.

Запуск (из корня проекта или отсюда):  python buildings/railway/extract_site.py  ->  site.json
Нужен только при изменении выгрузки OSM или рельефа: генератор build_railway.py читает лишь site.json.

Координаты — локальные метры сцены (x восток, y север), высоты — метры от отметки e0 сцены.
origin — центр контура way/32202196 и минимальная отметка рельефа под его вершинами: ровно так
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
from shapely.geometry import LineString, Polygon, box, shape  # noqa: E402
from shapely.geometry.polygon import orient          # noqa: E402
from shapely.ops import unary_union                  # noqa: E402

import build_scene as S                              # noqa: E402

MAIN = 32202196            # building=train_station, name Вокзал Дніпро-Головний, addr 11
PLATFORMS = [131475982, 131475951, 131475956, 131475946]   # railway=platform (area), от вокзала к северу
BRIDGE = 64580256          # highway=footway, bridge=yes, layer=1 — пешеходный мост над путями
NEAR = 40                  # соседние дома и улицы в пределах, м от контура вокзала
PAD = 30                   # поле рельефа вокруг охвата всех объектов, м
STEP = 4.0                 # шаг поля рельефа (как сетка рельефа карты)


def pts(co, nd=2):
    return [[round(x, nd), round(y, nd)] for x, y in co]


def main():
    els = S.load_osm()['elements']
    ways = {e['id']: e for e in els if e['type'] == 'way'}
    mp = orient(S.element_polygon(ways[MAIN]), 1.0)
    c = mp.centroid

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

    # части здания (building:part внутри контура) — высоты и контуры для сверки
    parts = {}
    for e in els:
        t = e.get('tags', {})
        if e['type'] != 'way' or 'building:part' not in t:
            continue
        try:
            pg = S.element_polygon(e)
        except Exception:
            continue
        if pg is None or pg.is_empty or pg.intersection(mp).area < 0.3 * pg.area:
            continue
        parts['way/%d' % e['id']] = {'tags': t, 'pts': pts(orient(pg, 1.0).exterior.coords)}

    # платформы, навесы, мост, лестницы, спуски в тоннель
    plats = {}
    for w in PLATFORMS:
        pg = S.element_polygon(ways[w])
        plats['way/%d' % w] = {'tags': ways[w].get('tags', {}), 'pts': pts(orient(pg, 1.0).exterior.coords)}
    pa = unary_union([Polygon(p['pts']) for p in plats.values()])
    bridge = ways[BRIDGE]
    bl = LineString(S.way_coords(bridge))
    bnodes = set(bridge['nodes'])
    covered, steps, footways = {}, {}, {}
    for e in els:
        t = e.get('tags', {})
        if e['type'] != 'way' or t.get('highway') not in ('footway', 'steps', 'pedestrian') or e['id'] == BRIDGE:
            continue
        co = S.way_coords(e)
        if len(co) < 2:
            continue
        ls = LineString(co)
        rec = {'tags': t, 'pts': pts(co)}
        if t.get('covered') == 'yes' and ls.distance(pa) < 3:
            covered['way/%d' % e['id']] = rec
        elif t['highway'] == 'steps' and bnodes & set(e['nodes']):
            steps['way/%d' % e['id']] = rec
        elif ls.within(pa.buffer(1.0)) or ls.distance(mp) < NEAR:
            footways['way/%d' % e['id']] = rec

    # навесы над платформами — building=roof OSM над платформами (стеклянные своды и плоские полосы)
    roofs = {}
    for e in els:
        t = e.get('tags', {})
        if e['type'] != 'way' or t.get('building') != 'roof':
            continue
        pg = S.element_polygon(e)
        if pg is not None and not pg.is_empty and pg.intersects(pa.buffer(6)):
            roofs['way/%d' % e['id']] = {'tags': t, 'pts': pts(orient(pg, 1.0).exterior.coords)}

    # оси путей у моста: опоры моста ставятся между путями
    rails = []
    for e in els:
        t = e.get('tags', {})
        if e['type'] == 'way' and t.get('railway') in ('rail', 'light_rail', 'narrow_gauge'):
            co = S.way_coords(e)
            if len(co) >= 2 and LineString(co).distance(bl) < 25:
                rails.append(pts(LineString(co).intersection(bl.buffer(40)).coords
                                 if LineString(co).intersection(bl.buffer(40)).geom_type == 'LineString' else co))

    near, roads = {}, {}
    for e in els:
        t = e.get('tags', {})
        if e['type'] != 'way' or e['id'] == MAIN:
            continue
        if t.get('building') and 'building:part' not in t:
            try:
                pg = S.element_polygon(e)
            except Exception:
                continue
            if pg is None or pg.is_empty or pg.distance(mp) > NEAR:
                continue
            near['way/%d' % e['id']] = {'tags': {k: v for k, v in t.items() if k.startswith(('building', 'addr:', 'name',
                                                                                              'height', 'shop', 'amenity'))},
                                        'pts': pts(orient(pg, 1.0).exterior.coords)}
        elif t.get('highway') in S.VEHICLE or t.get('highway') in ('service',):
            co = S.way_coords(e)
            if len(co) >= 2 and LineString(co).distance(mp) < NEAR * 2:
                roads['way/%d' % e['id']] = {'highway': t['highway'], 'name': t.get('name'), 'pts': pts(co)}

    allg = unary_union([mp.buffer(90), pa, bl.buffer(10)])   # перед вокзалом — вся площадь
    # граница карты у участка: мост за ней не строится (по ту сторону путей карта не продолжается)
    clip = load.intersection(box(*allg.buffer(PAD).bounds))
    clip_rings = [pts(orient(q, 1.0).exterior.coords) for q in getattr(clip, 'geoms', [clip]) if q.area > 1]
    x0_, y0_, x1_, y1_ = allg.bounds
    xs = np.arange(math.floor((x0_ - PAD) / STEP) * STEP, x1_ + PAD + 0.01, STEP)
    ys = np.arange(math.floor((y0_ - PAD) / STEP) * STEP, y1_ + PAD + 0.01, STEP)
    X, Y = np.meshgrid(xs, ys)
    cs = np.array(mp.exterior.coords)
    z0 = float(T.h(cs[:, 0], cs[:, 1]).min())

    out = {
        'note': 'вырезка из карты (extract_site.py): контуры OSM в локальных метрах сцены (x восток, y север), '
                'рельеф сцены — метры от e0; origin — точка, в которую карта ставит начало координат модели',
        'osm': 'way/%d' % MAIN,
        'tags': ways[MAIN].get('tags', {}),
        'origin': {'x': round(c.x, 3), 'y': round(c.y, 3), 'z': round(z0, 3)},
        'footprint': [[round(x, 3), round(y, 3)] for x, y in mp.exterior.coords],
        'parts': parts,
        'platforms': plats,
        'covered': covered,
        'roofs': roofs,
        'bridge': {'osm': 'way/%d' % BRIDGE, 'tags': bridge.get('tags', {}), 'pts': pts(bl.coords)},
        'steps': steps,
        'boundary': clip_rings,
        'rails': rails,
        'footways': footways,
        'near': near,
        'roads': roads,
        'terrain': {'x0': float(xs[0]), 'y0': float(ys[0]), 'step': STEP, 'h': np.round(T.h(X, Y), 3).tolist()},
    }
    dst = os.path.join(HERE, 'site.json')
    json.dump(out, open(dst, 'w', encoding='utf-8'), ensure_ascii=False)
    hz = T.h(cs[:, 0], cs[:, 1])
    print('site.json: origin (%.2f, %.2f), z0 %.2f; рельеф под контуром %.2f..%.2f; поле %d × %d (шаг %.0f м)' % (
        c.x, c.y, z0, hz.min() - z0, hz.max() - z0, len(xs), len(ys), STEP))
    print('путей у моста %d' % len(rails))
    print('навесов building=roof %d: %s' % (len(roofs), ' '.join(k.split('/')[1] for k in sorted(roofs))))
    print('частей %d, платформ %d, линий covered %d, лестниц моста %d, дорожек %d, домов %d, улиц %d' % (
        len(parts), len(plats), len(covered), len(steps), len(footways), len(near), len(roads)))
    hb = T.h(*np.array(bl.coords).T)
    print('мост: %.0f м, рельеф по оси %.2f..%.2f от z0; в границах карты %.0f м' % (
        bl.length, hb.min() - z0, hb.max() - z0, bl.intersection(load).length))
    for nm, dd in (('платформы', plats), ('навесы', roofs), ('лестницы', steps)):
        out_ = [k for k, v in dd.items() if not load.buffer(1).contains(Polygon(v['pts']) if nm != 'лестницы'
                                                                        else LineString(v['pts']))]
        print('  %s за границей карты: %s' % (nm, ' '.join(out_) or 'нет'))
    for k, p in plats.items():
        q = np.array(p['pts'])
        hq = T.h(q[:, 0], q[:, 1])
        print('  %s: рельеф %.2f..%.2f' % (k, hq.min() - z0, hq.max() - z0))


if __name__ == '__main__':
    main()
