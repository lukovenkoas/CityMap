"""Вырезка OSM и рельефа для way/217655318; запуск из корня проекта."""
import json
import math
import sys
from pathlib import Path
import numpy as np
import shapely
from shapely.geometry import Polygon, shape
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / 'tools'))
import build_scene as S


def main():
    ways = {e['id']: e for e in S.load_osm()['elements'] if e['type'] == 'way'}
    e = ways[217655318]
    pg = orient(S.element_polygon(e), 1.0)
    g = shape(json.loads(Path(S.path('boundary', 'load_area.geojson')).read_text(encoding='utf-8'))['features'][0]['geometry'])
    load = shapely.transform(g, lambda xy: np.column_stack(S.to_local(xy[:, 1], xy[:, 0])))
    bx0, by0, bx1, by1 = load.bounds
    gx0, gy0 = math.floor((bx0-2)/S.GRID)*S.GRID, math.floor((by0-2)/S.GRID)*S.GRID
    tb = (gx0, gy0, gx0+math.ceil((bx1+2-gx0)/S.GTILE)*S.GTILE, gy0+math.ceil((by1+2-gy0)/S.GTILE)*S.GTILE)
    home = unary_union([S.element_polygon(ways[w]) for w in S.HOME_WAYS])
    cover = unary_union([Polygon(S.home_rect(*r)) for r in S.HOME_COVER_ST]+[home.buffer(1)])
    zone = unary_union([home.buffer(3), cover.buffer(2), S.element_polygon(ways[337071837])])
    T = S.Terrain(tb, zone)
    cs = np.array(pg.exterior.coords)
    c = pg.centroid
    z = float(T.h(cs[:,0], cs[:,1]).min())
    xs = np.arange(math.floor(pg.bounds[0]-12), math.ceil(pg.bounds[2]+14), 2.)
    ys = np.arange(math.floor(pg.bounds[1]-12), math.ceil(pg.bounds[3]+14), 2.)
    X,Y = np.meshgrid(xs,ys)
    out = {'osm':'way/217655318', 'tags':e.get('tags',{}), 'origin':{'x':c.x,'y':c.y,'z':z},
           'footprint':list(pg.exterior.coords),
           'terrain':{'x0':float(xs[0]),'y0':float(ys[0]),'step':2.,'h':np.round(T.h(X,Y),3).tolist()},
           'note':'Контур OSM; origin и минимальная отметка совпадают с MODEL_LANDMARKS. Высоты и детали модели — оценка по фото.'}
    (HERE/'site.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    print('tags:',out['tags'])
    print('origin:',out['origin'])
    print('local footprint:',[(round(x-c.x,2),round(y-c.y,2)) for x,y in cs])


if __name__ == '__main__':
    main()
