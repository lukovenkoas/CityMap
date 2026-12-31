"""Контуры настоящего театра и его частей из локальной выгрузки OSM."""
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

# Основной корпус; перекрывающиеся объёмы и колонны относятся к тому же театру.
OSM_ID = 1211198125
PART_IDS = [30889180, 1210500225, 1210500227, 1210500229]

def main():
    ways = {e['id']: e for e in S.load_osm()['elements'] if e['type'] == 'way'}
    e = ways[OSM_ID]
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
    cs = np.array(pg.exterior.coords); c = pg.centroid
    z = float(T.h(cs[:,0], cs[:,1]).min())
    # Фасад — северо-восточная короткая сторона, не условный юг.
    a = np.array(S.P(ways[OSM_ID]['geometry'][2]))
    b = np.array(S.P(ways[OSM_ID]['geometry'][3]))
    u = (b-a)/np.linalg.norm(b-a); v = np.array([u[1], -u[0]])
    front = (a+b)/2
    ids = [OSM_ID]+PART_IDS
    columns = []
    for i, w in ways.items():
        q = S.element_polygon(w) if w.get('tags',{}).get('building') else None
        if q is not None and q.area < 3 and pg.buffer(3).contains(q.centroid):
            columns.append({'osm':f'way/{i}', 'center':[q.centroid.x,q.centroid.y]})
    out = {'osm':f'way/{OSM_ID}', 'tags':e.get('tags',{}), 'origin':{'x':c.x,'y':c.y,'z':z},
           'footprint':list(pg.exterior.coords), 'front_center':front.tolist(), 'axis_u':u.tolist(), 'axis_v':v.tolist(),
           'outlines':{str(i):{'footprint':list(S.element_polygon(ways[i]).exterior.coords),'tags':ways[i].get('tags',{})} for i in ids},
           'columns':columns,
           'note':'План, положение и направление из OSM. Высоты частей по OSM; фасадные детали и скульптуры — интерпретация фото, не обмер.'}
    (HERE/'site.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    print('origin:',out['origin'],'front:',front,'u:',u,'v:',v)
    for i,rec in out['outlines'].items():
        pts=(np.array(rec['footprint'])-front)@np.array([u,v]).T
        print(i,'UV bounds',pts.min(axis=0),pts.max(axis=0),'height',rec['tags'].get('height'))
    print('columns:',len(columns))

if __name__ == '__main__': main()
