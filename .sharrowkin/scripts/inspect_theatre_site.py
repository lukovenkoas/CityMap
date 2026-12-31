import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import build_scene as S
from shapely.geometry import Point
ways={e['id']:e for e in S.load_osm()['elements'] if e['type']=='way'}
p=S.element_polygon(ways[1211198125]); c=p.centroid
print('CENTER',c.x,c.y,'AREA',p.area)
for i in (1211198125,217655318):
 e=ways[i]; pg=S.element_polygon(e)
 print(i,e.get('tags'),list(pg.exterior.coords))
print('NEARBY')
for i,e in ways.items():
 if not any(k in e.get('tags',{}) for k in ('building','building:part')): continue
 pg=S.element_polygon(e)
 if pg is not None and pg.distance(p)<15: print(i,e.get('tags'),round(pg.area,2),list(pg.exterior.coords))
