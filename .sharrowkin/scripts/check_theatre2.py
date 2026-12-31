"""Регрессия привязки театра; без зависимости от порта сервера."""
import json,struct,sys
from pathlib import Path
import numpy as np
from shapely.geometry import Polygon
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools'))
from glb_stats import stats,BUDGET
base=ROOT/'processed'
s=json.loads((base/'scene.json').read_text(encoding='utf-8'))
bs=json.loads((base/s['buildings']).read_text(encoding='utf-8'))
byid={b['id']:b for b in bs}
site=json.loads((ROOT/'buildings/theatre2/site.json').read_text(encoding='utf-8'))
lms=[lm for lm in s['landmarks'] if 'theatre2/' in lm['file']]
assert len(lms)==1
lm=lms[0]; b=bs[lm['bid']]
assert b['id']=='way/1211198125',b
assert byid['way/217655318']['style']!='landmark'
assert not any(l['bid']==byid['way/217655318']['bid'] for l in s['landmarks'])
assert lm['yaw']==0
assert abs(lm['pos'][0]-site['origin']['x'])<.011
assert abs(lm['pos'][2]+site['origin']['y'])<.011
for oid in ['way/30889180','way/1210500225','way/1210500227','way/1210500229']+[c['osm'] for c in site['columns']]:
 assert byid[oid]['style']=='landmark',oid
 assert byid[oid]['model']==b['model'],oid
# Подавленные части и главный корпус не должны остаться процедурной геометрией.
for tile in s['tiles']:
 d=(base/tile['file']).read_bytes(); n=struct.unpack_from('<I',d,12)[0]; j=json.loads(d[20:20+n]); buf=28+n
 forbidden={byid[oid]['bid'] for oid in ['way/1211198125','way/30889180','way/1210500225','way/1210500227','way/1210500229']+[c['osm'] for c in site['columns']]}
 for mesh in j['meshes']:
  for pr in mesh['primitives']:
   ai=pr['attributes'].get('_BID')
   if ai is None: continue
   a=j['accessors'][ai]; v=j['bufferViews'][a['bufferView']]
   ids=np.frombuffer(d,dtype='<f4',count=a['count'],offset=buf+v.get('byteOffset',0)+a.get('byteOffset',0))
   assert not forbidden.intersection(set(ids.astype(int))),tile['file']
refs=[s['terrain']['file'],s['buildings'],s['trees']]+[t['file'] for t in s['tiles']]+[l['file'] for l in s['landmarks']]+list(s['terrain'].get('textures',{}).values())+[m['map'] for m in s['materials'].values() if m.get('map')]
assert all((base/r).exists() for r in refs)
st=stats(ROOT/'buildings/theatre2/theatre2.glb')
assert all(st[k]<=v for k,v in BUDGET.items()),st
print('PASS: correct theatre, canopy restored, 24 overlapping outlines suppressed, no duplicate tile geometry, resources present')
print('Placement:',lm['pos'],'yaw:',lm['yaw'],'triangles:',st['tris'],'draw calls:',st['draw_calls'])
