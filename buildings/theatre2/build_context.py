"""Вырезка существующих треугольников карты для проверки без загрузки всего города."""
import json,struct,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools'))
from glb import Mesher,write_glb
HERE=Path(__file__).parent
site=json.loads((HERE/'site.json').read_text(encoding='utf-8'))
s=json.loads((ROOT/'processed/scene.json').read_text(encoding='utf-8'))
c=np.array([site['origin']['x'],-site['origin']['y']])
mesh=Mesher()
used=set()
def copy(path,terrain=False):
 d=path.read_bytes(); n=struct.unpack_from('<I',d,12)[0]; j=json.loads(d[20:20+n]); start=28+n
 def acc(i):
  a=j['accessors'][i];v=j['bufferViews'][a['bufferView']]
  dt={5126:'<f4',5125:'<u4',5123:'<u2'}[a['componentType']]
  size={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4}[a['type']]
  return np.frombuffer(d,dtype=dt,count=a['count']*size,offset=start+v.get('byteOffset',0)+a.get('byteOffset',0)).reshape(-1,size)
 for m in j['meshes']:
  for p in m['primitives']:
   name=j['materials'][p['material']]['name']
   if terrain and name not in s['terrain'].get('textures',{}):continue
   attrs=p['attributes'];pos=acc(attrs['POSITION']); ix=acc(p['indices']).reshape(-1).astype(int) if 'indices' in p else np.arange(len(pos))
   near=np.linalg.norm(pos[ix][:,[0,2]]-c,axis=1).reshape(-1,3).min(axis=1)<155
   ix=ix.reshape(-1,3)[near].reshape(-1)
   if not len(ix):continue
   def get(name,width,default):return acc(attrs[name])[ix] if name in attrs else np.full((len(ix),width),default,np.float32)
   mesh.add_arrays(name,pos[ix],get('NORMAL',3,0),get('TEXCOORD_0',2,0),get('COLOR_0',3,1),get('_BID',1,-1).reshape(-1))
   used.add(name)
copy(ROOT/'processed'/s['terrain']['file'],True)
for tile in s['tiles']:
 name=tile['file'];parts=Path(name).stem.split('_'); size=500 if parts[0]=='c' else 250
 x,y=map(int,parts[1:]); lo=np.array([x*size,-(y+1)*size]);hi=lo+size
 if np.linalg.norm(np.maximum(lo-c,0)+np.minimum(hi-c,0))>155:continue
 copy(ROOT/'processed'/name)
write_glb(str(HERE/'context.glb'),[('Map_Context',mesh)])
materials={name:({'map':s['terrain']['textures'][name],'terrain':True} if name in s['terrain']['textures'] else s['materials'][name]) for name in used}
(HERE/'context.json').write_text(json.dumps(materials),encoding='utf-8')
print('Context:',(HERE/'context.glb').stat().st_size,'bytes;',len(used),'materials')
