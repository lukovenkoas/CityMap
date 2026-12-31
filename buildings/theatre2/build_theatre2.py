"""Модель Днепровского академического театра по фото пользователя.
Все размеры и декоративные детали, кроме OSM-контура и origin, оценены по фотографиям.
"""
import json, struct, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent.parent / 'tools'))
from glb import Mesher, write_glb

SITE = json.loads((HERE/'site.json').read_text(encoding='utf-8'))
OX, OY, OZ = SITE['origin']['x'], SITE['origin']['y'], SITE['origin']['z']
OUT = HERE/'theatre2.glb'
COL = {'wall':(0.78,0.66,0.47), 'trim':(0.91,0.88,0.79), 'white':(0.95,0.93,0.87),
       'roof':(0.33,0.35,0.34), 'window':(0.10,0.16,0.18), 'dark':(0.16,0.12,0.09),
       'ground':(0.40,0.38,0.32)}

def q(g, mat, a, b, bid=0):
    x0,y0,z0=a; x1,y1,z1=b
    p=[(x0,y0,z0),(x1,y0,z0),(x1,y1,z0),(x0,y1,z0),(x0,y0,z1),(x1,y0,z1),(x1,y1,z1),(x0,y1,z1)]
    for inds,n in [((0,1,5,4),(0,-1,0)),((1,2,6,5),(1,0,0)),((2,3,7,6),(0,1,0)),((3,0,4,7),(-1,0,0)),((4,5,6,7),(0,0,1)),((3,2,1,0),(0,0,-1))]:
        pp=[p[i] for i in inds]
        g.quad(mat,pp[0],pp[1],pp[2],pp[3],(0,0),(1,0),(1,1),(0,1),(1,1,1),bid,n)

def cyl(g, mat, x,y,z0,z1,r,seg=12,bid=0):
    for k in range(seg):
        a=2*np.pi*k/seg; b=2*np.pi*(k+1)/seg
        p=[(x+r*np.cos(a),y+r*np.sin(a),z0),(x+r*np.cos(b),y+r*np.sin(b),z0),
           (x+r*np.cos(b),y+r*np.sin(b),z1),(x+r*np.cos(a),y+r*np.sin(a),z1)]
        g.quad(mat,p[0],p[1],p[2],p[3],(k/seg,0),((k+1)/seg,0),((k+1)/seg,1),(k/seg,1),(1,1,1),bid)
    q(g,mat,(x-r,y-r,z0),(x+r,y+r,z0),bid); q(g,mat,(x-r,y-r,z1),(x+r,y+r,z1),bid)

def facade_windows(g, y, z0, z1, xs, front=True):
    for x in xs:
        q(g,'window',(x-0.48,y-0.06 if front else y-0.02,z0),(x+0.48,y+0.06 if front else y+0.02,z1))
        q(g,'trim',(x-0.62,y-0.09 if front else y-0.04,z0-0.12),(x+0.62,y+0.09 if front else y+0.04,z1+0.12))

def patch_root(path):
    d=path.read_bytes(); jl=struct.unpack('<I',d[12:16])[0]; j=json.loads(d[20:20+jl]); off=20+jl+8; bin_=d[off:]
    names=[n['name'] for n in j['nodes']]
    kids=list(range(len(j['nodes'])))
    root={'name':'Academic_Theatre','children':kids,'extras':{'osm':'way/217655318','note':'Высоты и детали оценены по фото пользователя'}}
    j['nodes'].append(root); j['scenes'][0]['nodes']=[len(j['nodes'])-1]
    js=json.dumps(j,separators=(',',':')).encode(); js += b' '*(-len(js)%4)
    total=12+8+len(js)+8+len(bin_)
    path.write_bytes(struct.pack('<III',0x46546C67,2,total)+struct.pack('<II',len(js),0x4E4F534A)+js+struct.pack('<II',len(bin_),0x004E4942)+bin_)

def main():
    main=Mesher(); detail=Mesher(); ground=Mesher()
    # Координаты локальны относительно центра OSM-контура; фасад смотрит на юг.
    q(main,'wall',(-15,-12,0),(15,12,8)); q(main,'trim',(-15,-12,7.7),(15,12,9.0))
    # высокий сценический объём и боковые понижения
    q(main,'wall',(-9,3,8),(9,12,20)); q(main,'roof',(-9,3,19.7),(9,12,20.4))
    q(main,'wall',(-15,4,7.5),(-9,12,12)); q(main,'wall',(9,4,7.5),(15,12,12))
    q(main,'roof',(-15,3,11.7),(-9,12,12.4)); q(main,'roof',(9,3,11.7),(15,12,12.4))
    # парадная колоннада по южному фасаду, капители и базы
    for x in np.linspace(-12.2,12.2,10):
        cyl(detail,'white',float(x),-12.35,0.3,7.55,0.48,16)
        q(detail,'trim',(x-0.72,-12.72,0.05),(x+0.72,-11.98,0.42))
        q(detail,'trim',(x-0.82,-12.78,7.45),(x+0.82,-11.92,8.15))
        # упрощённая капитель: два ступенчатых пояса
        q(detail,'white',(x-0.95,-12.9,7.95),(x+0.95,-11.8,8.28))
        q(detail,'trim',(x-1.08,-13.0,8.25),(x+1.08,-11.7,8.52))
    # главный фасад: двери, окна между колоннами и верхний ряд
    facade_windows(detail,-12.48,2.0,5.8,[-9.3,-6.2,-3.1,3.1,6.2,9.3])
    facade_windows(detail,-12.28,8.9,11.8,[-11,-7.3,-3.6,0,3.6,7.3,11])
    q(detail,'dark',(-1.7,-12.58,0.1),(1.7,-12.72,3.2))
    # боковой фасад с фото: ритм рустованных панелей и окон
    for x in (-14.9,14.9):
        for z in (1.5,4.4,7.3): q(detail,'trim',(x-0.08,-9,z),(x+0.08,8,z+0.11))
    for y in np.linspace(-8.5,8.5,6):
        q(detail,'window',(14.90,y-0.45,2.0),(15.05,y+0.45,5.1))
        q(detail,'window',(-15.05,y-0.45,2.0),(-14.90,y+0.45,5.1))
    # кровля и невысокий парапет
    q(main,'roof',(-15,-12,8.8),(15,12,9.4)); q(main,'trim',(-15,-12,9.25),(15,12,9.8))
    # плоская подложка рельефа отдельным скрываемым узлом
    q(ground,'ground',(-22,-20,-0.2),(22,20,0))
    write_glb(str(OUT), [('Academic_Theatre_Base',main),('Facade_Details',detail),('Ground',ground)], mat_colors=COL)
    patch_root(OUT)
    print(f'{OUT}: {OUT.stat().st_size/1024:.0f} KB')

if __name__=='__main__': main()
