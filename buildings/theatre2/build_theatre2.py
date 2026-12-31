"""Академический театр: план и высоты OSM, архитектурные детали по трём фото.
Запуск из корня: python buildings/theatre2/build_theatre2.py.
"""
import json
from pathlib import Path
import numpy as np
from shapely.geometry import Polygon
from geometry import Builder
HERE=Path(__file__).resolve().parent
SITE=json.loads((HERE/'site.json').read_text(encoding='utf-8'))
B=Builder(SITE)
COL={'ochre':(.88,.77,.58),'ivory':(.94,.92,.84),'stone':(.66,.64,.58),
     'roof':(.42,.46,.48),'seam':(.32,.36,.38),'glass':(.085,.14,.16),
     'wood':(.38,.24,.12),'rust':(.35,.16,.13),'joint':(.59,.50,.37),'bronze':(.20,.22,.17)}

def trim(x0,x1,y0,y1,z=10):
    for dz,over,h in ((0,.12,.18),(.18,.24,.16),(.34,.48,.20),(.54,.57,.14),(.68,.42,.12)):
        B.box('ivory',(x0-over,y0-over,z+dz),(x1+over,y1+over,z+dz+h))
    # Модульоны вдоль фасада и боковых карнизов.
    for x in np.arange(x0+.4,x1,.65):
        for y in (y0-.30,y1+.30): B.box('ivory',(x-.11,y-.20,z+.12),(x+.11,y+.20,z+.37))
    for y in np.arange(y0+.5,y1,.7):
        for x in (x0-.30,x1+.30): B.box('ivory',(x-.20,y-.11,z+.12),(x+.20,y+.11,z+.37))

def pane(x,y,z,w=1.45,h=2.4,side=0,arched=False,door=False):
    # Локальный фронтальный проём; перенос на боковой фасад без смены деталей.
    def p(a,b,c):
        if side==2: return (x-a,y-b,c)
        if side: return (x+side*b,y+side*a,c)
        return (x+a,y+b,c)
    def box(mat,a,b):
        # Все преобразования здесь осевые: box достаточно двух углов.
        B.box(mat,p(*a),p(*b))
    box('ivory',(-w/2-.13,-.14,z-.10),(w/2+.13,-.03,z+h+.13))
    box('glass',(-w/2,-.19,z),(w/2,-.15,z+h))
    box('ivory',(-w/2-.22,-.29,z-.13),(w/2+.22,-.02,z+.02))
    frame='wood' if door else 'ivory'
    for a in (-w/2,0,w/2): box(frame,(a-.035,-.24,z),(a+.035,-.20,z+h))
    for zz in (z,z+h*.66,z+h): box(frame,(-w/2,-.24,zz-.035),(w/2,-.20,zz+.035))
    if door:
        for a in (-w*.25,w*.25):
            box('wood',(a-w*.22,-.25,z),(a+w*.22,-.21,z+.65))
            box('bronze',(a-.025,-.29,z+1),(a+.025,-.25,z+1.45))
    if arched:
        # Полукруглое завершение, радиальные клинья обрамления и замковый камень.
        r=w/2
        for i in range(20):
            a=i*np.pi/20; b=(i+1)*np.pi/20
            B.face('glass',[p(0,-.18,z+h),p(r*np.cos(a),-.18,z+h+r*np.sin(a)),p(r*np.cos(b),-.18,z+h+r*np.sin(b))])
            for mat,R,t,d in (('ivory',r+.16,.13,-.23),('wood',r,.045,-.26)):
                B.face(mat,[p((R-t)*np.cos(a),d,z+h+(R-t)*np.sin(a)),p(R*np.cos(a),d,z+h+R*np.sin(a)),p(R*np.cos(b),d,z+h+R*np.sin(b)),p((R-t)*np.cos(b),d,z+h+(R-t)*np.sin(b))])
        box('ivory',(-.15,-.30,z+h+r-.05),(.15,-.08,z+h+r+.38))

def statue(x,y,z,pose=0):
    # Небольшие фигуры в драпировках: интерпретация силуэтов фото, не копии скульптур.
    B.box('ivory',(x-.44,y-.38,z),(x+.44,y+.38,z+.18))
    B.lathe('ivory',x,y,[(z+.18,.36),(z+.45,.31),(z+.95,.26),(z+1.23,.20),(z+1.57,.30),(z+1.7,.21)],16)
    for k in range(10):
        a=k*np.pi/5
        B.beam('ivory',(x+.34*np.cos(a),y+.34*np.sin(a),z+.2),(x+.20*np.cos(a+.15),y+.20*np.sin(a+.15),z+1.35),.025,5)
    B.ellipsoid('ivory',(x,y,z+1.92),(.18,.17,.25),16,10)
    B.ellipsoid('stone',(x,y+.04,z+2.04),(.19,.15,.18),12,6)
    for sign in (-1,1):
        elbow=(x+sign*.42,y-.12,z+1.25+(.25 if pose and sign==1 else 0))
        hand=(x+sign*(.53 if pose else .31),y-.22,z+1.10+(.65 if pose and sign==1 else 0))
        B.beam('ivory',(x+sign*.23,y,z+1.57),elbow,.10,10)
        B.beam('ivory',elbow,hand,.075,10)
        B.ellipsoid('ivory',hand,(.08,.07,.10),10,6)

def main():
    # Контур основания и возвышающиеся объёмы используют реальные вершины OSM.
    base=Polygon(B.uv(SITE['footprint']))
    B.extrude('ochre',base,0,10)
    B.extrude('rust',base.buffer(.035,join_style=2),0,.55)
    # Верх центрального зала — 16 м включая кровлю; сценическая коробка — 20 м.
    central=Polygon(B.uv(SITE['outlines']['1210500225']['footprint']))
    tower=Polygon(B.uv(SITE['outlines']['1210500227']['footprint']))
    B.extrude('ochre',central,10,14)
    B.extrude('ochre',tower,10,19.7)
    B.extrude('roof',tower.buffer(.23,join_style=2),19.7,20)
    # Основная низкая кровля и центральная вальмовая кровля.
    B.extrude('roof',base.buffer(.35,join_style=2),10.65,10.80)
    B.roof(-9.75,9.75,.3,44.7,14.15,1.85)
    B.roof(-9.6,9.6,59.8,65.3,14.15,1.45)
    trim(-17.8,17.8,0,43.5,10)
    trim(-9.75,9.75,0,44.7,13.55)
    # Фриз и высокий фронтон центрального фасада.
    B.box('ochre',(-9.5,-.08,10.8),(9.5,.5,13.8))
    B.face('ivory',[(-10,-.35,13.9),(10,-.35,13.9),(0,-.35,16.25)])
    B.face('ochre',[(-8.5,-.38,14.15),(8.5,-.38,14.15),(0,-.38,15.91)])
    for y in (-.45,.35):
        B.beam('ivory',(-10,y,13.9),(0,y,16.25),.14,6)
        B.beam('ivory',(0,y,16.25),(10,y,13.9),.14,6)
    B.beam('roof',(-10.2,-.48,14.04),(0,-.48,16.44),.09,6)
    B.beam('roof',(0,-.48,16.44),(10.2,-.48,14.04),.09,6)
    for x in np.arange(-8.7,8.8,.6): B.box('ivory',(x-.09,-.55,13.63),(x+.09,-.32,13.84))
    # Венок в тимпане и лепной фриз.
    for i in range(28):
        a=i*2*np.pi/28
        B.ellipsoid('ivory',(.65*np.cos(a),-.47,14.68+.51*np.sin(a)),(.14,.06,.11),8,5)
    for x in np.arange(-8.6,8.7,.48):
        B.ellipsoid('ivory',(x,-.17,12.7),(.12,.06,.10),8,4)
    # Двадцать колонн ставятся по отдельным точкам OSM, включая боковые.
    for col in SITE['columns']:
        x,y=B.uv([col['center']])[0]
        B.column(x,y,10.15,.62)
        if y<2:
            B.box('ivory',(x-1.15,y-1.0,10.15),(x+1.15,.55,10.45))
            B.box('roof',(x-1.22,y-1.08,10.96),(x+1.22,.5,11.07))
            statue(x,y,11.08,int(x>0))
    # Передний антаблемент и выступающий ступенчатый портик.
    trim(-8.9,8.9,-1.42,.35,10.2)
    for k in range(3): B.box('stone',(-9.5-k*.35,-2.2-k*.38,-.12),(9.5+k*.35,.2,.16-k*.06))
    # Главный фасад: три двупольные двери, два афишных арочных окна.
    for x in (-6.15,-3.08,0,3.08,6.15):
        pane(x,-.02,.65,1.80,2.65,arched=True,door=abs(x)<4)
        pane(x,-.02,6.35,2.0,2.75)
    for x in (-15.7,-12.5,12.5,15.7):
        pane(x,-.02,.9,1.5,2.8); pane(x,-.02,6.35,1.5,2.75)
    for x in (-17.3,-14.1,-10.8,10.8,14.1,17.3):
        B.box('ivory',(x-.26,-.26,.45),(x+.26,-.03,9.65))
        B.box('ivory',(x-.45,-.39,9.45),(x+.45,-.01,9.85))
        for k in (-1,0,1): B.ellipsoid('ivory',(x+k*.20,-.40,9.4),(.16,.08,.20),8,6)
    # Каменная раскладка швов на главном фасаде и боках.
    for z in np.arange(.6,9.7,.62):
        B.box('joint',(-17.8,-.024,z),(17.8,-.012,z+.018))
        for side in (-1,1):
            B.box('joint',(side*17.86,.4,z),(side*17.88,43.4,z+.018))
    for row,z in enumerate(np.arange(.6,9.1,.62)):
        for x in np.arange(-17.5+(row%2)*.8,17.8,1.6): B.box('joint',(x,-.026,z),(x+.014,-.014,z+.62))
    # Боковые окна: за колоннадой и у сценического объёма.
    for side in (-1,1):
        for y in np.arange(4.5,41,4.4):
            from shapely.geometry import LineString
            cut=base.intersection(LineString([(-30,y),(30,y)]))
            xwall=cut.bounds[0] if side<0 else cut.bounds[2]
            for z in (1.05,6.25): pane(xwall+side*.04,y,z,1.5,2.65,side=-side)
        # Заднее крыло в реальном плане слегка смещается относительно оси.
        for y in (47,51,55,60):
            from shapely.geometry import LineString
            cut=base.intersection(LineString([(-30,y),(30,y)]))
            xwall=cut.bounds[0] if side<0 else cut.bounds[2]
            for z in (1.0,4.6,8.1): pane(xwall+side*.04,y,z,1.25,2.0,side=-side)
        # Водостоки, тонкое ограждение крыши и цокольный пояс.
        for y in (1.4,42.9): B.beam('seam',(side*18.05,y,.6),(side*18.05,y,10.6),.065,10)
        for y in np.arange(1,43,1.4): B.beam('seam',(side*17.7,y,10.9),(side*17.7,y,11.45),.022,6)
        B.beam('seam',(side*17.7,0,11.45),(side*17.7,43,11.45),.025,6)
    # Тыльный рустованный фасад и пилястры на фото 3.
    for x in (-14,-10,-5,0,5,10,14):
        from shapely.geometry import LineString
        cut=base.intersection(LineString([(x,-10),(x,80)]))
        for z in (1,4.5,8): pane(x,cut.bounds[3]+.04,z,1.45,2.0,side=2)
    for x in (-7.5,-2.5,2.5,7.5):
        B.box('ivory',(x-.24,65.45,.7),(x+.24,65.70,12.6))
        B.box('bronze',(x-.52,65.45,12.3),(x+.52,65.85,12.9))
    # Ограждение входных пандусов — лёгкое, не декоративная решётка на весь фасад.
    for side in (-1,1):
        for y in np.arange(-5,-1.9,.4):
            B.beam('ivory',(side*9.5,y,0),(side*9.5,y,.82),.023,6)
        B.beam('rust',(side*9.5,-5,.82),(side*9.5,-2,.82),.04,8)
    B.save(HERE/'theatre2.glb',COL)
    print('Saved',HERE/'theatre2.glb')

if __name__=='__main__': main()
