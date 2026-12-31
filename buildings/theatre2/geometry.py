"""Геометрия в архитектурных осях: u вдоль фасада, v от входа к сцене."""
import json, struct, sys
from pathlib import Path
import numpy as np
import mapbox_earcut as earcut
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from glb import Mesher, write_glb

class Builder:
    def __init__(self,site):
        self.m=Mesher(); self.site=site
        self.u=np.array(site['axis_u']); self.v=np.array(site['axis_v'])
        self.f=np.array(site['front_center']); self.o=np.array([site['origin']['x'],site['origin']['y']])
    def p(self,p):
        xy=self.f+self.u*p[0]+self.v*p[1]-self.o
        return (xy[0],xy[1],p[2])
    def face(self,mat,pts,color=(1,1,1)):
        # Оси u/v левосторонние в плоскости карты.
        pts=list(reversed(pts))
        for k in range(1,len(pts)-1):
            self.m.tri(mat,[self.p(pts[i]) for i in (0,k,k+1)],[(0,0),(1,0),(1,1)],color,0)
    def box(self,mat,a,b):
        x,y,z=np.minimum(a,b); X,Y,Z=np.maximum(a,b)
        p=[(x,y,z),(X,y,z),(X,Y,z),(x,Y,z),(x,y,Z),(X,y,Z),(X,Y,Z),(x,Y,Z)]
        for ids in ((0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7),(4,5,6,7),(3,2,1,0)):
            self.face(mat,[p[i] for i in ids])
    def uv(self,pts):
        return (np.array(pts)-self.f)@np.array([self.u,self.v]).T
    def extrude(self,mat,poly,z0,z1):
        from shapely.geometry.polygon import orient
        poly=orient(poly,1)
        pts=np.array(poly.exterior.coords)[:-1]
        for a,b in zip(pts,np.roll(pts,-1,axis=0)):
            self.face(mat,[(*a,z0),(*b,z0),(*b,z1),(*a,z1)])
        ix=earcut.triangulate_float64(pts,np.array([len(pts)],np.uint32)).reshape(-1,3)
        for ids in ix: self.face(mat,[(*pts[i],z1) for i in ids])
    def lathe(self,mat,x,y,profile,n=32):
        for (z,r),(Z,R) in zip(profile,profile[1:]):
            for k in range(n):
                a=2*np.pi*k/n; b=2*np.pi*(k+1)/n
                self.face(mat,[(x+r*np.cos(a),y+r*np.sin(a),z),(x+r*np.cos(b),y+r*np.sin(b),z),
                               (x+R*np.cos(b),y+R*np.sin(b),Z),(x+R*np.cos(a),y+R*np.sin(a),Z)])
    def ellipsoid(self,mat,c,r,n=12,rings=8):
        for j in range(rings):
            a=-np.pi/2+np.pi*j/rings; b=a+np.pi/rings
            for k in range(n):
                t=2*np.pi*k/n; T=t+2*np.pi/n
                pts=[]
                for v,h in ((a,t),(a,T),(b,T),(b,t)):
                    pts.append((c[0]+r[0]*np.cos(v)*np.cos(h),c[1]+r[1]*np.cos(v)*np.sin(h),c[2]+r[2]*np.sin(v)))
                self.face(mat,pts)
    def beam(self,mat,a,b,r=.04,n=8):
        a=np.array(a,dtype=float); b=np.array(b,dtype=float); w=b-a; w/=np.linalg.norm(w)
        u=np.cross(w,[0,0,1] if abs(w[2])<.9 else [0,1,0]); u/=np.linalg.norm(u); v=np.cross(w,u)
        for k in range(n):
            p=r*(u*np.cos(k*2*np.pi/n)+v*np.sin(k*2*np.pi/n))
            q=r*(u*np.cos((k+1)*2*np.pi/n)+v*np.sin((k+1)*2*np.pi/n))
            self.face(mat,[a+p,a+q,b+q,b+p])
    def column(self,x,y,h=10.4,r=.62):
        self.box('stone',(x-.83,y-.83,0),(x+.83,y+.83,.22))
        self.lathe('ivory',x,y,[(.22,.75),(.32,.75),(.40,.64),(.50,.69),(.61,.60),(.72,r),(h-1.25,r*.84),(h-1.17,.58),(h-1.08,.66)],32)
        # Коринфская корзина, листья аканта в двух ярусах и угловые волюты.
        self.lathe('ivory',x,y,[(h-1.10,.57),(h-.86,.68),(h-.55,.87),(h-.30,.90)],24)
        for row in range(2):
            for i in range(8):
                a=i*np.pi/4+row*np.pi/8
                radial=np.array([np.cos(a),np.sin(a)])
                side=np.array([-np.sin(a),np.cos(a)])
                z=h-1.12+row*.35
                p=np.array([x,y])+radial*.57
                tip=np.array([x,y])+radial*(.87+row*.10)
                self.face('ivory',[(*(p-side*.14),z),(*(p+side*.14),z),(*tip,z+.48)])
                self.ellipsoid('ivory',(*tip,z+.38),(.10,.10,.12),8,4)
        for dx in (-.66,.66):
            for dy in (-.66,.66): self.ellipsoid('ivory',(x+dx,y+dy,h-.35),(.22,.22,.16),10,6)
        self.box('ivory',(x-.97,y-.97,h-.30),(x+.97,y+.97,h))
    def roof(self,x0,x1,y0,y1,z,rise):
        # Вальмовая металлическая кровля.
        ridge=min((x1-x0)/2,(y1-y0)/2)
        if y1-y0 < x1-x0:
            a=(x0+ridge,(y0+y1)/2,z+rise); b=(x1-ridge,(y0+y1)/2,z+rise)
            self.face('roof',[(x0,y0,z),(x1,y0,z),b,a])
            self.face('roof',[(x1,y0,z),(x1,y1,z),b])
            self.face('roof',[(x1,y1,z),(x0,y1,z),a,b])
            self.face('roof',[(x0,y1,z),(x0,y0,z),a])
            return
        a=(0,y0+ridge,z+rise); b=(0,y1-ridge,z+rise)
        self.face('roof',[(x0,y0,z),(x1,y0,z),a])
        self.face('roof',[(x1,y0,z),(x1,y1,z),b,a])
        self.face('roof',[(x1,y1,z),(x0,y1,z),b])
        self.face('roof',[(x0,y1,z),(x0,y0,z),a,b])
        for y in np.arange(y0+.5,y1,.75):
            zz=z+rise*min(1,(y-y0)/ridge,(y1-y)/ridge)
            self.beam('seam',(x0,y,z+.02),(0,y,zz+.02),.018,4)
            self.beam('seam',(0,y,zz+.02),(x1,y,z+.02),.018,4)
    def save(self,path,colors):
        write_glb(str(path),[('Academic_Theatre_Geometry',self.m)],mat_colors=colors)
        data=path.read_bytes(); size=struct.unpack_from('<I',data,12)[0]
        j=json.loads(data[20:20+size]); binary=data[28+size:]
        j['nodes'].append({'name':'Academic_Theatre','children':list(range(len(j['nodes']))),'extras':{'osm':'way/1211198125','detail_method':'Фасад и скульптуры — оценка по фото'}})
        j['scenes'][0]['nodes']=[len(j['nodes'])-1]
        js=json.dumps(j,separators=(',',':')).encode(); js+=b' '*(-len(js)%4)
        path.write_bytes(struct.pack('<III',0x46546c67,2,28+len(js)+len(binary))+struct.pack('<II',len(js),0x4e4f534a)+js+struct.pack('<II',len(binary),0x004e4942)+binary)
