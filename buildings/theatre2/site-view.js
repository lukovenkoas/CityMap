import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {DDSLoader} from 'three/addons/loaders/DDSLoader.js';
const D='../../processed/', loader=new GLTFLoader();
const s=new THREE.Scene();s.background=new THREE.Color('#bfd1dd');
const r=new THREE.WebGLRenderer({antialias:true});r.setPixelRatio(Math.min(devicePixelRatio,2));r.setSize(innerWidth,innerHeight);r.shadowMap.enabled=true;document.body.append(r.domElement);
const c=new THREE.PerspectiveCamera(48,innerWidth/innerHeight,.3,2000),o=new OrbitControls(c,r.domElement);
s.add(new THREE.HemisphereLight('#e0ecff','#827157',1.3));const sun=new THREE.DirectionalLight('#fff6e5',2.5);sun.position.set(700,250,-400);sun.castShadow=true;sun.shadow.mapSize.set(2048,2048);s.add(sun,sun.target);
const status=document.querySelector('#status'), info=document.querySelector('#info');
const site=await (await fetch('site.json')).json(), sc=await (await fetch(D+'scene.json')).json(), bs=await (await fetch(D+sc.buildings)).json();
const lm=sc.landmarks.find(l=>l.file.includes('theatre2/')), rec=bs[lm.bid], center=new THREE.Vector3(...lm.pos);
const U=new THREE.Vector2(...site.axis_u),V=new THREE.Vector2(...site.axis_v),F=new THREE.Vector2(...site.front_center);
const P=(u,v,z)=>new THREE.Vector3(F.x+U.x*u+V.x*v,lm.pos[1]+z,-F.y-U.y*u-V.y*v);
function view(k){const v={front:[P(0,-90,49),P(0,23,5)],side:[P(-105,25,65),P(0,28,5)],top:[P(0,30,165),P(0,30,0)]}[k];c.position.copy(v[0]);o.target.copy(v[1]);o.update();}
for(const k of ['front','side','top'])document.querySelector('#'+k).onclick=()=>view(k);view('front');
sun.target.position.copy(center);sun.position.copy(center).add(new THREE.Vector3(-100,200,-50));Object.assign(sun.shadow.camera,{left:-150,right:150,top:150,bottom:-150,near:1,far:600});sun.shadow.camera.updateProjectionMatrix();
let outline;
function select(b){if(!b)return;if(outline){s.remove(outline);outline.geometry.dispose();outline.material.dispose();}const pts=[];for(let i=0;i<b.footprint.length-1;i++){const a=b.footprint[i],d=b.footprint[i+1];pts.push(a[0],(b.base_z??lm.pos[1])+.12,-a[1],d[0],(b.base_z??lm.pos[1])+.12,-d[1]);}const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(pts,3));outline=new THREE.LineSegments(g,new THREE.LineBasicMaterial({color:'#ed3328',depthTest:false}));outline.renderOrder=10;s.add(outline);info.textContent=`${b.id} · ${b.id===rec.id?'Академический театр':b.tags.name||b.tags.building} · ${b.height_m??'—'} м`;}
document.querySelector('#select').onclick=()=>select(rec);
const ray=new THREE.Raycaster(),mouse=new THREE.Vector2();let down;
r.domElement.onpointerdown=e=>down=[e.clientX,e.clientY];r.domElement.onpointerup=e=>{if(!down||Math.hypot(e.clientX-down[0],e.clientY-down[1])>4)return;mouse.set(e.clientX/innerWidth*2-1,-e.clientY/innerHeight*2+1);ray.setFromCamera(mouse,c);const h=ray.intersectObjects(s.children,true).find(h=>h.object.userData.bid!==undefined||h.object.geometry?.attributes._bid);if(h){const id=h.object.userData.bid??Math.round(h.object.geometry.attributes._bid.getX(h.face.a));select(bs[id]);}};
const textures=new Map();function texture(path){if(!textures.has(path)){const t=(path.endsWith('.dds')?new DDSLoader():new THREE.TextureLoader()).load(D+path);t.flipY=false;t.colorSpace=THREE.SRGBColorSpace;t.wrapS=t.wrapT=THREE.RepeatWrapping;textures.set(path,t);}return textures.get(path);}
const near=box=>box.distanceToPoint(center)<170;
let tileCount=0,terrainCount=0;
try{
const defs=await(await fetch('context.json')).json();
const context=await loader.loadAsync('context.glb');context.scene.traverse(m=>{if(!m.isMesh)return;const mat=defs[m.material.name];if(mat){m.material=new THREE.MeshStandardMaterial({map:mat.map?texture(mat.map):null,vertexColors:!mat.terrain&&(mat.vertexColors??true),roughness:.9,side:mat.doubleSide?THREE.DoubleSide:THREE.FrontSide});if(mat.terrain)terrainCount++;else tileCount++;}m.castShadow=m.receiveShadow=true;});s.add(context.scene);
const g=await loader.loadAsync(D+lm.file),root=g.scene.getObjectByName(lm.node);root.position.fromArray(lm.pos);root.rotation.y=lm.yaw;root.traverse(m=>{if(m.isMesh){m.userData.bid=lm.bid;m.castShadow=m.receiveShadow=true;}});s.add(root);
status.textContent=`Участок загружен: театр, ${tileCount} тайла зданий, ${terrainCount} тайлов земли`;
}catch(e){status.textContent='Ошибка: '+e.message;console.error(e);}
addEventListener('resize',()=>{c.aspect=innerWidth/innerHeight;c.updateProjectionMatrix();r.setSize(innerWidth,innerHeight);});r.setAnimationLoop(()=>{o.update();r.render(s,c);});
