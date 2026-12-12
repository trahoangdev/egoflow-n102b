// Procedural worlds for the built-in synthetic dataset. Coordinates are in metres,
// +Z up. Render the RGB sensors before packaging, without labels or predictions.
import * as T from "./three.module.js";
const pi=Math.PI;
const renderer = new T.WebGLRenderer({antialias:true, preserveDrawingBuffer:true});
renderer.shadowMap.enabled=true;
renderer.shadowMap.type=T.PCFShadowMap;
renderer.shadowMap.autoUpdate=false;
const camera = new T.PerspectiveCamera();
const world = new T.Scene();
world.fog = new T.FogExp2(0xcee3f0,.014);
world.background = new T.Color(0xb2dcf3);
const sky = new T.HemisphereLight(0xe2f3ff,0xc8bcb0,1.95);
sky.position.set(0,0,1);
world.add(sky);
const sun = new T.DirectionalLight(0xffefd2,2.35);
sun.castShadow=true;
Object.assign(sun.shadow.camera,{left:-36,right:36,bottom:-36,top:36,near:1,far:145});
sun.shadow.mapSize.set(2048,2048);
sun.shadow.bias=-.00035;
sun.shadow.normalBias=.015;
world.add(sun,sun.target);
const parts = {block:new T.BoxGeometry(1,1,1),tree:new T.DodecahedronGeometry(.5,0),
  tire:new T.CylinderGeometry(.5,.5,1,24),post:new T.CylinderGeometry(.5,.5,1,24).rotateX(pi/2),cone:new T.CylinderGeometry(.1,.5,1,12).rotateX(pi/2)};
const shape=parts.block.clone(), vertices=shape.attributes.position;
for(let i=0;i<vertices.count;i++) if(vertices.getZ(i)>0) {
  vertices.setX(i,vertices.getX(i)*.61-.04);
  vertices.setY(i,vertices.getY(i)*.83);
}
shape.computeVertexNormals();
parts.cabin=shape;
const buckets=new Map();
const gray=0x424e57, windowColor=0x213747, silver=0xdbe6eb, amber=0xffab35, tire=0x1c2530;
let parent=new T.Matrix4();
let seed;
function rand(){seed=(Math.imul(1664525,seed)+1013904223)>>>0;return seed/4294967296;}
const pick=items=>items[Math.floor(rand()*items.length)];
function shapeAt(x,y,z,a,b,c,color,rot=0,kind="block",pitch=0){
  const transform=new T.Matrix4().compose(new T.Vector3(x,y,z),
    new T.Quaternion().setFromEuler(new T.Euler(0,pitch,rot,"ZYX")), new T.Vector3(a,b,c));
  const bucket=buckets.get(kind)||[];
  bucket.push([transform.premultiply(parent),new T.Color(color)]);
  buckets.set(kind,bucket);
}
function group(x,y,z,yaw){
  parent=new T.Matrix4().makeRotationZ(yaw).setPosition(x,y,z);
}
function lights(x,y,z,w,h){
  shapeAt(x,y,z,.09,w,h,gray);
  for(let s=0;s<3;s++) shapeAt(x+.06,y,z+(.32-s*.32)*h,.07,w*.65,.2*h,
      [0x632d38,0x6d5745,0x54ffd1][s]);
}
function buildTown(s){
  seed=1121+s*13;
  const b=shapeAt;
  b(20,0,-.15,265,215,.28,0x59646e);
  // Road edges, dashed dividing lines, crosswalks and the side street.
  for(const side of [-1,1]){
    if(s!==2) for(let j=-12;j<25;j++){
      if(!s && j*5>34 && j*5<56) continue;
      for(const offset of [2,5.95]) b(5*j,side*offset,.001,2.8,.116,.008,0xe8e8d9);
      b(5*j,side*8.95,.004,5,.10,.01,0xffd268);
    }
    const bounds=s===2?22:9.5;
    for(let i=-9;i<14;i++){
      const x=i*10;
      if(!s && x>30 && x<60) continue;
      b(x,side*(bounds+15),.07,10,30,.23,0xb5b7b1);
      b(x,side*bounds,.125,10,.2,.27,0xdadbcc);
      const height=pick([5,8,12,15,21,24]);
      const base=pick([0xdce2df,0xa69383,0xb7c4c9,0xb87459,0xe2cfad,0x537080]);
      const y=side*(bounds+9+rand()*2);
      b(x,y,height/2,9.85,10,height,base);
      b(x,y,height,10,10.05,.34,0xe4ddd1);
      b(x,side*(Math.abs(y)-5),1.52,9.5,.08,2.7,windowColor);
      for(let j=0;j<5;j++) b(x-4+j*2,y-5.08*side,1.57,.12,.14,2.7,silver);
      b(x,y-5.4*side,3.1,9.9,1.2,.24,pick([0x227c80,0xf58357,0xe6e7cd,0x385464]));
      for(let k=4;k<height-1;k+=3){
        for(const dx of [-3.55,-1.2,1.2,3.55]){
          b(x+dx,y-5.02*side,k+.7,1.7,.1,1.55,pick([0x466479,0x526d79,0x7e96a1]));
          b(x+dx,y-5.12*side,k-.1,1.85,.35,.12,silver);
        }
      }
      const baseY=side*(bounds+1.65), tx=x+1.3;
      b(tx,baseY,1.9,.28,.28,3.8,0x725643);
      for(let j=0;j<6;j++){
        b(tx+1.15*Math.cos(j*1.6),baseY+1.1*Math.sin(j*1.6),3.8+rand()*2.2,
          2.5,2.5,2.9,pick([0x2c795e,0x487c53,0x80a647,0x94b857]),j,"tree");
      }
      if(i%2===0){
        b(x-3.2,baseY-side,3.05,.145,.145,6.1,0x364450);
        b(x-3.2,baseY-2*side,6.05,.21,2.25,.12,gray);
        b(x-3.2,baseY-3*side,5.97,.4,1,.14,silver);
      }
      b(x,side*(bounds+18),height/2,11,9,height*1.75,0x7e939e);
    }
  }
  if(!s){
    for(const x of [34,56]) for(let i=-9;i<10;i++) b(x,i*.95,.01,2.8,.5,.02,0xe8ebe6);
    for(const y of [-10,10]) for(let i=0;i<18;i++) b(36+i,y,.01,.52,2.2,.02,0xe8ebe6);
    for(const side of [-1,1]){
      b(34,9*side,3.15,.18,.18,6.3,gray);
      b(34,6.4*side,6.24,.17,5.4,.15,gray);
      group(34,4*side,5.6,pi);
      lights(0,0,0,.52,1.4);
      group(0,0,0,0);
      for(let i=0;i<10;i++) b(45,side*(14+5*i),.005,.16,3,.009,0xffd468);
    }
    for(let i=-7;i<8;i++) b(45+i*10,50,16,9,10,32,pick([0x93abb7,0x5b737c,0xa2b3a7]));
  }else if(s===2){
    for(let i=-8;i<10;i++){
      for(const y of [5.55,-6]) b(10.1+i*4.2,y,.012,.1,5.55,.015,0xe7e7d9);
    }
    for(let i=0;i<12;i++) b(19.5,10+i*4,.012,5.5,.1,.015,0xe7e7d9);
  }
}

function actor(o){
  const {class_name:cls,center_xyz:[x,y,z],size_wlh:[w,l,h],yaw_rad:angle,track_id:id}=o;
  group(x,y,z-h/2,angle);
  const b=shapeAt;
  if(["bus","truck","car"].includes(cls)){
    const car=cls==="car", bus=cls==="bus";
    const color=bus?0x15828d:!car?0xbfcbd2:
      id.includes("turn")?0xf27037:id.includes("lead")?0x3976bb:
      id.endsWith("02")?0x294b65:id.endsWith("03")?0x9a4543:0xe0e4e0;
    b(0,0,h*.25,l*.96,w*.97,h*.25,tire);
    b(0,0,h*.395,l*.995,w,h*.38,color);
    if(car){
      b(-l*.07,0,h*.75,l*.71,w*.94,h*.46,windowColor,0,"cabin");
      b(-l*.096,0,h*.971,l*.455,w*.78,h*.055,color);
      for(const s of [-1,1]){
        b(-.08*l,s*w*.429,h*.741,.11,.08,h*.395,gray);
        b(-.25*l,s*w*.507,h*.52,.17,.02,.041,silver);
        b(.06*l,s*w*.507,h*.52,.17,.02,.041,silver);
        b(.21*l,s*w*.48,h*.636,.18,w*.07,.095,color);
        b(-l*.455,s*w*.25,h*.584,l*.08,w*.48,.065,color);
      }
    }else if(bus){
      b(0,0,.646*h,.985*l,.99*w,.584*h,windowColor);
      b(0,0,.937*h,.99*l,w,.12*h,color);
      for(let i=0;i<8;i++) b((i-3.5)*l/8,0,.7*h,.126,w,.4*h,color);
    }else{
      b(-.13*l,0,.6*h,.726*l,w,.79*h,silver);
      for(let i=0;i<9;i++) b((i-6.3)*l*.073,0,.6*h,.03,w+.01,.77*h,0xa3b2bb);
      b(.366*l,0,.717*h,.25*l,.97*w,.31*h,windowColor);
      b(.366*l,0,.895*h,.25*l,.985*w,.1*h,0x28708c);
    }
    b(.501*l,0,h*.355,.05,.51*w,h*.17,0x252f36);
    for(const s of [-1,1]){
      const r=car ? .203*h : .149*h;
      for(const e of [-1,1]){
        b(e*l*.32,s*w*.435,r,2*r,.146*w,2*r,tire,0,"tire");
        b(e*l*.32,s*w*.516,r,r*1.16,.025,r*1.16,0xbbc9ce,0,"tire");
        b(e*l*.32,s*w*.525,r,r*.62,.026,r*.62,gray,0,"tire");
      }
      b(.492*l,s*w*.357,h*.472,.025*l,w*.217,h*.102,0xffefd1);
      b(-.492*l,s*w*.36,h*.472,.022*l,w*.224,h*.101,0xe64030);
      b(.495*l,0,h*.32,.11,.24*w,.12,silver);
      b(-.498*l,0,h*.348,.05,.24*w,.12,0xffd469);
    }
  }else if(cls==="traffic_cone"){
    b(0,0,.055,w,l,.10,tire);
    b(0,0,h*.51,w*.86,l*.86,.93*h,0xff712a,0,"cone");
    b(0,0,h*.555,w*.462,l*.462,.14*h,0xffefe0,0,"post");
  }else if(cls==="barrier"){
    b(0,0,h/2,l,w,h,0xc7caca,0,"cabin");
    for(let k=-1;k<=1;k++) b(k*l*.3,0,h*.74,.14,w*.92,h*.31,0xff8752);
  }else if(cls==="pedestrian"){
    b(0,0,h*.643,.38,.44,h*.39,0x317899);
    b(0,0,h*.897,.302,.299,.342,0xb8795d,0,"tree");
    b(.008,0,h*.965,.325,.32,.156,0x263244,0,"tree");
    for(const s of [-1,1]){
      b(s*.07,s*.1,h*.23,.145,.16,h*.46,tire,0,"block",-s*.2);
      b(-s*.096,s*.25,h*.628,.114,.14,h*.34,0x317899,0,"block",s*.38);
    }
  }else{
    for(const s of [-1,1]){
      b(s*l*.32,0,.317,.632,.152,.632,tire,0,"tire");
      b(s*l*.32,0,.317,.475,.159,.475,0x7d8c9b,0,"tire");
      b(s*.16*l,0,.54,.08,.12,.67,0xdd4a45,0,"block",-s*.81);
    }
    b(0,0,.695,.47,.21,.18,0xc8463e);
    b(.29*l,0,.885,.08,.48,.08,gray);
    b(0,0,.966,.29,.34,.516,0x273f63,0,"block",.26);
    b(.1,0,1.302,.275,.25,.275,amber,0,"tree");
  }
  group(0,0,0,0);
}
const material=new T.MeshLambertMaterial({});
const v = r => new T.Quaternion(r[1],r[2],r[3],r[0]);
export function render(scene,idx,actors,models) {
  buildTown(scene);
  actors.forEach(actor);
  const meshes=[];
  for(const [kind,items] of buckets){
    const mesh=new T.InstancedMesh(parts[kind],material,items.length);
    items.forEach(([matrix,color],i)=>{mesh.setMatrixAt(i,matrix);mesh.setColorAt(i,color);});
    mesh.castShadow=true;
    mesh.receiveShadow=true;
    world.add(mesh);
    meshes.push(mesh);
  }
  buckets.clear();
  const data=[];
  renderer.shadowMap.needsUpdate=true;
  const output=document.createElement("canvas");
  for(const {calibration,pose,width,height} of Object.values(models)){
    if(renderer.domElement.width!==width) renderer.setSize(width,height,false);
    const q=v(pose.rotation);
    camera.position.fromArray(calibration.translation).applyQuaternion(q).add(new T.Vector3(...pose.translation));
    camera.quaternion.copy(q).multiply(v(calibration.rotation)).multiply(new T.Quaternion(1,0,0,0));
    camera.fov=2*Math.atan(height/(2*calibration.camera_intrinsic[1][1]))*180/pi;
    camera.aspect=width/height;
    camera.near=.1;
    camera.far=180;
    camera.updateProjectionMatrix();
    sun.target.position.fromArray(pose.translation);
    sun.position.copy(sun.target.position).add(new T.Vector3(24,-31,46));
    renderer.render(world,camera);
    output.width=width;output.height=height;
    output.getContext("2d").drawImage(renderer.domElement,0,0);
    data.push(output.toDataURL("image/webp",.865));
  }
  meshes.forEach(mesh=>{world.remove(mesh);mesh.dispose();});
  return data;
}
