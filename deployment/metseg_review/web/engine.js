'use strict';
const Engine=(()=>{
const capacity=420*1024*1024, maxVox=50*1024*1024;
function requireOK(ok,msg){if(!ok)throw Error(msg)}
async function unpack(blob){
  requireOK(blob.size<=capacity,'File exceeds the 420 MiB limit.');
  const stream=blob.stream().pipeThrough(new DecompressionStream('gzip')),reader=stream.getReader();
  let size=0;const parts=[];
  for(;;){const {value,done}=await reader.read();if(done)break;size+=value.length;
    if(size>capacity){await reader.cancel();throw Error('Unpacked study exceeds 420 MiB.')}
    parts.push(value)}
  return new Uint8Array(await new Blob(parts).arrayBuffer())
}
function voi(v,mask) {
  const n=v.img.length, [w,h,d]=v.dims,s=w*h;
  let count=0,both=0,pred=0;
  for(let i=0;i<n;i++){count+=mask[i];if(v.pred){both+=mask[i]&v.pred[i];pred+=v.pred[i]}}
  return {volume:count*v.dv/1000,predVolume:v.pred?pred*v.dv/1000:null,dice:v.pred&&count+pred?2*both/(count+pred):null}
}
function components(v){
 const [w,h,d]=v.dims,s=w*h,a=v.gt.slice(),all=[],q=[];
 for(let i=0;i<a.length;i++){
  if(!a[i])continue;
  q.length=0;q.push(i);a[i]=0;let u=0,b=0,c=0;
  for(let j=0;j<q.length;j++){
    const t=q[j],x=t%w,y=Math.floor(t/w)%h,z=Math.floor(t/s);u+=x;b+=y;c+=z;
    for(let k=Math.max(0,z-1);k<=Math.min(d-1,z+1);k++)
     for(let l=Math.max(0,y-1);l<=Math.min(h-1,y+1);l++)
      for(let m=Math.max(0,x-1);m<=Math.min(w-1,x+1);m++){
       const p=k*s+l*w+m;if(a[p]){a[p]=0;q.push(p)}
      }
  }
  const N=q.length;let best=Infinity,xyz;
  for(let t of q){const x=t%w,y=Math.floor(t/w)%h,z=Math.floor(t/s),dist=(x-u/N)**2+(y-b/N)**2+(z-c/N)**2;
   if(dist<best){best=dist;xyz=[x,y,z]}}
  all.push({xyz,volume:N*v.dv/1000});requireOK(all.length<=5000,'Too many GT components.')
 }
 return all.sort((a,b)=>b.volume-a.volume).map((x,i)=>({...x,id:i+1}))
}
function parse(bytes){
 const header=new DataView(bytes.buffer,bytes.byteOffset,bytes.length).getUint32(0,true);
 requireOK(header>0&&header<65536&&header+4<bytes.length,'Invalid study header.');
 const obj=JSON.parse(new TextDecoder().decode(bytes.subarray(4,header+4)));
 requireOK(obj.format==='metseg-review-1'&&Array.isArray(obj.visits)&&[2,3].includes(obj.visits.length),'Choose a two- or three-visit .mscase package.');
 let off=4+header;
 function take(n){requireOK(off+n<=bytes.length,'Truncated study.');off+=n;return bytes.subarray(off-n,off)}
 const visits=obj.visits.map((m,i)=>{
  requireOK(Array.isArray(m.dims)&&m.dims.length===3&&m.dims.every(n=>Number.isInteger(n)&&n>1&&n<=1024),'Invalid grid.');
  requireOK(Array.isArray(m.spacing)&&m.spacing.length===3&&m.spacing.every(n=>Number.isFinite(n)&&n>=.05&&n<=20),'Invalid spacing.');
  requireOK(typeof m.prediction==='boolean'&&Number.isInteger(m.day)&&m.day>=0&&m.day<=1e5&&(!i?m.day===0:m.day>obj.visits[i-1].day),'Invalid visit information.');
  const n=m.dims.reduce((a,b)=>a*b);requireOK(n<=maxVox,'Study grid too large.');
  const v={dims:m.dims,spacing:m.spacing,day:m.day,dv:m.spacing.reduce((a,b)=>a*b),img:take(n),gt:take(n),pred:m.prediction?take(n):null};
  for(const a of [v.gt,v.pred])if(a)requireOK(!a.some(x=>x>1),'Masks must be binary.');
  v.lesions=components(v);Object.assign(v,voi(v,v.gt));return v
 });
 requireOK(off===bytes.length,'Unexpected study payload.');
 return {demo:false,visits}
}
function phantom(raw){
 requireOK(raw.length===8675641,'Reference could not be loaded.');
 const dims=[197,233,189],img=raw.subarray(352);
 const specs=[[60,150,91,[9,6.4,4.8]],[140,110,92,[5.3,6.2,6.6]],[74,78,78,[4.5,3.7,3.2]],[127,160,73,[0,0,3.9]]];
 const visits=[0,42,84].map((day,vi)=>{
  const v={img,atlas:true,dims,spacing:[1,1,1],dv:1,day,gt:new Uint8Array(img.length),pred:null,lesions:[]};
  specs.forEach(([cx,cy,cz,rad],j)=>{
    const r=rad[vi];if(!r)return;
    let count=0;
    for(let z=-12;z<=12;z++)for(let y=-12;y<=12;y++)for(let x=-12;x<=12;x++){
      if((x+.13*y)**2+(y/1.15)**2+(z/.89)**2<r*r*(1+.09*Math.cos(.6*y+.2*z)+.08*Math.sin(.45*x-.4*y))){
        v.gt[cx+x+197*(cy+y+233*(cz+z))]=1;count++
      }
    }
    v.lesions.push({xyz:[cx,cy,cz],volume:count/1000,id:j+1})
  });
  Object.assign(v,voi(v,v.gt));return v
 });
 return {demo:true,visits}
}
function project(v,axis,pos,layer,opacity){
 const [a,b]=[[1,2],[0,2],[0,1]][axis],D=v.dims,step=[1,D[0],D[0]*D[1]],w=D[a],h=D[b],buf=new Uint8ClampedArray(w*h*4);
 const gt=['gt','both'].includes(layer),pr=['pred','both'].includes(layer)&&v.pred;
 function contour(m,t,x,y){return !x||!y||x===w-1||y===h-1||!m[t-step[a]]||!m[t+step[a]]||!m[t-step[b]]||!m[t+step[b]]}
 for(let y=0;y<h;y++)for(let x=0;x<w;x++){
  const t=x*step[a]+y*step[b]+pos[axis]*step[axis],j=((h-y-1)*w+x)*4;
  const gray=v.atlas?Math.max(0,Math.min(255,(v.img[t]-74)*1.46)):v.img[t];
  const g=gt&&v.gt[t],p=pr&&v.pred[t];
  const color=g&&p?[255,239,176]:g?[58,242,196]:p?[255,151,79]:null;
  const alpha=color?((g&&contour(v.gt,t,x,y)||p&&contour(v.pred,t,x,y))?Math.min(1,opacity*2.3):opacity):0;
  for(let c=0;c<3;c++)buf[j+c]=color?gray*(1-alpha)+alpha*color[c]:gray;
  buf[j+3]=255
 }
 return {buf,w,h,a,b}
}
// Orthographic maximum intensity projection with a translucent surface and depth-independent masks.
function mip(v,angle,layer,opacity,tilt=.24){
 const [w,h,d]=v.dims,[sx,sy,sz]=v.spacing,N=370,szm=Math.max(w*sx,h*sy,d*sz),scale=N*.88/szm;
 const raw=new Uint8Array(N*N),seg=new Uint8Array(N*N),depth=new Float32Array(N*N).fill(-1e5),buf=new Uint8ClampedArray(N*N*4);
 const ca=Math.cos(angle),sa=Math.sin(angle),ct=Math.cos(tilt),st=Math.sin(tilt);
 const delta=Math.max(1,Math.floor(Math.cbrt(v.img.length/9000000)));
 const gt=['gt','both'].includes(layer),pr=['pred','both'].includes(layer)&&v.pred;
 for(let z=0;z<d;z++)for(let y=0;y<h;y++){
   const base=(z*h+y)*w,Y=(y-h/2)*sy,Z=(z-d/2)*sz,skip=y%delta||z%delta;
   for(let x=0;x<w;x++){
     const t=base+x,g=v.img[t],m=(gt&&v.gt[t]?1:0)|(pr&&v.pred[t]?2:0);
     if(!m&&(g<40||skip||x%delta))continue;
     const X=(x-w/2)*sx,Q=X*sa+Y*ca,U=X*ca-Y*sa,V=Z*ct+Q*st,W=Z*st-Q*ct;
     const u=Math.round(N/2+U*scale),r=Math.round(N/2-V*scale);
     if(u<1||u>=N-1||r<1||r>=N-1)continue;
     const n=r*N+u;
     for(let index=0;index<4;index++){const k=n+(index&1)+(index>1?N:0);
       if(g>raw[k])raw[k]=g;if(g>(v.atlas?140:85)&&W>depth[k])depth[k]=W;seg[k]|=m
     }
   }
 }
 for(let i=N;i<N*N-N;i++){
  const z=depth[i],gx=depth[i+1]-depth[i-1],gy=depth[i+N]-depth[i-N];
  const shade=z< -999?0:Math.max(0,(2-gx*.5-gy*.65)/Math.hypot(2,gx,gy));
  const b=raw[i]*(.12+.27*shade+.12*Math.max(0,z/szm)),col=[[0,0,0],[72,239,195],[255,148,72],[255,230,156]][seg[i]],a=seg[i]?Math.min(1,opacity*2):0;
  for(let c=0;c<3;c++)buf[4*i+c]=b*(.85+.085*c)*(1-a)+col[c]*a;buf[4*i+3]=255
 }
 return {buf,w:N,h:N}
}
return {unpack,phantom,parse,project,mip,components,voi}
})();
if(typeof module!=='undefined')module.exports=Engine;
