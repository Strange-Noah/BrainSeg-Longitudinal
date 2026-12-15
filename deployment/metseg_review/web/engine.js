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
 requireOK(obj.format==='metseg-review-1'&&Array.isArray(obj.visits)&&obj.visits.length>=2&&obj.visits.length<=8,'Choose a 2–8 visit .mscase package.');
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
 const registered=obj.registered===true;
 if(registered)requireOK(visits.every(v=>v.dims.every((n,j)=>n===visits[0].dims[j]&&Math.abs(v.spacing[j]-visits[0].spacing[j])<1e-5)),'Different registered grids');
 return {demo:false,registered,visits}
}
function phantom(raw,caseID=0){
 requireOK(raw.length===8675641,'Reference could not be loaded.');
 const dims=[197,233,189],img=raw.subarray(352);
 const specs=[[[60,150,91,[9,6.4,4.8,3.8,3.2]],[140,110,92,[5.3,6.2,6.6,7.4,8.2]],[74,78,78,[4.5,3.7,3.2,2.8,2.3]],[127,160,73,[0,0,3.9,4.6,5.8]]],
 [[98,80,105,[10,8,6,4,2]],[62,121,80,[7,5,4,3,1.4]]],
 [[143,113,107,[4,6,6.8,8,9]],[72,137,79,[0,3.5,4,5,6]],[95,62,82,[0,0,0,3,4.2]]]][caseID];
 const visits=[0,42,84,126,168].map((day,vi)=>{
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
 return {demo:true,registered:true,caseID,visits}
}
function project(v,axis,pos,layer,opacity,ghost=null){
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
  if(ghost&&((gt&&ghost.gt[t]&&contour(ghost.gt,t,x,y))||(pr&&ghost.pred[t]&&contour(ghost.pred,t,x,y)))){
   buf[j]=211;buf[j+1]=168;buf[j+2]=255
  }
  buf[j+3]=255
 }
 return {buf,w,h,a,b}
}
return {unpack,phantom,parse,project,components,voi}
})();
if(typeof module!=='undefined')module.exports=Engine;
