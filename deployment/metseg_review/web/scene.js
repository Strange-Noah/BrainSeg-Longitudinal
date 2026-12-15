// Surface points in physical RAS space. Only the two visible visits need raster buffers.
'use strict';
const Scene=(()=>{
 const cache=new WeakMap(),masks=new WeakMap(),frames=new Map();
 function surface(v,mask=null){
  const data=mask||v.img,table=mask?masks:cache;
  if(table.has(data))return table.get(data);
  const [w,h,d]=v.dims,[sx,sy,sz]=v.spacing,s=w*h,level=mask?1:v.atlas?149:83;
  const list=[],step=mask?1:Math.max(1,Math.floor(Math.cbrt(data.length/7500000)));
  for(let z=0;z<d;z+=step)for(let y=0;y<h;y+=step){
   const off=z*s+y*w;
   for(let x=0;x<w;x+=step){
    const i=off+x;
    if(data[i]<level)continue;
    if(x>=step&&x<w-step&&y>=step&&y<h-step&&z>=step&&z<d-step&&
     data[i-step]>=level&&data[i+step]>=level&&data[i-w*step]>=level&&data[i+w*step]>=level&&data[i-s*step]>=level&&data[i+s*step]>=level)continue;
    list.push((x-(w-1)/2)*sx,(y-(h-1)/2)*sy,(z-(d-1)/2)*sz);
   }
  }
  const a=new Float32Array(list);a.step=step;table.set(data,a);return a
 }
 function view(v,yaw,pitch,N){
  const dims=v.dims,sp=v.spacing,C=Math.cos(yaw),S=Math.sin(yaw),T=Math.cos(pitch),U=Math.sin(pitch);
  const span=Math.max(...dims.map((n,i)=>n*sp[i]))*(v.atlas?.85:1.15),zoom=N/span;
  const shift=v.atlas?-13:0;
  function project(x,y,z){
   const q=x*S+y*C,p=(z-shift)*U-q*T,mag=zoom/(1-p/(span*3));
   return [N/2+(x*C-y*S)*mag,N/2-((z-shift)*T+q*U)*mag,p]
  }
  const point=p=>project(...p.map((n,i)=>(n-(dims[i]-1)/2)*sp[i]));
  function raster(a){
   const zbuf=new Float32Array(N*N).fill(-1e6);
   const stride=N<270&&a.length>150000?Math.ceil(a.length/135000):1;
   const rad=Math.min(6,Math.max(1,Math.ceil(.66*zoom*Math.max(...sp)*a.step*Math.sqrt(stride))));
   const mid=N*.5,inv=1/(span*3);
   for(let j=0;j<a.length;j+=3*stride){
    const x=a[j],y=a[j+1],z=a[j+2]-shift,q=x*S+y*C,p=z*U-q*T;
    const m=zoom/(1-p*inv),u=Math.round(mid+(x*C-y*S)*m),b=Math.round(mid-(z*T+q*U)*m);
    if(u<rad||u>=N-rad||b<rad||b>=N-rad)continue;
    for(let l=-rad;l<=rad;l++){
     const row=(b+l)*N+u;
     for(let k=row-rad;k<=row+rad;k++)if(p>zbuf[k])zbuf[k]=p
    }
   }
   return zbuf
  }
  return {project,point,raster,N,span,zoom}
 }
 // A smoothed depth gradient shades the front surface. Lesions retain their own z-buffer.
 function light(d,i,n,gain){
  let a=d[i-2],b=d[i+2],c=d[i-2*n],e=d[i+2*n];
  const dx=(b-a)*gain,dy=(e-c)*gain;
  return Math.max(0,(.72+.45*dx+.56*dy)/Math.sqrt(1+dx*dx+dy*dy))
 }
 function anatomy(v,yaw,pitch,N){
  const k=[yaw,pitch,N].join('/'),old=frames.get(v.img);
  if(old?.k===k)return old;
  const cam=view(v,yaw,pitch,N),d=cam.raster(surface(v)),rgba=new Uint8ClampedArray(N*N*4);
  for(let i=0;i<d.length;i++){
   const j=i*4;rgba[j+3]=255;
   if(d[i]<-1e5){rgba[j]=5;rgba[j+1]=9;rgba[j+2]=14;continue}
   const L=light(d,i,N,.25*cam.zoom)||0;
   const val=(30+97*L)*(1+Math.min(.5,d[i]/cam.span)*.84);
   rgba[j]=val*.72;rgba[j+1]=val*.88;rgba[j+2]=val+5
  }
  const frame={k,cam,d,rgba};if(frames.size>2)frames.clear();frames.set(v.img,frame);return frame
 }
 function render(v,yaw,pitch,N,layer,opacity,ghost){
  const {cam,d,rgba}=anatomy(v,yaw,pitch,N),buf=rgba.slice();
  const g=layer==='gt'||layer==='both',p=(layer==='pred'||layer==='both')&&v.pred;
  const raster=m=>cam.raster(surface(v,m)),gt=g?raster(v.gt):null,pr=p?raster(v.pred):null;
  const outer=ghost&&g?raster(ghost.gt):null,extra=ghost&&p?raster(ghost.pred):null;
  const edge=(a,i)=>a&&a[i]>-1e5&&(a[i-1]<-1e5||a[i+1]<-1e5||a[i+N]<-1e5||a[i-N]<-1e5);
  const palette=[[0,0,0],[51,249,192],[255,160,79],[255,237,158]];
  for(let i=N;i<N*N-N;i++){
   const a=gt?gt[i]:-1e6,b=pr?pr[i]:-1e6,z=Math.max(a,b),j=i*4;
   if(z>-1e5){
    const color=palette[a===b?3:a>b?1:2],sh=.54+.56*light(a>b?gt:pr,i,N,.28*cam.zoom);
    const depth=Math.max(0,d[i]-z)/cam.span,mix=Math.min(1,opacity*1.74);
    for(let c=0;c<3;c++)buf[j+c]=buf[j+c]*(1-mix)+mix*(color[c]*sh*(1-.35*depth)+12)
   }
   if(edge(outer,i)||edge(extra,i)){
    for(const t of [j,j+4,j+4*N]){buf[t]=213;buf[t+1]=166;buf[t+2]=255}
   }else if((outer?.[i]>-1e5||extra?.[i]>-1e5)&&z<-1e5){
    buf[j]=buf[j]*.7+65;buf[j+1]=buf[j+1]*.7+46;buf[j+2]=buf[j+2]*.7+76
   }
  }
  return {buf,cam}
 }
 return {render,view,surface,clear:()=>frames.clear()}
})();
if(typeof module!=='undefined')module.exports=Scene;
