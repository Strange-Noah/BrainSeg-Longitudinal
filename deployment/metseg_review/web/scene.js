'use strict';
// Orthographic camera in physical RAS coordinates. All layers use the same 3D transform.
const Scene=(()=>{
 const frames=new Map(),blocks=new WeakMap();
 function view(v,yaw,pitch,N){
  const dims=v.dims,sp=v.spacing,C=Math.cos(yaw),S=Math.sin(yaw),T=Math.cos(pitch),U=Math.sin(pitch);
  const span=v.atlas?232:Math.hypot(...dims.map((n,i)=>n*sp[i]))*1.02,zoom=N/span;
  const mid=dims.map((n,i)=>(n-1)/2+(v.atlas&&i===2?-14:0));
  const right=[C,-S,0],up=[S*U,C*U,T],near=[S*T*-1,-C*T,U];
  function point(p){
   const x=(p[0]-mid[0])*sp[0],y=(p[1]-mid[1])*sp[1],z=(p[2]-mid[2])*sp[2];
   return [N*.5+zoom*(x*C-y*S),N*.5-zoom*(z*T+(x*S+y*C)*U),z*U-(x*S+y*C)*T]
  }
  const du=right.map((n,i)=>n/(zoom*sp[i])),dv=up.map((n,i)=>-n/(zoom*sp[i])),dr=near.map((n,i)=>n/sp[i]);
  return {N,span,zoom,mid,point,du,dv,dr}
 }
 function sample(data,x,y,z,w,h,d,s){
  if(x<0||x>=w-1||y<0||y>=h-1||z<0||z>=d-1)return 0;
  const i=x|0,j=y|0,k=z|0,u=x-i,t=y-j,r=z-k,a=i+j*w+k*s,b=a+w,c=a+s,e=c+w;
  return ((data[a]*(1-u)+data[a+1]*u)*(1-t)+(data[b]*(1-u)+data[b+1]*u)*t)*(1-r)+
         ((data[c]*(1-u)+data[c+1]*u)*(1-t)+(data[e]*(1-u)+data[e+1]*u)*t)*r
 }
 // Accumulate eight intensity bands along each ray. Internal transitions remain visible.
 function anatomy(v,cam,key){
  const old=frames.get(v.img);if(old?.key===key)return old.rgba;
  const {N,span,du,dv,dr,mid}=cam,[w,h,d]=v.dims,s=w*h,img=v.img;
  const rgba=new Uint8ClampedArray(N*N*4);
  const steps=N<220?64:104,ds=span/steps;
  const dx=-dr[0]*ds,dy=-dr[1]*ds,dz=-dr[2]*ds;
  const low=v.atlas?84:18,gain=8/(v.atlas?153:238);
  for(let j=0;j<N;j++){
   const m=j+.5-N/2,rx=mid[0]+dv[0]*m+dr[0]*span*.5,ry=mid[1]+dv[1]*m+dr[1]*span*.5,rz=mid[2]+dv[2]*m+dr[2]*span*.5;
   for(let i=0;i<N;i++){
    const n=i+.5-N/2,idx=4*(j*N+i);
    let x=rx+n*du[0],y=ry+n*du[1],z=rz+n*du[2],prev=0,light=0,trans=1;
    for(let k=0;k<steps;k++,x+=dx,y+=dy,z+=dz){
     const f=Math.max(0,Math.min(8,(sample(img,x,y,z,w,h,d,s)-low)*gain));
     if(f>0||prev>0){
      const change=Math.abs(f-prev),a=Math.min(.6,change*.058+f*.00058*ds);
      light+=trans*a*(.16+.84*Math.max(f,prev)/8)*(1.28-.64*k/steps);
      trans*=1-a
     }
     prev=f
    }
    rgba[idx]=5+light*184;rgba[idx+1]=9+light*196;rgba[idx+2]=14+light*207;rgba[idx+3]=255
   }
  }
  if(frames.size>=2&&!old)frames.clear();frames.set(v.img,{key,rgba});return rgba
 }
 // Empty-space skipping. Project tight bounds of occupied voxel blocks to tight ray intervals.
 function occupied(mask,v){
  if(blocks.has(mask))return blocks.get(mask);
  const [w,h]=v.dims,s=w*h,seen=new Map();
  for(let i=0;i<mask.length;i++)if(mask[i]){
   const x=i%w,y=(i/w|0)%h,z=i/s|0,key=(x>>2)+((y>>2)<<8)+((z>>2)<<16);
   const box=seen.get(key);
   if(!box)seen.set(key,[x-1,y-1,z-1,x+1,y+1,z+1]);
   else{
    box[0]=Math.min(box[0],x-1);box[1]=Math.min(box[1],y-1);
    box[3]=Math.max(box[3],x+1);box[4]=Math.max(box[4],y+1);box[5]=z+1
   }
  }
  const result=Array.from(seen.values());
  blocks.set(mask,result);return result
 }
 function intervals(cam,v,arrays){
  const {N,point}=cam,min=new Float32Array(N*N).fill(Infinity),max=new Float32Array(N*N).fill(-Infinity);
  const used=[];
  for(const mask of arrays)if(mask)for(const [x,y,z,X,Y,Z] of occupied(mask,v)){
   let x0=N,y0=N,x1=0,y1=0,z0=Infinity,z1=-Infinity;
   for(let k=0;k<8;k++){
    const [u,t,r]=point([k&1?X:x,k&2?Y:y,k&4?Z:z]);
    x0=Math.min(x0,u);x1=Math.max(x1,u);y0=Math.min(y0,t);y1=Math.max(y1,t);z0=Math.min(z0,r);z1=Math.max(z1,r)
   }
   for(let j=Math.max(0,Math.floor(y0));j<Math.min(N,y1);j++)
    for(let i=Math.max(0,Math.floor(x0));i<Math.min(N,x1);i++){
     const a=j*N+i;if(max[a]===-Infinity)used.push(a);
     min[a]=Math.min(min[a],z0);max[a]=Math.max(max[a],z1)
    }
  }
  return {min,max,used}
 }
 function maskValue(data,x,y,z,w,h,d,s){
  if(!data)return 0;
  if(x>=0&&x<w-1&&y>=0&&y<h-1&&z>=0&&z<d-1)return sample(data,x,y,z,w,h,d,s);
  if(x<-.5||y<-.5||z<-.5||x>=w-.5||y>=h-.5||z>=d-.5)return 0;
  return data[Math.round(x)+w*Math.round(y)+s*Math.round(z)]
 }
 // Integrate registered masks together in ray order, including nested and disjoint volumes.
 // Ghost is a separate, translucent emissive medium. It never alters either source mask.
 function layers(v,cam,layer,opacity,ghost,ghostAlpha=.68){
  const {N,span,du,dv,dr,mid}=cam,[w,h,d]=v.dims,s=w*h;
  const gt=layer==='gt'||layer==='both',pr=layer==='pred'||layer==='both';
  if(!ghostAlpha)ghost=null;
  const G=gt?v.gt:null,P=pr?v.pred:null,A=gt&&ghost?ghost.gt:null,B=pr&&ghost?ghost.pred:null;
  const rgba=new Uint8ClampedArray(N*N*4);
  if(!gt&&!pr)return rgba;
  const {min,max,used}=intervals(cam,v,[G,P,A,B]);
  const ds=.48/Math.max(...dr.map(Math.abs)),dx=-dr[0]*ds,dy=-dr[1]*ds,dz=-dr[2]*ds;
  const density=ds/Math.min(...v.spacing);
  // Two independent front-depth fields retain the relief of a smaller nested volume.
  const z1=new Float32Array(N*N).fill(-Infinity),z2=new Float32Array(N*N).fill(-Infinity);
  const violet=new Float32Array(N*N);
  for(const index of used){
   const i=index%N+.5-N/2,j=Math.floor(index/N)+.5-N/2;
   const start=Math.ceil(max[index]/ds)*ds;
   let x=mid[0]+du[0]*i+dv[0]*j+dr[0]*start,y=mid[1]+du[1]*i+dv[1]*j+dr[1]*start,z=mid[2]+du[2]*i+dv[2]*j+dr[2]*start;
   let r=0,g=0,b=0,trans=1,last=0,past=0;
   for(let t=start;t>=min[index]-ds&&trans>.016;t-=ds,x+=dx,y+=dy,z+=dz){
    const a=maskValue(G,x,y,z,w,h,d,s),p=maskValue(P,x,y,z,w,h,d,s);
    const next=Math.max(maskValue(A,x,y,z,w,h,d,s),maskValue(B,x,y,z,w,h,d,s));
    const current=Math.max(a,p);
    if(current+next+last+past===0)continue;
    if(current>.30&&z1[index]===-Infinity)z1[index]=t;
    if(next>.30&&z2[index]===-Infinity)z2[index]=t;
    const solid=opacity*(.114*density*current+.36*Math.abs(current-last));
    const fog=ghostAlpha*(.131*density*next+.64*Math.abs(next-past));
    const tau=solid+fog;
    if(tau>.0001){
     const alpha=1-Math.exp(-tau),f=trans*alpha/tau;
     const u=f*solid*(.98+.35*t/span+.22*Math.max(0,current-last)),q=f*fog*(1+.35*t/span+.29*Math.max(0,next-past));
     const both=a>.36&&p>.36,orange=p>a;
     r+=u*(orange||both?255:43)+q*204;g+=u*(both?235:orange?144:251)+q*130;b+=u*(both?156:orange?68:189)+q*255;
     violet[index]+=f*fog;trans*=1-alpha
    }
    last=current;past=next
   }
   if(trans>=1)continue;
   const off=4*index,alpha=1-trans;
   rgba[off]=r/alpha;rgba[off+1]=g/alpha;rgba[off+2]=b/alpha;rgba[off+3]=255*alpha
  }
  // Central differences in millimetres. Sample across roughly one voxel to avoid stair-step normals.
  const radius=Math.max(1,Math.round(cam.zoom*Math.min(...v.spacing)*1.12)),row=N*radius;
  const offset=Math.max(1,Math.round(radius/2));
  function shade(z,i){
   const center=z[i];if(!Number.isFinite(center))return .82;
   function at(j){return Number.isFinite(z[j])?z[j]:center-1.7*radius/cam.zoom}
   const a=i-radius,b=i+radius,c=i-row,e=i+row,dh=offset*N,f=cam.zoom/(6*radius);
   const dx=f*(at(b)+at(b+dh)+at(b-dh)-at(a)-at(a+dh)-at(a-dh));
   const dy=f*(at(e)+at(e+offset)+at(e-offset)-at(c)-at(c+offset)-at(c-offset));
   const light=Math.max(0,(.74+.41*dx+.54*dy)/Math.sqrt(1+dx*dx+dy*dy));
   return .47+.66*light+.12*Math.pow(light,10)
  }
  for(const i of used){
   const j=i*4;if(!rgba[j+3])continue;
   const ratio=violet[i]*255/rgba[j+3];
   const k=Math.min(1,ratio*1.32),L=(1-k)*shade(z1,i)+k*shade(z2,i);
   // Accentuate the later mask even where it is enclosed by the earlier one.
   const tint=Math.min(.72,Math.max(0,ratio*(1-ratio)*2.1));
   rgba[j]=L*(rgba[j]*(1-tint)+206*tint);
   rgba[j+1]=L*(rgba[j+1]*(1-tint)+91*tint);
   rgba[j+2]=L*(rgba[j+2]*(1-tint)+255*tint);
  }
  return rgba
 }
 function render(v,yaw,pitch,N,layer,opacity,ghost){
  const cam=view(v,yaw,pitch,N),buf=anatomy(v,cam,[yaw,pitch,N].join('/')).slice();
  if(layer!=='none'){
   const a=layers(v,cam,layer,opacity,ghost);
   for(let i=0;i<buf.length;i+=4)if(a[i+3])for(let j=0;j<3;j++)buf[i+j]+=(a[i+j]-buf[i+j])*a[i+3]/255
  }
  return {buf,cam}
 }
 return {view,anatomy,layers,render,clear:()=>frames.clear()}
})();
if(typeof module!=='undefined')module.exports=Scene;
