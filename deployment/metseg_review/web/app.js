'use strict';
const $=s=>document.getElementById(s);
let study,visits,first=0,last=1,axis=2,coords,focus=1,chosen=null,cross=true,linked=true,angle=.42,tilt=.24,template=null,drawID=0;
const names=Array.from({length:8},(_,i)=>i?'Follow-up '+i:'Baseline'),axes=['Sagittal','Coronal','Axial','3D projection'];
const strokes={info:'M10 9V14 M10 6V6.4 M18 10A8 8 0 1 1 2 10A8 8 0 1 1 18 10',folder:'M2 16V4H8L10 6H18V16Z M2 9H18',full:'M3 7V3H7 M13 3H17V7 M3 13V17H7 M13 17H17V13',reset:'M3 3V8H8 M3.3 8A7 7 0 1 1 4 14',cross:'M10 1V6 M1 10H6 M10 14V19 M14 10H19 M16.5 10A6.5 6.5 0 1 1 3.5 10A6.5 6.5 0 1 1 16.5 10',link:'M8 12L12 8 M8 6L11 3A4.2 4.2 0 0 1 17 9L14 12 M12 14L9 17A4.2 4.2 0 0 1 3 11L6 8',box:'M10 1.5L18 6V14L10 18.5L2 14V6Z M2 6L10 10.5L18 6 M10 10.5V18.5'};
for(const b of document.querySelectorAll('[data-icon]')){
 const c=document.createElement('canvas');c.width=c.height=60;b.prepend(c);
 const g=c.getContext('2d');g.scale(3,3);g.strokeStyle=b.id==='open'?'#07332d':'#c1d4dc';g.lineWidth=1.6;g.lineCap=g.lineJoin='round';g.stroke(new Path2D(strokes[b.dataset.icon]))
}
const setActive=(b,on)=>b.setAttribute('aria-pressed',String(on));
const dec=x=>x==null?'—':x>0&&x<.01?x.toFixed(3):x.toFixed(2),diff=(x,y)=>x==null||y==null||!y?'—':((x>y?'+':'')+((x/y-1)*100).toFixed(1)+'%').replace('-','−');
const volume=(v)=>$('layer').value==='pred'?v.predVolume:v.volume;
const posOf=(v,id)=>v.lesions.find(a=>a.id===id);
const center=v=>v.dims.map(x=>Math.floor(x/2));
const ids=()=>[first,last];
let selected=1,showPlane=true,ghost=true,spin=false,drag=null,turn=0,spinTime=0,frames=0,local=[],caseNumber=0,waiting=0;
const cases=['Mixed response','Regression','Progression'];
const phantom=i=>Engine.phantom(template,i);
const planeOrder=[2,1,0];
function options(){
 $('study').innerHTML=[...cases,...local.map((_,i)=>'Study '+(i+1))].map((s,i)=>'<option value="'+i+'">'+(i<3?'0'+(i+1)+' · ':'')+s+'</option>').join('');
 $('study').value=caseNumber
}
async function switchCase(i){
 const ticket=++waiting;
 try{
  $('loading').textContent='Loading study…';$('loading').hidden=false;
  const obj=i<3?phantom(i):Engine.parse(await Engine.unpack(local[i-3]));
  if(ticket!==waiting)return;
  caseNumber=i;changeCase(obj)
 }catch(e){options();modal('Unable to open study','<p>Check the package, masks and visit order.</p>')}
 finally{if(ticket===waiting)$('loading').hidden=true}
}
$('study').onchange=ev=>switchCase(+ev.target.value);
function changeCase(obj){
 Scene.clear();study=obj;visits=obj.visits;selected=last=1;first=0;options();
 $('synthetic').textContent=obj.demo?'Synthetic GT':'Local study';
 $('origin').textContent=obj.demo?'MNI152 T1 atlas · Simulated lesions':obj.registered?'T1c · Declared shared space':'T1c · Independent visit grids';
 reset()
}
function reset(){
 stopSpin();axis=2;chosen=null;cross=true;focus=1;linked=ghost=study.registered;showPlane=true;angle=.59;tilt=.39;
 coords=visits.map(v=>v.lesions[0]?.xyz.slice()||center(v));
 if(linked)coords[first]=coords[last].slice();
 detail=false;$('brain').value=68;$('ghostAlpha').value=76;$('opacity').value=76;$('layer').value='gt';refresh()
}
function switchPair(i){
 selected=i;last=Math.max(1,i);first=last-1;chosen=null;focus=1;
 if(linked)coords[first]=coords[last].slice();
 refresh()
}
function refresh(){
 $('timeline').innerHTML=visits.map((v,i)=>(i?'<span class="connector"></span>':'')+'<button data-visit="'+i+'" class="'+(ids().includes(i)?'active ':'')+(i===selected?'current':'')+'" aria-pressed="'+(i===selected)+'" title="'+names[i]+'"><span><b>D'+v.day+'</b><small>'+(i?'Visit '+(i+1):'Baseline')+'</small></span></button>').join('');
 for(const b of $('timeline').querySelectorAll('button'))b.onclick=()=>switchPair(+b.dataset.visit);
 const had=$('layer').value;
 $('layer').innerHTML='<option value="gt">Ground truth</option>'+(ids().every(i=>visits[i].pred)?'<option value="pred">MetSeg</option><option value="both">GT + MetSeg</option>':'')+'<option value="none">Image only</option>';
 if([...$('layer').options].some(x=>x.value===had))$('layer').value=had;
 $('panes').innerHTML='';drag=null;
 ids().forEach((vi,k)=>{
  const v=visits[vi],pane=document.createElement('section');pane.className='pane';pane.id='pane'+k;
  pane.innerHTML='<div class="panehead">'+(k?'Current':'Previous')+' · D'+v.day+'<small>'+names[vi]+'</small><span class="vol"></span></div><div class="stage"><canvas tabindex="0" aria-label="Rotate '+names[vi]+'"></canvas><span class="hint">Drag to rotate</span><span class="depth"></span></div><div class="cuts">'+planeOrder.map(a=>'<div class="cut"><div>'+axes[a]+'<span></span></div><canvas tabindex="0" aria-label="'+names[vi]+' '+axes[a]+'"></canvas></div>').join('')+'</div>';
  $('panes').appendChild(pane);
  const c=pane.querySelector('canvas');
  c.onpointerdown=ev=>{stopSpin();c.setPointerCapture(ev.pointerId);drag=[ev.clientX,ev.clientY,0]};
  c.onpointermove=ev=>{
   if(!drag||!c.hasPointerCapture(ev.pointerId))return;
   const dx=ev.clientX-drag[0],dy=ev.clientY-drag[1];angle+=dx*.012;tilt=Math.max(-1.46,Math.min(1.46,tilt+dy*.01));
   drag=[ev.clientX,ev.clientY,drag[2]+Math.abs(dx)+Math.abs(dy)];turnFrame()
  };
  c.onpointerup=ev=>{
   if(drag&&drag[2]<5&&study.demo){
    const r=c.getBoundingClientRect(),items=(c.hits||[]).map(([x,y,id])=>[Math.hypot(x+r.left-ev.clientX,y+r.top-ev.clientY),id]).sort((a,b)=>a[0]-b[0]);
    if(items[0]?.[0]<18)selectLesion(items[0][1])
   }
   drag=null;turnFrame()
  };
  c.onlostpointercapture=c.onpointercancel=()=>{drag=null;turnFrame()};
  c.onkeydown=ev=>{if(ev.key.startsWith('Arrow')){ev.preventDefault();angle+=ev.key==='ArrowLeft'?-.12:ev.key==='ArrowRight'?.12:0;tilt=Math.max(-1.46,Math.min(1.46,tilt+(ev.key==='ArrowUp'?.1:ev.key==='ArrowDown'?-.1:0)));turnFrame()}};
  pane.querySelectorAll('.cut').forEach((cell,j)=>{
   const a=planeOrder[j],el=cell.querySelector('canvas');
   const activate=()=>{axis=a;focus=k};
   cell.firstChild.onclick=()=>{activate();draw()};
   el.onwheel=ev=>{ev.preventDefault();activate();step(Math.sign(ev.deltaY))};
   el.onkeydown=ev=>{if(ev.key.startsWith('Arrow')){ev.preventDefault();activate();step(['ArrowLeft','ArrowDown'].includes(ev.key)?-1:1)}};
   el.onpointerdown=ev=>{activate();el.setPointerCapture(ev.pointerId);pick(ev,el,vi);draw()};
   el.onpointermove=ev=>{if(el.hasPointerCapture(ev.pointerId))pick(ev,el,vi)}
  })
 });
 controls();summary();draw()
}
function controls(){
 const l=$('layer').value;
 $('sync').disabled=!study.registered;$('sync').title=study.registered?'Link both crosshairs':'Registration required';
 $('ghost').disabled=!study.registered||l==='none';
 $('ghost').title=study.registered?'3D volume of the later mask inside the previous scan':'Registration required';
 for(const [b,on] of [['ghost',ghost&&!$('ghost').disabled],['cross',cross],['sync',linked],['plane',showPlane],['spin',spin]])setActive($(b),on);
 $('legend').innerHTML=l==='none'?'Image only':(l==='pred'?'':'<span class="legendItem"><i class="swatch"></i>GT · ET</span>')+(['both','pred'].includes(l)?'<span class="legendItem"><i class="swatch" style="background:#ff974f"></i>MetSeg</span>':'')+(l==='both'?'<span class="legendItem"><i class="swatch" style="background:#ffefb0"></i>Overlap</span>':'')+(ghost?'<span class="legendItem"><i class="swatch" style="background:#d4a7ff"></i>D'+visits[last].day+' ghost</span>':'');
 setActive($('detail'),detail);
 $('ghostLevel').hidden=!ghost||$('ghost').disabled;
 range($('brain'));range($('ghostAlpha'));
 $('opacityLabel').hidden=l==='none';$('clear').hidden=chosen===null||!study.demo;
}
const later=k=>!k&&ghost&&study.registered&&$('layer').value!=='none'?visits[last]:null;
function range(el){el.style.setProperty('--pos',(el.value-el.min)/(el.max-el.min)*100+'%')}
function draw(){if(!drawID)drawID=requestAnimationFrame(()=>{drawID=0;paint()})}
function raster(canvas,w,h,buf){
 const t=canvas.tmp||(canvas.tmp=document.createElement('canvas'));
 if(t.width!==w||t.height!==h){t.width=w;t.height=h}
 t.getContext('2d').putImageData(new ImageData(buf,w,h),0,0);return t
}
function ctx(c){
 const W=c.clientWidth,H=c.clientHeight,r=(spin||drag)&&c.closest('.stage')?Math.min(1,320/H):Math.min(devicePixelRatio,2);
 if(c.width!==Math.round(W*r)||c.height!==Math.round(H*r)){c.width=Math.round(W*r);c.height=Math.round(H*r)}
 const g=c.getContext('2d',{alpha:false,willReadFrequently:true});g.setTransform(r,0,0,r,0,0);g.fillStyle=c.closest('.stage')?'#05090e':'#000';g.fillRect(0,0,W,H);return [g,W,H]
}
function paint(){
 const i=ids()[focus],slider=$('slider'),l=$('layer').value;
 slider.min=1;slider.max=visits[i].dims[axis];slider.value=coords[i][axis]+1;
 $('scrub').firstElementChild.textContent=axes[axis];$('position').textContent=slider.value+' / '+slider.max;
 $('pct').textContent=$('opacity').value+'%';range(slider);range($('opacity'));
 $('prev').disabled=slider.value===slider.min;$('next').disabled=slider.value===slider.max;
 ids().forEach((vi,k)=>{
  const v=visits[vi],p=coords[vi],pane=$('pane'+k);
  pane.querySelector('.vol').textContent=l==='both'?'Dice '+(v.dice?.toFixed(3)??'—'):dec(volume(v))+' mL';
  pane.querySelectorAll('.cut').forEach((el,j)=>{
   const ax=planeOrder[j],c=el.querySelector('canvas'),[g,W,H]=ctx(c);
   el.style.setProperty('--guide',planeColors[ax]);el.classList.toggle('active',ax===axis&&(linked||focus===k));el.querySelector('span').textContent=p[ax]+1;
   const key=[p[ax],l,$('opacity').value,!!later(k)].join('/');
   if(key!==c.key){c.key=key;c.data=Engine.project(v,ax,p,l,+$('opacity').value/100,later(k));raster(c,c.data.w,c.data.h,c.data.buf)}
   const {w,h,a,b}=c.data,sx=v.spacing[a],sy=v.spacing[b],scale=Math.min(W/(w*sx),H/(h*sy))*(v.atlas?1.15:1);
   const iw=w*scale*sx,ih=h*scale*sy,x=(W-iw)/2,y=(H-ih)/2;
   g.drawImage(c.tmp,x,y,iw,ih);c.box={x,y,iw,ih,a,b,w,h};
   const X=x+(p[a]+.5)*iw/w,Y=y+(h-p[b]-.5)*ih/h;
   if(cross){
    g.lineWidth=.9;g.beginPath();
    for(const [u,t,r,m] of [[X,3,X,Y-9],[X,Y+9,X,H-3],[3,Y,X-9,Y],[X+9,Y,W-3,Y]]){g.beginPath();g.strokeStyle=planeColors[u===r?a:b]+'c9';g.moveTo(u,t);g.lineTo(r,m);g.stroke()}
   }
   g.fillStyle='#b6c7d6';g.font='10px monospace';g.fillText(ax?'L':'P',4,12);g.fillText(ax?'R':'A',W-11,12)
  });
 });
 paint3D()
}
function turnFrame(){if(measure.busy)return;if(!turn)turn=requestAnimationFrame(ts=>{
 turn=0;
 if(spin){
  if(!spinTime){spinTime=ts;frames=0}else{angle+=Math.min(80,ts-lastTime)*.00065;frames++}
  lastTime=ts;
  if(ts-spinTime>=1000){$('rate').textContent=Math.round(frames*1000/(ts-spinTime))+' fps';frames=0;spinTime=ts}
 }
 paint3D();if(spin)turnFrame()
})}
let lastTime=0;
function stopSpin(){spin=false;spinTime=0;$('spin').textContent='Rotate';$('rate').textContent='';setActive($('spin'),false)}
// The atlas has one shared anatomy. Quantize the camera and landmarks together during playback.
const sheet=new Image();
const tiles=[];
sheet.onload=async()=>{
 if(sheet.naturalWidth!==3600||!window.createImageBitmap)return;
 try{
  const bmp=await createImageBitmap(sheet);
  for(let i=0;i<180;i++){
   tiles.push(await createImageBitmap(bmp,i%12*300,Math.floor(i/12)*300,300,300))
  }
  bmp.close()
 }catch{/* The original sheet remains a fallback. */}
};
sheet.src=window.TURN64?'data:image/webp;base64,'+window.TURN64:'turn.webp';
// Exact default-volume previews. Non-default poses, opacities and private studies render on demand.
let movie=null;
async function loadMovie(){
 try{
  const file=window.GHOST64?new Blob([Uint8Array.from(atob(window.GHOST64),c=>c.charCodeAt(0))]):await (await fetch('ghost.bin')).blob();
  const data=await Engine.unpack(file),view=new DataView(data.buffer,data.byteOffset,data.length);
  const frames=[];let off=0;
  for(let j=0;j<4860;j++){
   const n=view.getUint32(off,true);off+=4;
   if(n>224*224*7||off+n>data.length)return;
   frames.push(data.subarray(off,off+n));off+=n
  }
  if(off===data.length)movie=frames
 }catch{/* Continue with the mask volume integrator. */}
}
function playbackFrame(caseID,vi,index,overlay){
 const data=movie[(caseID*9+vi+(overlay?5:0))*180+index];
 const pixels=new Uint8ClampedArray(224*224*4);
 for(let i=0;i<data.length;){
  const x=data[i++],y=data[i++],n=data[i++];
  if(!n||x+n>224||y>=224||i+n*4>data.length)return null;
  pixels.set(data.subarray(i,i+4*n),4*(x+y*224));i+=4*n
 }
 return pixels
}
const planeColors=['#65acff','#55d699','#efb753'];
let detail=false;
function paint3D(){
 const moving=!!(spin||drag),fast=moving&&study.demo&&sheet.naturalWidth===3600&&Math.abs(tilt-.39)<.045;
 const index=(Math.round(angle*90/Math.PI)%180+180)%180,yaw=fast?index*Math.PI/90:angle,pitch=fast?.39:tilt;
 const l=$('layer').value,opacity=+$('opacity').value/100,brain=+$('brain').value/100;
 const alpha=+$('ghostAlpha').value/100;
 ids().forEach((vi,k)=>{
  const pane=$('pane'+k),c=pane.querySelector('canvas'),v=visits[vi],p=coords[vi];
  const [g,W,H]=ctx(c);
  const N=moving?168:Math.min(440,Math.max(276,Math.round(H*.95)));
  const cam=Scene.view(v,yaw,pitch,N),key=[yaw,pitch,N].join('/'),mid=cam.point(p);
  const size=Math.min(W,H)*(detail?2.75:1.02),sc=size/N;
  const dx=(W-size)/2+(detail?(N/2-mid[0])*sc:0),dy=(H-size)/2+(detail?(N/2-mid[1])*sc:0);
  const point=t=>{const [x,y,z]=cam.point(t);return [dx+x*sc,dy+y*sc,z]};
  const line=(P,Q,color,width=1)=>{g.lineWidth=width;g.strokeStyle=color;g.beginPath();g.moveTo(P[0],P[1]);g.lineTo(Q[0],Q[1]);g.stroke()};
  const dot=(x,y,r,color,fill=false)=>{g.beginPath();g.arc(x,y,r,0,Math.PI*2);if(fill){g.fillStyle=color;g.fill()}else{g.strokeStyle=color;g.lineWidth=1;g.stroke()}};
  if(brain){
   g.globalAlpha=brain;
   if(fast&&tiles[index])g.drawImage(tiles[index],dx,dy,size,size);
   else if(fast)g.drawImage(sheet,index%12*300,Math.floor(index/12)*300,300,300,dx,dy,size,size);
   else {
    if(c.key!==key){raster(c,N,N,Scene.anatomy(v,cam,key));c.key=key}
    g.drawImage(c.tmp,dx,dy,size,size)
   }
   g.globalAlpha=1
  }
  const hit=point(p);
  const lo=v.atlas?[24,26,0]:[0,0,0],hi=v.atlas?[172,208,158]:v.dims.map(n=>n-1);
  // Intersecting rectangular frames and guide lines match the summer review convention.
  for(let a=0;a<3;a++){
   const b=(a+1)%3,d=(a+2)%3,col=planeColors[a];
   const edge=(i,j)=>{const q=p.slice();q[b]=i[b];q[d]=j[d];return point(q)};
   if(showPlane){
    const pts=[edge(lo,lo),edge(hi,lo),edge(hi,hi),edge(lo,hi)];
    g.beginPath();pts.forEach(([x,y],i)=>i?g.lineTo(x,y):g.moveTo(x,y));g.closePath();
    g.strokeStyle=col+(a===axis?'d4':'83');g.lineWidth=a===axis?1.25:.85;g.stroke()
   }
   if(cross){
    const q=p.slice(),t=p.slice();q[a]=Math.min(lo[a],p[a]);t[a]=Math.max(hi[a],p[a]);
    line(point(q),point(t),col+'df',1.35)
   }
  }
  if(l!=='none'){
   const baked=fast&&movie&&opacity===.76&&(!later(k)||alpha===.76);
   const res=baked?224:detail?(moving?300:840):(moving?254:Math.min(620,Math.max(380,Math.round(H*1.45))));
   const maskKey=[key,l,res,opacity,!!later(k),alpha].join('/');
   if(c.maskKey!==maskKey){
    const cam2=Scene.view(v,yaw,pitch,res);
    const buf=(baked&&playbackFrame(study.caseID,vi,index,!!later(k)))||Scene.layers(v,cam2,l,opacity,later(k),alpha);
    if(!c.masks)c.masks={};
    raster(c.masks,res,res,buf);c.maskKey=maskKey
   }
   g.drawImage(c.masks.tmp,dx,dy,size,size)
  }
  if(cross){
   dot(hit[0],hit[1],2,'#ffffffed',true);
   dot(hit[0],hit[1],3,'#10263299')
  }
  c.hits=[];
  if(study.demo&&l!=='none'){
   const entries=[...v.lesions,...(later(k)?.lesions||[]).filter(f=>!posOf(v,f.id))];
   for(const f of entries){
    const [x,y]=point(f.xyz);c.hits.push([x,y,f.id]);
    const shade=posOf(v,f.id)?'#95fbe3':'#ecceff',r=Math.cbrt(f.volume*238.73)*size/cam.span;
    const sign=x>W/2?1:-1,xx=x+sign*(r+17),yy=y-r-10;
    line([x+sign*.8*r,y-.65*r],[xx,yy],shade+'ae');dot(xx,yy,8,'#08151c',true);dot(xx,yy,8,chosen===f.id?'#fff':shade);
    g.fillStyle=shade;g.font='bold 10px Arial';g.textAlign='center';g.fillText(f.id,xx,yy+3.5);
    c.hits.push([xx,yy,f.id])
   }
  }
  const org=[33,35],O=point(center(v));
  for(let j=0;j<3;j++){
   const q=center(v);q[j]+=16/v.spacing[j];const t=point(q),X=(t[0]-O[0])*cam.span/size,Y=(t[1]-O[1])*cam.span/size;
   const col=planeColors[j];line(org,[org[0]+X,org[1]+Y],col,1.5);
   g.fillStyle=col;g.font='11px Arial';g.textAlign='center';g.fillText('RAS'[j],org[0]+1.5*X,org[1]+1.5*Y+3)
  }
  const info=detail?'Detail · 2.7×':axes[axis]+' · '+(p[axis]+1)+' / '+v.dims[axis];
  if(pane.querySelector('.depth').textContent!==info)pane.querySelector('.depth').textContent=info
 })
}
function pick(ev,c,vi){
 const r=c.getBoundingClientRect(),{x,y,iw,ih,a,b,w,h}=c.box,px=(ev.clientX-r.left-x)/iw,py=(ev.clientY-r.top-y)/ih;
 if(px<0||py<0||px>=1||py>=1)return;
 coords[vi][a]=Math.floor(px*w);coords[vi][b]=h-1-Math.floor(py*h);cross=true;controls();syncFrom(vi)
}
function syncFrom(i){if(linked)coords[ids()[1-focus]]=coords[i].slice();draw()}
function step(amount){const i=ids()[focus];coords[i][axis]=Math.max(0,Math.min(visits[i].dims[axis]-1,coords[i][axis]+amount));syncFrom(i)}
function selectLesion(id){
 chosen=chosen===id?null:id;
 if(chosen!==null){
   focus=1;cross=true;if($('layer').value==='none'||$('layer').value==='pred')$('layer').value='gt';
   for(const i of (linked?ids():[last])){const f=posOf(visits[last],id);if(f)coords[i]=f.xyz.slice()}
 }
 controls();summary();draw()
}
function summary(){
 const a=visits[first],v=visits[last],showOne=chosen!==null&&study.demo;
 const vals=visits.map(t=>showOne?posOf(t,chosen)?.volume:volume(t)),val=vals[last],prev=vals[first];
 $('volTitle').textContent=showOne?'Lesion '+chosen+' · GT volume':$('layer').value==='pred'?'MetSeg ET volume':'Total GT volume';
 $('total').textContent=dec(val);$('change').textContent=diff(val,prev);$('change').className=val>prev?'up':'';
 $('compareText').textContent=prev==null?'No earlier mask for this lesion':dec(prev)+' mL at '+names[first].toLowerCase()+' · '+(v.day-a.day)+' days apart';
 $('listTitle').textContent=study.demo?'Lesions':'GT components';$('count').textContent=v.lesions.length;
 $('table').innerHTML='<div class="entry heading"><span>'+(study.demo?'Lesion':'Local ID')+'</span><span>GT (mL)</span><span>'+(study.demo?'Change':'Slice')+'</span></div>';
 for(const f of v.lesions){
  const old=study.demo?posOf(a,f.id):null,b=document.createElement('button');
  b.className='entry'+(chosen===f.id?' selected':'');b.setAttribute('aria-pressed',String(chosen===f.id));
  b.innerHTML='<span><i class="swatch" ></i>'+String(f.id).padStart(2,'0')+'</span><span>'+dec(f.volume)+'</span><span class="delta '+(old?(f.volume>old.volume?'up':'downward'):'')+'">'+(study.demo?(old?diff(f.volume,old.volume):'New'):(f.xyz[axis===3?2:axis]+1))+'</span>';
  b.onclick=()=>selectLesion(f.id);$('table').appendChild(b)
 }
 if(!v.lesions.length)$('table').innerHTML='<div class="empty">No enhancing tissue in this visit’s GT.</div>';
 $('footnote').textContent=study.demo?'Select a lesion to locate it across visits. IDs are defined by the simulation.':'Select a component in the current visit. IDs are local to this scan.';
 if($('layer').value==='both')$('footnote').textContent='MetSeg volume '+dec(v.predVolume)+' mL · GT '+dec(v.volume)+' mL. Dice uses the full scan.';
 trend(vals)
}
function trend(values){
 const c=$('trend'),W=c.clientWidth,H=c.clientHeight,r=Math.min(2,devicePixelRatio);c.width=W*r;c.height=H*r;const g=c.getContext('2d');g.scale(r,r);
 const max=Math.max(.001,...values.filter(x=>x!=null)),floor=H-27;
 const points=values.map((val,i)=>[19+(W-38)*i/(values.length-1),floor-(floor-21)*(val||0)/max]);
 g.font=values.length>5?'10px Arial':'12px Arial';g.textAlign='center';g.strokeStyle='#2b3742';g.setLineDash([3,4]);
 for(let j=0;j<3;j++){const y=21+(floor-21)*j/2;g.beginPath();g.moveTo(3,y);g.lineTo(W-3,y);g.stroke()}
 g.setLineDash([]);const grad=g.createLinearGradient(0,22,0,floor);grad.addColorStop(0,'#4ce8be40');grad.addColorStop(1,'#4ce8be02');
 points.forEach(([x,y],i)=>{
   if(!i||values[i-1]==null||values[i]==null)return;
   const [u,v]=points[i-1];g.beginPath();g.moveTo(u,v);g.lineTo(x,y);g.lineTo(x,floor);g.lineTo(u,floor);g.fillStyle=grad;g.fill();
   g.beginPath();g.moveTo(u,v);g.lineTo(x,y);g.strokeStyle='#52dcbc';g.lineWidth=2;g.stroke()
 });
 points.forEach(([x,y],i)=>{
  g.fillStyle=i===last?'#80ebd4':'#9aaaba';g.fillText('D'+visits[i].day,x,H-5);if(values[i]==null)return;
  g.fillStyle='#d0e2e7';if(values.length<=5||i===last||i===first)g.fillText(dec(values[i]),x,y-11);
  if(i===last){g.fillStyle='#22453f';g.beginPath();g.arc(x,y,8,0,7);g.fill()}
  g.beginPath();g.arc(x,y,4,0,7);g.fillStyle=i===last?'#58e6c1':'#12252a';g.strokeStyle='#5be1c2';g.lineWidth=2;g.fill();g.stroke()
 })
}
// Measure the browser's own frame cadence before comparing it with two synchronized views.
async function measure(){
 if(measure.busy)return;
 measure.busy=true;
 stopSpin();
 const label=$('rate'),before=[angle,tilt],samples=[];
 const button=$('spin');button.disabled=true;
 const frame=()=>new Promise(resolve=>requestAnimationFrame(resolve));
 async function trial(duration,work){
  const start=await frame();let t=start,n=0;
  while(t-start<duration){
   if(work==='flat'){
    for(const c of document.querySelectorAll('.stage canvas')){
     const g=c.getContext('2d');g.fillStyle=n%2?'#0d171d':'#13202b';g.fillRect(0,0,c.width,c.height)
    }
   }else if(work){angle+=Math.PI/90;const t0=performance.now();paint3D();samples.push(performance.now()-t0)}
   t=await frame();n++
  }
  return (1000*n/(t-start)).toFixed(1)
 }
 try{
  $('loading').textContent='Measuring idle browser refresh…';$('loading').hidden=false;
  const idle=await trial(1700,false);
  $('loading').hidden=true;label.textContent='Testing…';spin=true;if(study.demo)tilt=.39;
  document.querySelector('main').inert=true;document.querySelector('header').inert=true;
  const flat=await trial(1800,'flat');
  const active=await trial(3200,true);
  samples.sort((a,b)=>a-b);
  modal('Playback check','<p>Idle frame callbacks <b>'+idle+' fps</b></p><p>Flat refresh <b>'+flat+' fps</b></p><p>Dual rotation <b>'+active+' fps</b> · '+samples.length+' frames</p><p>Median drawing time <b>'+samples[Math.floor(samples.length/2)].toFixed(1)+' ms</b> per pair, excluding browser compositing.</p><p>Measured in this tab with the current study. Keep this page in the foreground during the test. A low idle rate limits playback regardless of drawing time.</p>')
 }finally{
  document.querySelector('main').inert=false;document.querySelector('header').inert=false;measure.busy=false;button.disabled=false;stopSpin();[angle,tilt]=before;draw()
 }
}

function modal(title,body){$('modalTitle').textContent=title;$('body').innerHTML=body;$('modal').showModal()}
$('source').onclick=()=>{modal('Study details',
 (study.demo?'<p><b>Synthetic case.</b> Five visits share the same MNI152 T1-weighted average brain. Lesion masks and visit intervals are simulated. No model was run on this atlas.</p>':'<p><b>Local case.</b> This tab reads your prepared study in memory. Slice linking is available only for a declared, checked registration. No longitudinal lesion identities are inferred.</p>')+
 '<p><b>GT</b> shows enhancing tissue (ET), corresponding to raw label 3. Volumes use the full mask in physical units. Percent change is relative to the earlier visit. The chart uses visit order.</p><p>Scroll to move through slices, click an image to set the crosshair or drag in 3D to rotate the projection. The gray volume integrates MRI intensity along each viewing ray. The blue, green and gold frames correspond to sagittal, coronal and axial sections. Use Detail to magnify the crosshair. The violet 3D ghost in the previous scan is the later mask at its registered location. On 2D sections its contour is violet. In GT + MetSeg mode the ghost combines the two later masks. Shading and transparency assist orientation. Read boundaries and overlap on the sections.</p>'+
 '<p><b>MetSeg</b> is available when both selected visits include a precomputed prediction. No image is sent to an inference service.</p><small>MNI ICBM 152 nonlinear symmetric 2009a · T1 atlas via Nilearn. Copyright (C) 1993–2004 Louis Collins, McConnell Brain Imaging Centre, Montreal Neurological Institute, McGill University. <a target="_blank" rel="noopener noreferrer" href="https://www.bic.mni.mcgill.ca/ServicesAtlases/ICBM152NLin2009">Source and license</a></small><button id="measure">Check playback</button>');$('measure').onclick=()=>{$('modal').close();measure()}};
$('close').onclick=()=>$('modal').close();
$('open').onclick=()=>{
 modal('Load static cases','<p>Choose up to three approved .mscase files. Each study contains 2–8 consecutive visits with GT and optional precomputed masks. They stay in this tab. The files replace previous local studies.</p><input id="file" multiple type="file" accept=".mscase"><p id="error" role="alert" class="err"></p><button id="loadStudy" class="primary" disabled>Load cases</button>');
 $('file').onchange=()=>{$('loadStudy').disabled=!$('file').files.length||$('file').files.length>3;$('error').textContent=$('file').files.length>3?'Select at most three files.':''};
 $('loadStudy').onclick=async()=>{
  const files=[...$('file').files],button=$('loadStudy');button.disabled=true;
  try{
   const obj=Engine.parse(await Engine.unpack(files[0]));if(!button.isConnected||!$('modal').open)return;
   local=files;caseNumber=3;changeCase(obj);$('modal').close()
  }catch(e){if(button.isConnected){$('error').textContent='Check the first study file and visit order.';button.disabled=false}}
 }
};
$('slider').oninput=ev=>{const i=ids()[focus];coords[i][axis]=Number(ev.target.value)-1;syncFrom(i)};
$('prev').onclick=()=>step(-1);$('next').onclick=()=>step(1);$('opacity').oninput=draw;
$('reset').onclick=reset;
$('full').onclick=async()=>{try{if(document.fullscreenElement)await document.exitFullscreen();else await document.documentElement.requestFullscreen()}catch{modal('Full screen','<p>Use the browser’s full-screen command when the embedded viewer does not allow full screen.</p>')}};
$('cross').onclick=()=>{cross=!cross;controls();draw()};$('sync').onclick=()=>{linked=!linked;controls();syncFrom(ids()[focus])};
$('layer').onchange=()=>{chosen=null;controls();summary();draw()};
$('clear').onclick=()=>selectLesion(chosen);
$('spin').onclick=()=>{if(spin)stopSpin();else{if(study.demo)tilt=.39;spin=true;$('spin').textContent='Pause';controls()}turnFrame()};
$('plane').onclick=()=>{showPlane=!showPlane;controls();turnFrame()};
$('detail').onclick=()=>{detail=!detail;controls();turnFrame()};
for(const id of ['brain','ghostAlpha'])$(id).oninput=()=>{range($(id));turnFrame()};
$('ghost').onclick=()=>{ghost=!ghost;controls();draw()};
new ResizeObserver(()=>{if(visits){summary();draw()}}).observe($('panes'));
async function boot(){
 try{
  const packed=window.ATLAS64?new Blob([Uint8Array.from(atob(window.ATLAS64),c=>c.charCodeAt(0))]):await (await fetch('atlas.bin')).blob();
  template=await Engine.unpack(packed);loadMovie();
  if(window.LOCAL_CASES?.length){
   local=window.LOCAL_CASES.map(x=>new Blob([Uint8Array.from(atob(x),c=>c.charCodeAt(0))]));
   delete window.LOCAL_CASES;
   await switchCase(3)
  }else changeCase(Engine.phantom(template));$('loading').hidden=true
 }catch(e){$('loading').textContent='Unable to load the reference atlas. Use a current browser and reopen the complete demo.';console.error(e)}
}
boot()
