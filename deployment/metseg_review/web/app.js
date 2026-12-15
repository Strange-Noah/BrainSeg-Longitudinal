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
 $('opacity').value=66;$('layer').value='gt';refresh()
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
 $('ghost').title=study.registered?'Later mask on the previous scan':'Registration required';
 for(const [b,on] of [['ghost',ghost&&!$('ghost').disabled],['cross',cross],['sync',linked],['plane',showPlane],['spin',spin]])setActive($(b),on);
 $('legend').innerHTML=l==='none'?'Image only':(l==='pred'?'':'<span class="legendItem"><i class="swatch"></i>GT · ET</span>')+(['both','pred'].includes(l)?'<span class="legendItem"><i class="swatch" style="background:#ff974f"></i>MetSeg</span>':'')+(l==='both'?'<span class="legendItem"><i class="swatch" style="background:#ffefb0"></i>Overlap</span>':'')+(ghost?'<span class="legendItem"><i class="swatch" style="background:#d4a7ff"></i>D'+visits[last].day+' ghost</span>':'');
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
   el.classList.toggle('active',ax===axis&&(linked||focus===k));el.querySelector('span').textContent=p[ax]+1;
   const key=[p[ax],l,$('opacity').value,!!later(k)].join('/');
   if(key!==c.key){c.key=key;c.data=Engine.project(v,ax,p,l,+$('opacity').value/100,later(k));raster(c,c.data.w,c.data.h,c.data.buf)}
   const {w,h,a,b}=c.data,sx=v.spacing[a],sy=v.spacing[b],scale=Math.min(W/(w*sx),H/(h*sy))*(v.atlas?1.15:1);
   const iw=w*scale*sx,ih=h*scale*sy,x=(W-iw)/2,y=(H-ih)/2;
   g.drawImage(c.tmp,x,y,iw,ih);c.box={x,y,iw,ih,a,b,w,h};
   const X=x+(p[a]+.5)*iw/w,Y=y+(h-p[b]-.5)*ih/h;
   if(cross){
    g.strokeStyle='rgba(110,244,217,.72)';g.lineWidth=.9;g.beginPath();
    for(const [u,t,r,m] of [[X,3,X,Y-9],[X,Y+9,X,H-3],[3,Y,X-9,Y],[X+9,Y,W-3,Y]]){g.moveTo(u,t);g.lineTo(r,m)}g.stroke()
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
function spinMasks(g,v,late,point,size,opacity,span){
 const ordered=v.lesions.map(f=>[f,point(f.xyz)]).sort((a,b)=>a[1][2]-b[1][2]);
 function paint(f,[x,y,z],outline){
  // Equivalent-volume circular markers only during motion. The paused view uses actual mask surfaces.
  const r=Math.max(1.4,Math.cbrt(f.volume*238.73)*size/span/(1-z/(span*3)));
  g.beginPath();g.arc(x,y,r,0,Math.PI*2);
  if(outline){
   g.fillStyle='#daacff42';g.fill();g.strokeStyle='#d9a6ff';g.lineWidth=1.6;g.stroke();
  }else{
   const grad=g.createRadialGradient(x-r*.4,y-r*.4,r*.1,x,y,r);
   grad.addColorStop(0,'#b7ffdf');grad.addColorStop(.45,'#41efbf');grad.addColorStop(1,'#148277');
   g.globalAlpha=Math.max(0,Math.min(1,opacity*1.72))*(.84+z/span*.4);g.fillStyle=grad;g.fill();g.globalAlpha=1
  }
 }
 for(const [f,xy] of ordered)paint(f,xy,false);
 if(late)for(const f of late.lesions)paint(f,point(f.xyz),true)
}
function depthScale(g,items,W,H,span){
 if(W<290||H<162)return;
 const h=Math.min(H-85,154),top=(H-h)/2,bottom=top+h,X=W-21;
 g.font='10px Arial';g.textAlign='center';g.fillStyle='#abbfce';
 g.fillText('Near',X,top-9);g.fillText('Far',X,bottom+15);
 const grad=g.createLinearGradient(X,top,X,bottom);
 grad.addColorStop(0,'#bbe9fa');grad.addColorStop(1,'#293747');
 g.fillStyle=grad;g.fillRect(X-1,top,2,h);
 let right=top-14;
 for(const [id,z,color] of items.sort((a,b)=>b[1]-a[1])){
  const y=top+h*Math.max(0,Math.min(1,.5-z/span)),labelY=Math.max(right+13,y);
  right=labelY;
  g.beginPath();g.moveTo(X,y);g.lineTo(X-9,labelY);g.strokeStyle=color;g.stroke();
  g.fillStyle=color;g.beginPath();g.arc(X,y,2.6,0,2*Math.PI);g.fill();
  g.font='bold 11px Arial';g.fillText(id,X-16,labelY+4)
 }
}

function paint3D(){
 const rotating=!!(spin||drag),fast=rotating&&study.demo&&sheet.naturalWidth===3600&&Math.abs(tilt-.39)<.045;
 const index=(Math.round(angle*90/Math.PI)%180+180)%180;

 const l=$('layer').value,opacity=+$('opacity').value/100;
 ids().forEach((vi,k)=>{
  const pane=$('pane'+k),c=pane.querySelector('canvas'),v=visits[vi],p=coords[vi];
  const [g,W,H]=ctx(c),N=spin||drag?214:Math.max(300,Math.min(500,Math.round(H*1.3)));
  const key=[angle,tilt,N,l,opacity,!!later(k)].join('/');
  if(fast){c.cam=Scene.view(v,index*Math.PI/90,.39,N);c.key=null}
  else if(c.key!==key){const data=Scene.render(v,angle,tilt,N,l,opacity,later(k));c.cam=data.cam;c.key=key;raster(c,N,N,data.buf)}
  const size=Math.min(W*.90,H)*.99,sc=size/N,dx=(W-size)/2,dy=(H-size)/2;
  if(fast&&tiles[index])g.drawImage(tiles[index],dx,dy,size,size);
  else if(fast)g.drawImage(sheet,index%12*300,Math.floor(index/12)*300,300,300,dx,dy,size,size);
  else g.drawImage(c.tmp,dx,dy,size,size);
  const point=t=>{const [x,y,z]=c.cam.point(t);return [dx+x*sc,dy+y*sc,z]};
  if(fast&&l!=='none')spinMasks(g,v,later(k),point,size,opacity,c.cam.span);
  const line=(P,Q,color,width=1)=>{g.lineWidth=width;g.strokeStyle=color;g.beginPath();g.moveTo(...P.slice(0,2));g.lineTo(...Q.slice(0,2));g.stroke()};
  const dot=(x,y,r,color,fill=false)=>{g.beginPath();g.arc(x,y,r,0,Math.PI*2);if(fill){g.fillStyle=color;g.fill()}else{g.strokeStyle=color;g.lineWidth=1;g.stroke()}};
  const [a,b]=[[1,2],[0,2],[0,1]][axis],hit=point(p);
  if(showPlane){
   const corner=(f,h)=>{let t=p.slice();t[a]=f*(v.dims[a]-1);t[b]=h*(v.dims[b]-1);return point(t)};
   const lo=v.atlas?.09:.02,hi=1-lo;
   const poly=[corner(lo,lo),corner(hi,lo),corner(hi,hi),corner(lo,hi)];
   g.beginPath();poly.forEach(([x,y],j)=>j?g.lineTo(x,y):g.moveTo(x,y));g.closePath();
   g.fillStyle='#71bafa12';g.fill();g.strokeStyle='#88ceff80';g.lineWidth=.9;g.stroke();
   for(const i of [a,b]){const q=p.slice(),r=p.slice();q[i]=lo*(v.dims[i]-1);r[i]=hi*(v.dims[i]-1);line(point(q),point(r),'#a1dafc55')}
  }
  if(cross){
   let base=p.slice();base[2]=0;const foot=point(base);
   g.setLineDash([2,3]);line(hit,foot,'#e8f6ffc9');g.setLineDash([]);dot(...foot.slice(0,2),3,'#e2eefb');
   dot(hit[0],hit[1],Math.max(10,sc*N*.058),'#e1fffaad');
   dot(hit[0],hit[1],1.6,'white',true)
  }
  c.hits=[];
  if(study.demo&&l!=='none'){
   const entries=[...v.lesions,...(later(k)?.lesions||[]).filter(f=>!posOf(v,f.id))];
   const depths=[];
   for(const f of entries){
    const [x,y,z]=point(f.xyz);c.hits.push([x,y,f.id]);
    const shade=posOf(v,f.id)?'#85f9dc':'#dfbaff',r=Math.cbrt(f.volume*238.73)*size/c.cam.span;
    depths.push([f.id,z,shade]);
    const xx=x+(x>W/2?1:-1)*(r+19),yy=y-r-12;
    line([x,y-2],[xx,yy],shade+'a0');dot(xx,yy,8,'#0a151f',true);dot(xx,yy,8,chosen===f.id?'#fff':shade);
    g.fillStyle=shade;g.font='bold 10px Arial';g.textAlign='center';g.fillText(f.id,xx,yy+3.5)
   }
   depthScale(g,depths,W,H,c.cam.span)
  }
  // Direction triad rotates with the physical axes.
  const org=[34,37],O=point(center(v));
  for(let j=0;j<3;j++){
   const q=center(v);q[j]+=17/v.spacing[j];const t=point(q),X=(t[0]-O[0])*c.cam.span/size,Y=(t[1]-O[1])*c.cam.span/size;
   const col=['#fcad97','#80e5c1','#89baff'][j];line(org,[org[0]+X,org[1]+Y],col,1.4);
   g.fillStyle=col;g.font='10px Arial';g.textAlign='center';g.fillText('RAS'[j],org[0]+1.4*X,org[1]+1.4*Y+3)
  }
  if(!study.demo&&cross)depthScale(g,[['+',hit[2],'#ffedbb']],W,H,c.cam.span);
  const info=fast?'Volume markers':axes[axis]+' · '+(p[axis]+1)+' / '+v.dims[axis];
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
 '<p><b>GT</b> shows enhancing tissue (ET), corresponding to raw label 3. Volumes use the full mask in physical units. Percent change is relative to the earlier visit. The chart uses visit order.</p><p>Scroll to move through slices, click an image to set the crosshair or drag in 3D to rotate the projection. The translucent anatomy is an intensity surface, not a cortical segmentation. Lesions use a separate depth buffer. Near and Far indicate camera-relative depth of simulated lesion centers, or the local crosshair (+). During fixed-angle playback the numbered markers represent equivalent volumes. Pause to inspect actual mask contours. The dotted line locates the crosshair relative to the volume base. The violet outline on the left shows the later mask. Slice views are authoritative.</p>'+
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
$('ghost').onclick=()=>{ghost=!ghost;controls();draw()};
new ResizeObserver(()=>{if(visits){summary();draw()}}).observe($('panes'));
async function boot(){
 try{
  const packed=window.ATLAS64?new Blob([Uint8Array.from(atob(window.ATLAS64),c=>c.charCodeAt(0))]):await (await fetch('atlas.bin')).blob();
  template=await Engine.unpack(packed);
  if(window.LOCAL_CASES?.length){
   local=window.LOCAL_CASES.map(x=>new Blob([Uint8Array.from(atob(x),c=>c.charCodeAt(0))]));
   delete window.LOCAL_CASES;
   await switchCase(3)
  }else changeCase(Engine.phantom(template));$('loading').hidden=true
 }catch(e){$('loading').textContent='Unable to load the reference atlas. Use a current browser and reopen the complete demo.';console.error(e)}
}
boot()
