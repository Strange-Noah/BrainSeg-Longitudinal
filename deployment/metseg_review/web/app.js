'use strict';
const $=s=>document.getElementById(s), colors=['#56e3bf','#93bbff','#d7a3fa','#ffb676'];
let study,visits,first=0,last=1,axis=2,coords,focus=1,chosen=null,cross=true,linked=true,angle=.42,tilt=.24,template=null,drawID=0;
const names=['Baseline','Follow-up 1','Follow-up 2'],axes=['Sagittal','Coronal','Axial','3D projection'];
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
function changeCase(obj){
 study=obj;visits=obj.visits;first=0;last=1;
 $('study').textContent=obj.demo?'Demo 01':'Local study';$('synthetic').textContent=obj.demo?'Synthetic GT':'Local file';
 $('origin').textContent=obj.demo?'MNI152 T1 atlas · Simulated lesions':'T1c · Local review · Visits navigated independently';
 reset()
}
function reset(){
 axis=2;chosen=null;cross=true;focus=1;linked=study.demo;angle=.42;tilt=.24;
 coords=visits.map(v=>v.lesions[0]?.xyz.slice()||center(v));
 $('opacity').value=48;$('layer').value='gt';refresh()
}
function switchPair(a,b){
 if(a<0||b>=visits.length||a>=b)return;
 first=a;last=b;chosen=null;focus=1;
 if(linked)coords[first]=coords[last].slice();
 refresh()
}
function refresh(){
 $('timeline').innerHTML=visits.map((v,i)=>(i?'<span class="connector"></span>':'')+'<button data-visit="'+i+'" class="'+(ids().includes(i)?'active ':'')+(i===last?'current':'')+'" title="Compare '+names[i]+'"><span><b>'+names[i]+'</b><small>Day '+v.day+'</small></span></button>').join('');
 for(const b of $('timeline').querySelectorAll('button'))b.onclick=()=>{const i=+b.dataset.visit;if(i===0)switchPair(0,last);else if(i===first||i===last)switchPair(i-1,i);else switchPair(last<i?last:0,i)};
 const had=$('layer').value;
 $('layer').innerHTML='<option value="gt">Ground truth</option>'+(ids().every(i=>visits[i].pred)?'<option value="pred">MetSeg</option><option value="both">GT + MetSeg</option>':'')+'<option value="none">Image only</option>';
 if([...$('layer').options].some(x=>x.value===had))$('layer').value=had;
 $('panes').innerHTML='';
 ids().forEach((vi,k)=>{
  const e=document.createElement('section');e.className='pane';e.id='pane'+k;
  e.innerHTML='<div class="panehead"><label class="choose"><select aria-label="'+(k?'Current':'Earlier')+' visit">'+visits.map((_,j)=>'<option value="'+j+'" '+(j===vi?'selected ':'')+((k?j<=first:j>=last)?'disabled':'')+'>'+names[j]+'</option>').join('')+'</select></label><span class="vol"></span></div><div class="image"><canvas class="scan" tabindex="0" aria-label="'+names[vi]+' image"></canvas>'+['left','right','top','down'].map(x=>'<span class="orientation '+x+'"></span>').join('')+'</div><div class="panebottom"><span class="info"></span><span class="mono"></span></div>';
  $('panes').appendChild(e);e.querySelector('select').onchange=ev=>k?switchPair(first,+ev.target.value):switchPair(+ev.target.value,last);
  const c=e.querySelector('.scan');let drag=null;
  c.onwheel=ev=>{ev.preventDefault();focus=k;step(Math.sign(ev.deltaY))};
  c.onkeydown=ev=>{if(['ArrowLeft','ArrowDown','ArrowRight','ArrowUp'].includes(ev.key)){ev.preventDefault();focus=k;step(['ArrowLeft','ArrowDown'].includes(ev.key)?-1:1)}};
  c.onpointerdown=ev=>{focus=k;c.setPointerCapture(ev.pointerId);drag=[ev.clientX,ev.clientY];if(axis!==3)pick(ev,c,vi);else draw()};
  c.onpointermove=ev=>{if(!drag)return;if(axis===3){angle+=(ev.clientX-drag[0])*.013;tilt=Math.max(-1.4,Math.min(1.4,tilt+(ev.clientY-drag[1])*.01));drag=[ev.clientX,ev.clientY];draw()}else pick(ev,c,vi)};
  c.onlostpointercapture=c.onpointercancel=c.onpointerup=()=>drag=null
 });
 controls();summary();draw()
}
function controls(){
 for(const b of $('planes').children)setActive(b,+b.dataset.plane===axis);
 $('sync').disabled=!study.demo||axis===3;$('sync').title=study.demo?'Link slice positions':'No registered grid for local visits';
 $('cross').disabled=axis===3;setActive($('cross'),cross&&axis!==3);setActive($('sync'),linked&&axis!==3);
 const l=$('layer').value;
 $('legend').innerHTML=l==='none'?'Image only':(l==='pred'?'':'<span class="legendItem"><i class="swatch"></i>GT · ET</span>')+(['both','pred'].includes(l)?'<span class="legendItem"><i class="swatch" style="background:#ff974f"></i>MetSeg</span>':'')+(l==='both'?'<span class="legendItem"><i class="swatch" style="background:#ffefb0"></i>Overlap</span>':'');
 $('opacityLabel').hidden=l==='none';$('clear').hidden=chosen===null||!study.demo;
 $('scrub').firstElementChild.textContent=axis===3?'Rotate':'Slice'
}
function range(el){el.style.setProperty('--pos',(el.value-el.min)/(el.max-el.min)*100+'%')}
function draw(){cancelAnimationFrame(drawID);drawID=requestAnimationFrame(paint)}
function paint(){
 if(!visits)return;
 const i=ids()[focus],slider=$('slider'),l=$('layer').value;
 slider.setAttribute('aria-label',axis===3?'Rotation':'Slice');slider.min=axis===3?0:1;slider.max=axis===3?359:visits[i].dims[axis];
 slider.value=axis===3?(Math.round(angle*180/Math.PI)%360+360)%360:coords[i][axis]+1;
 $('position').textContent=axis===3?slider.value+'°':slider.value+' / '+slider.max;
 $('pct').textContent=$('opacity').value+'%';range(slider);range($('opacity'));
 $('prev').disabled=axis!==3&&slider.value===slider.min;$('next').disabled=axis!==3&&slider.value===slider.max;
 ids().forEach((vi,k)=>{
  const v=visits[vi],p=coords[vi],pane=$('pane'+k),canvas=pane.querySelector('canvas'),ctx=canvas.getContext('2d');
  pane.className='pane '+(axis===3?'three':(!linked?'independent '+(focus===k?'focus':''):''));
  const volumeText=dec(volume(v))+' mL';
  pane.querySelector('.vol').textContent=l==='both'?'Dice '+(v.dice?.toFixed(3)??'—'):volumeText;
  pane.querySelector('.info').textContent=(study.demo?'T1 atlas':'T1c')+' · Day '+v.day;
  pane.querySelector('.mono').textContent=axis===3?'Drag to rotate':axes[axis]+' '+(p[axis]+1)+' / '+v.dims[axis];
  const directions=[['P','A','S','I'],['L','R','S','I'],['L','R','A','P']][axis];
  pane.querySelectorAll('.orientation').forEach((e,j)=>e.textContent=directions?.[j]||'');
  const opacity=+$('opacity').value/100;
  const res=axis===3?Engine.mip(v,angle,l,opacity,tilt):Engine.project(v,axis,p,l,opacity);
  const {w,h,buf,a,b}=res,tmp=document.createElement('canvas');tmp.width=w;tmp.height=h;tmp.getContext('2d').putImageData(new ImageData(buf,w,h),0,0);
  const W=canvas.clientWidth,H=canvas.clientHeight,ratio=Math.min(devicePixelRatio,2);
  canvas.width=Math.round(W*ratio);canvas.height=Math.round(H*ratio);ctx.scale(ratio,ratio);
  const sx=axis===3?1:v.spacing[a],sy=axis===3?1:v.spacing[b],scale=Math.min((W-12)/(w*sx),(H-8)/(h*sy))*(study.demo&&axis!==3?1.09:1);
  const iw=w*scale*sx,ih=h*scale*sy,x=(W-iw)/2,y=(H-ih)/2;
  ctx.fillStyle='black';ctx.fillRect(0,0,W,H);ctx.imageSmoothingQuality='high';ctx.drawImage(tmp,x,y,iw,ih);
  if(axis===3)return;
  canvas.box={x,y,iw,ih,a,b,w,h};
  const X=x+(p[a]+.5)*iw/w,Y=y+(h-p[b]-.5)*ih/h;
  if(cross){
   ctx.strokeStyle='rgba(112,239,211,.66)';ctx.lineWidth=1;ctx.beginPath();
   for(const [u,vv,r,t] of [[X,19,X,Y-19],[X,Y+19,X,H-19],[20,Y,X-19,Y],[X+19,Y,W-20,Y]]){ctx.moveTo(u,vv);ctx.lineTo(r,t)}
   ctx.stroke()
  }
  if(study.demo&&l!=='none')for(const lesion of v.lesions){
   const {xyz,id}=lesion;const hit=xyz.slice();hit[axis]=p[axis];if(!v.gt[hit[0]+v.dims[0]*(hit[1]+v.dims[1]*hit[2])])continue;
   const tx=x+(xyz[a]+.5)*iw/w,ty=y+(h-xyz[b]-.5)*ih/h,R=Math.cbrt(lesion.volume*1000*.24)*scale;
   ctx.fillStyle='#0f1c20';ctx.strokeStyle=colors[id-1];ctx.lineWidth=1;
   const qx=tx+R+11,qy=ty-R-8;ctx.beginPath();ctx.arc(qx,qy,9,0,Math.PI*2);ctx.fill();ctx.stroke();
   ctx.fillStyle=colors[id-1];ctx.font='bold 12px Arial';ctx.textAlign='center';ctx.textBaseline='middle';ctx.fillText(id,qx,qy+.5)
  }
 })
}
function pick(ev,c,vi){
 const r=c.getBoundingClientRect(),{x,y,iw,ih,a,b,w,h}=c.box,px=(ev.clientX-r.left-x)/iw,py=(ev.clientY-r.top-y)/ih;
 if(px<0||py<0||px>=1||py>=1)return;
 coords[vi][a]=Math.floor(px*w);coords[vi][b]=h-1-Math.floor(py*h);cross=true;controls();syncFrom(vi)
}
function syncFrom(i){if(linked)coords[ids()[1-focus]]=coords[i].slice();draw()}
function step(amount){if(axis===3){angle+=amount*Math.PI/36;draw();return}const i=ids()[focus];coords[i][axis]=Math.max(0,Math.min(visits[i].dims[axis]-1,coords[i][axis]+amount));syncFrom(i)}
function selectLesion(id){
 chosen=chosen===id?null:id;
 if(chosen!==null){
   if(axis===3)axis=2;focus=1;cross=true;if($('layer').value==='none'||$('layer').value==='pred')$('layer').value='gt';
   for(const i of (study.demo?ids():[last])){const f=posOf(visits[i],id)??posOf(visits[last],id);if(f)coords[i]=f.xyz.slice()}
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
  b.innerHTML='<span><i class="swatch" style="background:'+colors[(f.id-1)%4]+'"></i>'+String(f.id).padStart(2,'0')+'</span><span>'+dec(f.volume)+'</span><span class="delta '+(old?(f.volume>old.volume?'up':'downward'):'')+'">'+(study.demo?(old?diff(f.volume,old.volume):'New'):(f.xyz[axis===3?2:axis]+1))+'</span>';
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
 const points=values.map((val,i)=>[23+(W-46)*i/(values.length-1),floor-(floor-21)*(val||0)/max]);
 g.font='12px Arial';g.textAlign='center';g.strokeStyle='#2b3742';g.setLineDash([3,4]);
 for(let j=0;j<3;j++){const y=21+(floor-21)*j/2;g.beginPath();g.moveTo(3,y);g.lineTo(W-3,y);g.stroke()}
 g.setLineDash([]);const grad=g.createLinearGradient(0,22,0,floor);grad.addColorStop(0,'#4ce8be40');grad.addColorStop(1,'#4ce8be02');
 points.forEach(([x,y],i)=>{
   if(!i||values[i-1]==null||values[i]==null)return;
   const [u,v]=points[i-1];g.beginPath();g.moveTo(u,v);g.lineTo(x,y);g.lineTo(x,floor);g.lineTo(u,floor);g.fillStyle=grad;g.fill();
   g.beginPath();g.moveTo(u,v);g.lineTo(x,y);g.strokeStyle='#52dcbc';g.lineWidth=2;g.stroke()
 });
 points.forEach(([x,y],i)=>{
  g.fillStyle=i===last?'#80ebd4':'#9aaaba';g.fillText('D'+visits[i].day,x,H-5);if(values[i]==null)return;
  g.fillStyle='#d0e2e7';g.fillText(dec(values[i]),x,y-11);
  if(i===last){g.fillStyle='#22453f';g.beginPath();g.arc(x,y,8,0,7);g.fill()}
  g.beginPath();g.arc(x,y,4,0,7);g.fillStyle=i===last?'#58e6c1':'#12252a';g.strokeStyle='#5be1c2';g.lineWidth=2;g.fill();g.stroke()
 })
}
function modal(title,body){$('modalTitle').textContent=title;$('body').innerHTML=body;$('modal').showModal()}
$('source').onclick=()=>modal('Study details',
 (study.demo?'<p><b>Synthetic case.</b> Three visits share the same MNI152 T1-weighted average brain. Lesion masks and visit intervals are simulated. No model was run on this atlas.</p>':'<p><b>Local case.</b> This tab reads your prepared study in memory. Slice navigation is independent. No longitudinal lesion identities are inferred.</p>')+
 '<p><b>GT</b> shows enhancing tissue (ET), corresponding to raw label 3. Volumes use the full mask in physical units. Percent change is relative to the earlier visit. The chart uses visit order.</p><p>Scroll to move through slices, click an image to set the crosshair or drag in 3D to rotate the projection. The 3D view projects all masks through the anatomy for orientation only.</p>'+
 '<p><b>MetSeg</b> is available when both selected visits include a precomputed prediction. No image is sent to an inference service.</p><small>MNI ICBM 152 nonlinear symmetric 2009a · T1 atlas via Nilearn. Copyright (C) 1993–2004 Louis Collins, McConnell Brain Imaging Centre, Montreal Neurological Institute, McGill University. <a target="_blank" rel="noopener noreferrer" href="https://www.bic.mni.mcgill.ca/ServicesAtlases/ICBM152NLin2009">Source and license</a></small>');
$('close').onclick=()=>$('modal').close();
$('open').onclick=()=>{
 modal('Open study','<p>Choose a prepared <b>.mscase</b> file with two or three visits. Each visit contains a T1c display volume, an ET reference mask and, optionally, a MetSeg prediction.</p><p>Use approved, de-identified studies only. Files stay in this tab. A new study replaces the current one.</p><input id="file" type="file" accept=".mscase"><p id="error" role="alert" class="err"></p><button id="loadStudy" class="primary" disabled>Load study</button><button id="example">Use demo case</button>');
 $('file').onchange=()=>$('loadStudy').disabled=!$('file').files.length;
 $('example').onclick=()=>{changeCase(Engine.phantom(template));$('modal').close()};
 $('loadStudy').onclick=async()=>{const file=$('file').files[0],button=$('loadStudy');if(!file)return;
  try{button.disabled=true;button.textContent='Reading…';const obj=Engine.parse(await Engine.unpack(file));if(!button.isConnected||!$('modal').open)return;changeCase(obj);$('modal').close()}
  catch(e){if(button.isConnected)$('error').textContent='Cannot open this study. Check the file format, volumes and visit order.'}
  finally{button.disabled=false;button.textContent='Load study'}
 }
};
$('slider').oninput=ev=>{if(axis===3){angle=+ev.target.value*Math.PI/180;draw();return}const i=ids()[focus];coords[i][axis]=Number(ev.target.value)-1;syncFrom(i)};
$('prev').onclick=()=>step(-1);$('next').onclick=()=>step(1);$('opacity').oninput=draw;
$('reset').onclick=reset;
$('full').onclick=async()=>{try{if(document.fullscreenElement)await document.exitFullscreen();else await document.documentElement.requestFullscreen()}catch{modal('Full screen','<p>Use the browser’s full-screen command when the embedded viewer does not allow full screen.</p>')}};
$('cross').onclick=()=>{cross=!cross;controls();draw()};$('sync').onclick=()=>{linked=!linked;controls();syncFrom(ids()[focus])};
$('layer').onchange=()=>{chosen=null;controls();summary();draw()};
$('clear').onclick=()=>selectLesion(chosen);
for(const b of $('planes').children)b.onclick=()=>{axis=+b.dataset.plane;controls();summary();draw()};
new ResizeObserver(()=>{if(visits){summary();draw()}}).observe($('panes'));
async function boot(){
 try{
  const packed=window.ATLAS64?new Blob([Uint8Array.from(atob(window.ATLAS64),c=>c.charCodeAt(0))]):await (await fetch('atlas.bin')).blob();
  template=await Engine.unpack(packed);changeCase(Engine.phantom(template));$('loading').hidden=true
 }catch(e){$('loading').textContent='Unable to load the reference atlas. Use a current browser and reopen the complete demo.';console.error(e)}
}
boot()
