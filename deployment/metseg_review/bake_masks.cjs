// Atlas examples only. Sparse, lossless RGBA rows from the exact same 3D mask integrator.
const fs=require('node:fs'),z=require('node:zlib'),scene=require('./web/scene.js'),engine=require('./web/engine.js');
const atlas=z.gunzipSync(fs.readFileSync(process.argv[2])),N=224;
function sparse(buf){
 const chunks=[];let size=0;
 for(let y=0;y<N;y++){
  for(let x=0;x<N;){
   let p=4*(y*N+x);
   if(!buf[p+3]){x++;continue}
   let left=x;
   while(x<N&&buf[4*(y*N+x)+3])x++;
   let run=Buffer.alloc(3+4*(x-left));
   run[0]=left;run[1]=y;run[2]=x-left;
   run.set(buf.subarray(p,p+4*(x-left)),3);
   chunks.push(run);size+=run.length
  }
 }
 const header=Buffer.alloc(4);header.writeUInt32LE(size);return Buffer.concat([header,...chunks])
}
const entries=[];
for(let i=0;i<3;i++){
 const vv=engine.phantom(atlas,i).visits;
 for(let layer=0;layer<9;layer++){
  const vi=layer%5,v=vv[vi],ghost=layer>=5?vv[vi+1]:null;
  for(let j=0;j<180;j++){
   const cam=scene.view(v,j*Math.PI/90,.39,N);
   entries.push(sparse(scene.layers(v,cam,'gt',.76,ghost,.76)))
  }
 }
}
fs.writeFileSync(process.argv[3],z.gzipSync(Buffer.concat(entries),{level:6}))
