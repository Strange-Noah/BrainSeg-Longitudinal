// Bake 180 real camera views for the fixed-elevation turntable. No patient volumes.
const {readFileSync,writeSync}=require('node:fs'),z=require('node:zlib');
const engine=require('./web/engine.js'),scene=require('./web/scene.js');
const v=engine.phantom(z.gunzipSync(readFileSync(process.argv[2]))).visits[0];
for(let i=0;i<180;i++){
 const out=scene.render(v,i*Math.PI/90,.39,300,'none',0,null);
 const bytes=Buffer.from(out.buf.buffer);let sent=0;
 while(sent<bytes.length)sent+=writeSync(1,bytes,sent,bytes.length-sent);
}
