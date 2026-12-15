const E=require('./web/engine.js'),fs=require('node:fs'),z=require('node:zlib'),assert=require('node:assert/strict');
const bytes=new Uint8Array(z.gunzipSync(fs.readFileSync(process.argv[2]))),which=process.argv[3],s=E.parse(bytes);
assert.throws(()=>E.parse(bytes.subarray(0,bytes.length-1)));
assert.equal(s.demo,false);assert.equal(s.visits.length,2);
for(const v of s.visits){
 assert.deepEqual(v.spacing,[.5,1,2]);assert.deepEqual(v.dims,[19,16,13]);
 if(which==='empty'){assert.equal(v.lesions.length,0);assert.equal(v.dice,null);continue}
 assert.equal(v.volume,.012);assert.equal(v.lesions.length,1);assert.equal(v.gt[8+19*(7+16*4)],1);
 if(which==='pred'){assert.equal(v.predVolume,.001);assert.equal(v.dice,2/13)}
 else {assert.equal(v.pred,null);assert.equal(v.dice,null)}
 for(const axis of [0,1,2]){
  const p=E.project(v,axis,[8,7,4],'both',.6);assert.equal(p.buf.length,p.w*p.h*4)
 }
 assert(E.mip(v,.25,'both',.6).buf.some((x,i)=>i%4===1&&x>160));
}
