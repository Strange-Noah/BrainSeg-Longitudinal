// The later mask must change with depth and with camera orientation, even at equal projected area.
const assert=require('node:assert/strict'), S=require('./web/scene.js');
const N=128, v={dims:[35,35,35],spacing:[1,1,1],img:new Uint8Array(35**3)};
function block(y,dy){
 const m=new Uint8Array(35**3);
 for(let z=14;z<=20;z++)for(let j=y;j<=y+dy;j++)for(let x=14;x<=20;x++)m[x+35*(j+35*z)]=1;
 return m
}
v.gt=block(14,6);
const near={gt:block(6,2)},far={gt:block(26,2)},thick={gt:block(4,6)},empty={...v,gt:new Uint8Array(35**3)};
const mask=(a,g,h=1,angle=0)=>S.layers(a,S.view(v,angle,0,N),'gt',.76,g,h);
const sum=a=>a.reduce((s,n,i)=>s+(i%4===3?n:0),0);
assert.deepEqual(mask(v,null),mask(v,near,0));
assert(sum(mask(empty,near))<sum(mask(empty,thick)));
assert.notDeepEqual(mask(v,near),mask(v,far));
assert.notDeepEqual(mask(empty,near),mask(empty,near,1,Math.PI/2));
assert.notDeepEqual(mask(v,{gt:block(16,2)}),mask(v,null));
const nearRGB=mask(v,near),farRGB=mask(v,far),center=4*(N*N/2+N/2);
assert(nearRGB[center]>farRGB[center]&&nearRGB[center+1]<farRGB[center+1]);
assert.strictEqual(sum(S.layers(v,S.view(v,0,0,N),'none',1,near)),0);
console.log('Ghost opacity, thickness, depth order, rotation, nesting, colour and image-only checks passed')
