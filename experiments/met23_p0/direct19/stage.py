from refs import *
def stage():
 import torch
 z=lease('table')
 print('table verified',flush=True)
 raw=verified_output(z,'final',m.TABLE)
 v=json.loads(raw)
 check(v['records']['pool']==m.POOL)
 def one(key):
  b=verified_output(z,key,v['records'][key])
  obj=torch.load(io.BytesIO(b),weights_only=True,map_location='cpu')
  check(key=='B0-%d-%d'%(obj['fold'],obj['cursor']))
  return key,dict({k:obj[k] for k in ('fold','cursor','arm','seed','stream','mean','sd')},sha=sha(b))
 with ThreadPoolExecutor(5) as pool:out=dict(pool.map(one,['B0-%d-%d'%(k,s) for k in range(1,5) for s in range(250,2001,250)]))
 # No patient records, tensors or credentials are retained.
 data=dump(dict(records=out,table=m.TABLE))
 pair=storage()
 key=PREF+'references/'+sha(data)
 if not m.ls(pair,key):m.save(pair,key,data)
 check(m.get(pair,key,sha(data))==data)
 Path('reference.sha').write_text(sha(data))
 print('REFERENCE',len(out),len(data),sha(data),flush=True)
marker(stage)
