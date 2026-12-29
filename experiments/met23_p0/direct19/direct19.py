"""Owner-approved one-shot private Batch. No scheduling or automatic retry."""
from refs import *
import tempfile
from kaggle.api.kaggle_api_extended import ApiGetKernelRequest
from experiments.met23_p0.d19_idle import idle,query
INV='6f050c4db03856486913781b27d518a5286b9a92930b38cf0935c8cf98584636'
REF='07a646c0364c6fd8d0ab4fe6e0bd10432869b0c367e68e8a9d52c5f29d59232e'
MAN='81d2a76a7e6cf3245964f0069c12bc3e67cabda0d431a89c216981431a01e39c'
AUDIT='3d9ab78e49f3a319358177f0b985b1705ed81ea783cf6273fef6f33d518046e6'
OLD='mathewzhou/met23-p1-sphere19-71d0b5a2e2-r1-batch'
FIRSTBR='mathewzhou/met23-p1-br19-007a11f27a-r1-batch'
def extension():
 return {'p11/fold19.py':(m.HERE/'br19_fold.py').read_text(),'p11/br19.py':Path('direct19_br.py').read_text()}
def plan(gpu,rev):
 check(re.fullmatch('[0-9a-f]{40}',rev))
 if gpu:
  v=m.child(rev,m.s.NAMES,[[m.FIRST,AUDIT]])
  check(v['arms']==['S0','S1'] and v['indices'][0]==32)
  return dict(v,indices=list(range(32,140)),seconds=19320,reserve=3600,exit=1380,one_session=True,
              inventory=INV,previous_cancelled=FIX['gpu'][1],direct=True)
 return dict(role='br19',task=m.TASK,code=rev,science=rev,index=m.INDEX,parent=m.r.PARENT,pool=m.POOL,
             bundle=m.r.PACKAGE,base_code=m.r.CODE,response=m.RESPONSE,manifest=MAN,table=m.TABLE,reference=REF,
             extensions={k:sha(v.encode()) for k,v in extension().items()},training=True,gpu=False,arm='BR',
             folds=[1,2,3,4],cursor=0,steps=2000,seconds=21600,image=m.IMAGE['cpu'],direct=True,
             identities={str(i):m.brplan(rev,MAN,i,0,None)['identity'] for i in range(1,5)})
def script(gpu,pin,h):
 prefix='EXPECTED='+repr(h)+'\nPIN='+repr(pin)+'\n'+(m.HERE/'device.py').read_text()+'\n'
 if gpu:return prefix+"ARMS=('S0','S1')\n"+Path('direct19_gpu_worker.py').read_text()
 return prefix+'FILES='+repr(extension())+'\n'+Path('direct19_cpu_worker.py').read_text()
def check_predecessor(gpu,z):
 if gpu:
  check(query(api.kernels_status,OLD).status.name=='CANCEL_ACKNOWLEDGED')
  check(request(z['session']['get'],True) is None)
  check(z['parent']==m.s.PARENT and z['indices']==list(range(32,64)) and z['bundle']==m.s.PACKAGE)
  check(z['inputs']['index']['sha']==m.INDEX and z['inputs']['final']['sha']==m.s.FINAL)
  check(z['inputs']['visits']['sha']==m.s.VIS)
  check(query(api.kernels_status,'mathewzhou/met23-p1-sphere19-2ab4809b60-r1-batch').status.name=='COMPLETE')
 else:
  check(query(api.kernels_status,FIRSTBR).status.name=='COMPLETE')
  check(z['fold']==0 and z['response']==m.RESPONSE and z['manifest']==MAN and z['pool']==m.POOL)
  final=json.loads(verified_output(z,'final'))
  check(final['scored'] and final['cursor']==2000 and final['fold']==0)
  check([o['cursor'] for o in final['segments']]==list(range(250,2001,250)))
  check(z['inputs']['response-final']['sha']==MAN and z['inputs']['pool']['sha']==m.POOL)
def names(gpu,p):
 if gpu:return m.names(p)|{'final'}
 return {'final'}|{f'BR-{i}-{k}' for i in range(1,5) for k in range(250,2001,250)}|{a+str(i) for a in ('fold-','scores-BR-') for i in range(1,5)}
def grants(pair,p,pin,gpu,z):
 c,b=pair
 root=PREF+pin+'/'
 ends=int(z['expires'])-300
 check(ends>time.time()+p['seconds']+1800)
 ttl=ends-int(time.time())+60
 def sign(key,put=False):
  args={'Bucket':b,'Key':key}
  if put:args['IfNoneMatch']='*'
  return c.generate_presigned_url('put_object' if put else 'get_object',Params=args,ExpiresIn=ttl)
 def obj(k):return dict(get=sign(k),put=sign(k,True))
 def inp(key,h,n):return dict(sha=h,size=n,url=sign(key))
 if gpu:
  idx=json.loads(verified_input(z,'index'))
  inv=json.loads(m.get(pair,PREF+'inventory/'+INV,INV))
  check(inv['index']==m.INDEX and inv['indices']==p['indices'] and inv['visits']==m.s.VIS)
  inputs={k:v for k,v in z['inputs'].items() if k in ('index','visits','final') or k.startswith(('S0-7500','S1-7500'))}
  check(len(inputs)>5 and len(inv['files'])==432)
  for k,o in inv['files'].items():
   check(o['key'].startswith(m.s.RAW+'raw/') and '..' not in o['key'])
   inputs[k]=inp(o['key'],o['sha'],o['size'])
  check(set(inputs)==set(inv['files'])|{'visits','index','final'}|{k for k in z['inputs'] if k.startswith(('S0-7500','S1-7500'))})
  for a in m.s.ARMS:
   tag=a+'-7500'
   check(tag in inputs and tag+'-0' in inputs)
 else:
  inputs={k:v for k,v in z['inputs'].items() if k in ('pool','response-final') or k.startswith(('response-','visit-'))}
  check(len(inputs)==282)
  key=PREF+'references/'+REF
  data=m.get(pair,key,REF)
  check(len(json.loads(data)['records'])==32)
  inputs['reference']=inp(key,REF,len(data))
 outputs={}
 for name in sorted(names(gpu,p)):
  key=root+name
  out=dict(obj(key),proof=sign(key+'.json'),receipt=sign(key+'.json',True))
  if gpu and name!='final':
   out['blocks']=[obj(key+'.block'+str(i)) for i in range(m.s.block_count(idx,name,m.UNIVERSE))]
  outputs[name]=out
 k='private-bench/bundles/'+p['bundle']+'.tar'
 m.get(pair,k,p['bundle'],16000000)
 return dict(p,plan=pin,formal=not gpu,attempt=1,source=p['science'],inputs=inputs,outputs=outputs,
             session=obj(root+'session'),completed={},expires=ends,bundle_url=sign(k))
def quota(gpu):
 q=query(api.quota_view).gpu_quota
 check(not q.is_pay_to_scale_enabled)
 left=(q.total_time_allowed-q.time_used-q.time_reserved).total_seconds()
 if gpu:check(left>=19320+1380+3600 and q.time_reserved.total_seconds()==0)
 print('FREE',gpu,left,flush=True)
def provider(slug,ds,code,gpu):
 req=ApiGetKernelRequest()
 req.user_name,req.kernel_slug=slug.split('/')
 with api.build_kaggle_client() as cl:doc=query(cl.kernels.kernels_api_client.get_kernel,req).to_dict()
 md=doc['metadata']
 check(md['isPrivate'] and md['ref']==slug and md['currentVersionNumber']==1 and not md.get('enableTpu'))
 check(bool(md.get('enableGpu'))==gpu and ds in json.dumps(md['datasetDataSources']))
 check(doc['blob']['source']==code)
 state=query(api.kernels_status,slug).status.name
 print('PRIVATE_V1',int(md['id']),slug,state,'gpu',gpu,'source',sha(code.encode()),flush=True)
 return int(md['id']),state
def publish(gpu):
 rev=Path('trusted.rev').read_text().strip()
 p=plan(gpu,rev)
 pin=sha(dump(p))
 pair=storage()
 root=PREF+pin+'/'
 label=m.stem(p,pin)
 slug='mathewzhou/'+label+'-batch'
 ds='mathewzhou/'+label+'-inputs'
 tag='gpu' if gpu else 'br'
 print('PLAN',tag,pin,slug,flush=True)
 quota(gpu)
 check(not m.ls(pair,root))
 check(not any(k.ref==slug for k in query(api.kernels_list,mine=True,search=label)))
 check(not any(d.ref==ds for d in query(api.dataset_list,mine=True,search=label)))
 z=lease(tag)
 check_predecessor(gpu,z)
 pkg=grants(pair,p,pin,gpu,z)
 body=dump(pkg)
 h=sha(body)
 code=script(gpu,pin,h)
 print('MANIFEST',tag,len(body),h,len(pkg['inputs']),len(pkg['outputs']),pkg['expires'],flush=True)
 check(len(pkg['outputs'])==(217 if gpu else 41))
 m.save(pair,root+'plan',dump(p))
 with tempfile.TemporaryDirectory() as tmp:
  data=Path(tmp)/'data'
  job=Path(tmp)/'job'
  data.mkdir()
  job.mkdir()
  (data/'lease.json').write_bytes(body)
  (data/'dataset-metadata.json').write_bytes(dump(dict(id=ds,title=label.replace('-',' ')+' inputs',licenses=[dict(name='other')],isPrivate=True)))
  m.cli('datasets','create','-p',str(data),'-q','-t')
  for i in range(32):
   items=[d for d in query(api.dataset_list,mine=True,search=label) if d.ref==ds]
   if items:
    item,=items
    check(item.is_private and item.current_version_number==1)
    try:raw=m.lease(api,ds)
    except Exception:pass
    else:
     check(raw==body and sha(raw)==h)
     break
   time.sleep(5)
  else:raise RuntimeError('grant pending')
  print('MOUNT_READY',tag,int(item.id),h,flush=True)
  (job/'main.py').write_text(code)
  (job/'kernel-metadata.json').write_bytes(dump(dict(id=slug,title=label.replace('-',' ')+' batch',code_file='main.py',
      language='python',kernel_type='script',is_private=True,enable_gpu=gpu,enable_internet=True,dataset_sources=[ds],competition_sources=[],kernel_sources=[])))
  idle(api,cpu_job=not gpu)
  check_predecessor(gpu,z)
  quota(gpu)
  check(m.ls(pair,root)=={'plan'} and pkg['expires']>time.time()+p['seconds']+600)
  claim=dict(plan=pin,grant=h,code=rev,dataset_id=int(item.id),slug=slug,version=1,
             seconds=p['seconds'],expires=pkg['expires'],script=sha(code.encode()),method='direct')
  m.save(pair,root+'claim-1',dump(claim))
  result=m.cli('kernels','push','-p',str(job),'-t',str(p['seconds']),*(['--accelerator','NvidiaTeslaT4'] if gpu else []))
  check(re.search(r'version\s+1\b',result,re.I))
  print('SUBMITTED',tag,slug,flush=True)
 for _ in range(10):
  try:kid,state=provider(slug,ds,code,gpu)
  except Exception:time.sleep(8)
  else:
   m.save(pair,root+'provider',dump(dict(id=kid,version=1,state=state,slug=slug)))
   return
 raise RuntimeError('read status')
if __name__=='__main__':
 check(sys.argv[1] in ('gpu','br'))
 marker(lambda:publish(sys.argv[1]=='gpu'))
