from direct19 import *
def resume(gpu,did,expected):
 pair=storage()
 rev=Path('trusted.rev').read_text().strip()
 p=plan(gpu,rev)
 pin=sha(dump(p))
 label=m.stem(p,pin)
 slug='mathewzhou/'+label+'-batch'
 root=PREF+pin+'/'
 ds='mathewzhou/'+label+'-inputs'
 def guard():
  check(m.ls(pair,root)=={'plan'} and m.get(pair,root+'plan',pin)==dump(p))
  check(not any(k.ref==slug for k in query(api.kernels_list,mine=True,search=label)))
 guard()
 item,=[v for v in query(api.dataset_list,mine=True,search=label) if v.ref==ds]
 check(item.is_private and item.current_version_number==1 and int(item.id)==did)
 raw=m.lease(api,ds)
 check(sha(raw)==expected)
 z=json.loads(raw)
 check(z['plan']==pin and z['role']==p['role'] and z['source']==p['science'] and z['bundle']==p['bundle'])
 check(z['attempt']==1 and z['seconds']==p['seconds'] and z['formal']==(not gpu))
 check(set(z['outputs'])==names(gpu,p) and len(z['inputs'])==(505 if gpu else 283))
 if gpu:
  check(z['indices']==list(range(32,140)) and z['parent']==m.s.PARENT and z['inputs']['index']['sha']==m.INDEX and z['inputs']['final']['sha']==m.s.FINAL)
 else:
  check(z['folds']==[1,2,3,4] and z['reference']==REF and z['inputs']['pool']['sha']==m.POOL and z['inputs']['response-final']['sha']==MAN)
 check(request(z['session']['get'],True) is None)
 code=script(gpu,pin,expected)
 print('MOUNT_READY',gpu,did,expected,len(raw),z['expires'],flush=True)
 with tempfile.TemporaryDirectory() as tmp:
  job=Path(tmp)
  (job/'main.py').write_text(code)
  (job/'kernel-metadata.json').write_bytes(dump(dict(id=slug,title=label.replace('-',' ')+' batch',code_file='main.py',language='python',kernel_type='script',is_private=True,enable_gpu=gpu,enable_internet=True,dataset_sources=[ds],competition_sources=[],kernel_sources=[])))
  idle(api,cpu_job=not gpu)
  guard()
  check_predecessor(gpu,lease('gpu' if gpu else 'br'))
  quota(gpu)
  check(z['expires']>time.time()+p['seconds']+600)
  claim=dict(plan=pin,grant=expected,code=rev,dataset_id=did,slug=slug,version=1,seconds=p['seconds'],expires=z['expires'],script=sha(code.encode()),method='direct-prepared')
  m.save(pair,root+'claim-1',dump(claim))
  result=m.cli('kernels','push','-p',str(job),'-t',str(p['seconds']),*(['--accelerator','NvidiaTeslaT4'] if gpu else []))
  check(re.search(r'version\s+1\b',result,re.I))
  print('SUBMITTED',slug,flush=True)
 for _ in range(12):
  try:kid,state=provider(slug,ds,code,gpu)
  except Exception:time.sleep(7)
  else:
   m.save(pair,root+'provider',dump(dict(id=kid,version=1,state=state,slug=slug)))
   return
 raise RuntimeError('status pending')
if __name__=='__main__':marker(lambda:resume(sys.argv[1]=='gpu',int(sys.argv[2]),sys.argv[3]))
