from refs import *
def inventory():
 z=lease('gpu')
 check(z['indices']==list(range(32,64)) and z['parent']==m.s.PARENT)
 idx=json.loads(verified_input(z,'index'))
 check(z['inputs']['index']['sha']==m.INDEX and idx['visits']==m.s.VIS)
 check(len(set(idx['test']))==len(idx['test'])==140 and not set(idx['train'])&set(idx['test']))
 check(len(idx['train'])==606 and not idx['off_grid'] and not idx['prior_differences'])
 pair=storage()
 manifest=m.get(pair,m.s.RAW+'manifests/'+m.s.VIS+'/visits.jsonl',m.s.VIS)
 by={v['exam_id']:v for v in map(json.loads,manifest.splitlines()) if v['exam_id'] in set(idx['test'])}
 check(len(by)==140 and set(idx['groups']['f0'])=={v['patient_id'] for v in by.values()})
 need=set(idx['test'][32:])
 need|={idx['history'][e] for e in list(need) if idx['history'][e]!=None}
 check(need<=set(by))
 paths={by[e]['modalities'][a] for e in need for a in ('t1n','t1c','t2','t2f')}
 def one(path):
  check(re.fullmatch(r'[a-zA-Z0-9_./-]+\.nii\.gz',path) and '..' not in path and not path.startswith('/'))
  key=m.s.RAW+'raw/'+path
  head=pair[0].head_object(Bucket=pair[1],Key=key)
  h=head['Metadata']['sha256']
  check(re.fullmatch('[a-f0-9]{64}',h))
  return sha(path.encode()),dict(key=key,size=head['ContentLength'],sha=h)
 print('scope',len(paths),'block grants',sum(m.s.block_count(idx,a+'-'+str(i),m.UNIVERSE) for a in m.s.ARMS for i in range(32,140)),flush=True)
 with ThreadPoolExecutor(12) as pool:files=dict(pool.map(one,sorted(paths)))
 check(len(files)==len(paths))
 data=dump(dict(files=files,index=m.INDEX,visits=m.s.VIS,indices=list(range(32,140))))
 key=PREF+'inventory/'+sha(data)
 if not m.ls(pair,key):m.save(pair,key,data)
 check(m.get(pair,key,sha(data))==data)
 Path('inventory.sha').write_text(sha(data))
 print('F0_INVENTORY',len(files),sha(data))
marker(inventory)
