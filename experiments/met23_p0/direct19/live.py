from direct19 import *
def report(gpu):
 rev=Path('trusted.rev').read_text().strip()
 p=plan(gpu,rev)
 pin=sha(dump(p));pair=storage()
 root=PREF+pin+'/'
 keys=m.ls(pair,root)
 if 'claim-1' not in keys:
  print('NO_CLAIM',pin,len(keys));return
 check(m.get(pair,root+'plan',pin)==dump(p))
 claim=json.loads(m.read(pair,root+'claim-1',2048))
 slug=claim['slug'];ds='mathewzhou/'+m.stem(p,pin)+'-inputs'
 check(slug=='mathewzhou/'+m.stem(p,pin)+'-batch' and claim['plan']==pin and claim['code']==rev and claim['version']==1)
 script_text=script(gpu,pin,claim['grant'])
 check(sha(script_text.encode())==claim['script'])
 kid,state=provider(slug,ds,script_text,gpu)
 rec=dict(time=datetime.datetime.now().astimezone().isoformat(timespec='seconds'),id=kid,slug=slug,version=1,private=True,state=state,plan=pin,gpu=gpu,grant_id=claim['dataset_id'],manifest=claim['grant'],expires=claim['expires'],script=claim['script'],session=False)
 if claim.get('method')=='direct-prepared':
  body=m.lease(api,ds)
  check(sha(body)==claim['grant'])
  z=json.loads(body)
  check(z['plan']==pin and set(z['outputs'])==names(gpu,p))
  raw=request(z['session']['get'],True)
  if raw:
   sess=json.loads(raw)
   check(sess['lease']==claim['grant'] and sess['plan']==pin and sess['devices']==(2 if gpu else 0))
   rec.update(session=True,start=sess['started'],elapsed=int(time.time()-sess['started']),devices=sess['devices'])
   selected=['final']+([arm+'-'+str(i) for i in range(32,40) for arm in ('S0','S1')] if gpu else ['BR-1-'+str(i) for i in range(250,2001,250)])
   def inspect(k):
    pr=request(z['outputs'][k]['proof'],True)
    if pr is None:return
    proof=json.loads(pr)
    check(proof['plan']==pin and proof['name']==k and proof['source']==p['science'])
    return k
   with ThreadPoolExecutor(5) as pool:hits=list(filter(None,pool.map(inspect,selected)))
   rec.update(sampled=len(selected),sample_hits=len(hits))
   if hits:
    k=hits[0] if 'final' in hits else hits[-1]
    verified_output(z,k)
    rec['verified']=k
 elif 'session' in keys:
  sess=json.loads(m.read(pair,root+'session',2048))
  check(sess['lease']==claim['grant'] and sess['plan']==pin and sess['devices']==(2 if gpu else 0))
  rec.update(session=True,start=sess['started'],elapsed=int(time.time()-sess['started']),devices=sess['devices'])
  hits=sorted(n for n in names(gpu,p) if n+'.json' in keys)
  rec.update(receipts=len(hits),blocks=sum('.block' in k for k in keys))
  if hits:
   k=hits[-1]
   proof=json.loads(m.read(pair,root+k+'.json',2048))
   check(proof['plan']==pin and proof['name']==k and proof['source']==p['science'])
   check(len(m.get(pair,root+k,proof['sha'],30000000))==proof['n'])
   rec['verified']=k
 if gpu:
  q=query(api.quota_view).gpu_quota
  check(not q.is_pay_to_scale_enabled)
  rec['free']=(q.total_time_allowed-q.time_used-q.time_reserved).total_seconds()
  rec['reserved']=q.time_reserved.total_seconds()
 print(dump(rec).decode(),flush=True)
 with Path('status.ndjson').open('ab') as f:f.write(dump(rec)+b'\n')
if __name__=='__main__':marker(lambda:report(sys.argv[1]=='gpu'))
