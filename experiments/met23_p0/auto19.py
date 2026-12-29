"""D19 fixed, bounded continuation. State is append-only in private R2."""
import contextlib, io, json, os, re, time, tempfile, traceback
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from . import s19_infer as s, r19_response as r
from .d19_idle import idle, query
from .p1_dispatch import check, ls, read, save, dump, get, sha, connect, cli, IMAGE, INDEX

TASK='met23-p0-20261223T193006-031c45'
PREVIOUS='d24ef9a20d503583b9a8ad70398eeab44efe0dc5'
FIRST='2ab4809b60fb822969946eb9f2ecb2b9d9d2ef1ea1428d58af48a023b911c1c3'
RESPONSE='53525464a4611229bdf7ccbf63e2d07d8f262f48604fe0fd848c8c66508962d6'
TABLE='62ea94e8f596c7c4fd2ee33ceb1ce8dc5cfdba337473b4351e6ffc1c33c4743e'
POOL='3c91ce0bb7767e5e26f953bd0ac7e66c1cf1c77f7986697caf2ab63fac262b88'
FIXED={FIRST:('52445667374',155920184,14956403,'212863c4f3bbabda4d7185fc3d4f2a539bee249318f1d935ad2eebc87f41d764'),
       RESPONSE:('52447832672',155923369,14956888,'af02bd88c67bcd7a21c6eab1a8db8080b1ab554adc62c220eb91bcbb48d5b50b')}
ROOT='private-bench/met23-p1-auto19/'+FIRST+'/'
PREFIX={'sphere19':s.PREFIX,'response19':r.PREFIX,'br19':'private-bench/met23-p1-br19/'}
UNIVERSE={a+'-'+str(i) for a in s.ARMS for i in range(140)}
HERE=Path(__file__).parent
def authorize(e):
    check(e['GITHUB_ACTOR']=='Strange-Noah' and e['GITHUB_REF']=='refs/heads/main')
    check(e['GITHUB_REPOSITORY']==e['NOVO_REPOSITORY']=='Strange-Noah/BrainSeg-Longitudinal')
    check(e['NOVO_APPROVED_WORKSTREAM_REF']=='origin/model/longitudinal-tracking')
    check(re.fullmatch('[0-9a-f]{40}',e['NOVO_SOURCE_SHA']))
    check(e['ENTRYPOINT']=='experiments.met23_p0.auto19' and not e['KERNEL'] and not e['DATASET'])
    check(e['GITHUB_EVENT_NAME']=='workflow_dispatch' or
          (e['GITHUB_EVENT_NAME']=='schedule' and e['MODE']=='recover'))
    if e['MODE']=='formal':
        check(e['FORMAL_TRAINING_AUTHORIZED']==e['FREE_RESOURCE_AUTHORIZED']=='true')
        check(int(e['APPROVED_GPU_BUDGET_SECONDS'])==int(e['GPU_SESSION_SECONDS'])==8400)
    else:
        check(e['MODE'] in ('validate','recover') and e['APPROVED_GPU_BUDGET_SECONDS']=='0')
        check(e['FORMAL_TRAINING_AUTHORIZED']==e['FREE_RESOURCE_AUTHORIZED']=='false')
    return dict(task=TASK,code=e['NOVO_SOURCE_SHA'],first=FIRST,response=RESPONSE,table=TABLE,
                reserve=10800,exit=1380,paid=False,slots=[1,1],scope=['S0','S1','BR'],index=INDEX)

def split(done):
    check(set(done)<=UNIVERSE and len(set(done))==len(done))
    groups={}
    for i in range(140):
        mask=tuple(a for a in s.ARMS if a+'-'+str(i) not in done)
        if mask:groups.setdefault(mask,[]).append(i)
    if not groups:return None
    arms=next(iter(groups))
    return list(arms),groups[arms][:32]

def child(code,fields,history):
    arms,indices=split(fields)
    return dict(s.PINNED,arms=arms,indices=indices,role='sphere19',code=code,index=INDEX,
                parent=s.PARENT,final=s.FINAL,training=False,image=IMAGE['gpu'],phase='P1.1',
                reserve=10800,task=TASK,audits=sha(dump(history)))

def ext():
    return {'p11/fold19.py':(HERE/'br19_fold.py').read_text(),'p11/br19.py':(HERE/'br19.py').read_text()}

def brplan(code,manifest,fold,cursor,resume):
    check(0<=fold<5 and cursor in range(0,2001,250) and bool(cursor)==bool(resume))
    identity=sha(dump([TASK,code,RESPONSE,manifest,POOL,'BR',fold]))
    return dict(role='br19',task=TASK,code=code,science=code,index=INDEX,parent=r.PARENT,pool=POOL,
                bundle=r.PACKAGE,base_code=r.CODE,response=RESPONSE,manifest=manifest,identity=identity,
                extensions={k:sha(v.encode()) for k,v in ext().items()},training=True,gpu=False,arm='BR',
                fold=fold,cursor=cursor,resume=resume,steps=2000,seed=20261223,seconds=32400,image=IMAGE['cpu'])

def names(p):
    if p['role']=='sphere19':
        return {a+'-'+str(i) for a in p['arms'] for i in p['indices']}
    if p['role']=='response19':return r.NAMES-{'final'}
    fold=str(p['fold'])
    return {'BR-'+fold+'-'+str(i) for i in range(p['cursor']+250,2001,250)}|{'scores-BR-'+fold}

def source(p,pin,grant):
    role=p['role']
    text='EXPECTED='+repr(grant)+'\nPIN='+repr(pin)+'\n'+(HERE/'device.py').read_text()+'\n'
    if pin in FIXED:return text+(HERE/('s19_worker.py' if pin==FIRST else 'r19_worker.py')).read_text()
    if role=='sphere19':
        check(tuple(p['arms']) in (('S0',),('S1',),s.ARMS))
        return text+'ARMS='+repr(tuple(p['arms']))+'\n'+(HERE/'auto19_worker.py').read_text()
    check(role=='br19')
    return text+'FILES='+repr(ext())+'\n'+(HERE/'br19_worker.py').read_text()

def stem(p,pin):return 'met23-p1-'+p['role']+'-'+pin[:10]+'-r1'
def base(p,pin):return PREFIX[p['role']]+pin+'/'
def log(*args):
    print('AUTO19',*args,flush=True)
    if os.getenv('GITHUB_STEP_SUMMARY'):
        with open(os.environ['GITHUB_STEP_SUMMARY'],'a') as f:print('-',' '.join(map(str,args)),file=f)

def quota(api,gpu):
    q=query(api.quota_view).gpu_quota
    check(not q.is_pay_to_scale_enabled)
    left=(q.total_time_allowed-q.time_used-q.time_reserved).total_seconds()
    log('FREE',int(left),'RESERVED',int(q.time_reserved.total_seconds()))
    return not gpu or (left>=10800+8400+1380 and q.time_reserved.total_seconds()==0)

def lease(api,ds):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return s.lease_bytes(api,ds)

def inspect_job(api,out,p,pin,claim,check_input=False):
    from kaggle.api.kaggle_api_extended import ApiGetKernelRequest
    label=stem(p,pin)
    slug='mathewzhou/'+label+'-batch'
    ds='mathewzhou/'+label+'-inputs'
    gpu=p['role']=='sphere19'
    req=ApiGetKernelRequest()
    req.user_name,req.kernel_slug=slug.split('/')
    with api.build_kaggle_client() as cl:
        doc=query(cl.kernels.kernels_api_client.get_kernel,req).to_dict()
    m=doc['metadata']
    check(m['isPrivate'] and m['ref']==slug and m['currentVersionNumber']==1 and not m.get('enableTpu'))
    check(bool(m.get('enableGpu'))==gpu and ds in json.dumps(m['datasetDataSources']))
    check(doc['blob']['source']==source(p,pin,claim['grant']))
    state=query(api.kernels_status,slug).status.name
    check(state in ('RUNNING','QUEUED','COMPLETE','ERROR','CANCEL_ACKNOWLEDGED'))
    if state!='QUEUED':
        check(m['dockerImage'].endswith('@sha256:'+p['image']))
        if gpu:check(m['machineShape']=='NvidiaTeslaT4')
    if pin in FIXED:
        run,kid,did,h=FIXED[pin]
        check(str(claim['run'])==run and int(m['id'])==kid and claim['grant']==h)
    else:did=claim['dataset_id']
    if check_input:
        item,=[a for a in query(api.dataset_list,mine=True,search=label) if a.ref==ds]
        check(item.is_private and item.current_version_number==1 and int(item.id)==did)
        check(sha(lease(api,ds))==claim['grant'])
    return dict(id=int(m['id']),version=1,slug=slug,state=state,dataset=did,script=sha(doc['blob']['source'].encode()))

def verify_plan(out,p,pin):
    root=base(p,pin)
    check(json.loads(get(out,root+'plan',pin))==p)
    claim=json.loads(read(out,root+'claim-1',2048))
    check(claim['plan']==pin and claim['code']==p['code'] and claim['seconds']==p['seconds'])
    return claim

def make_br(src,out,p,pin):
    root=base(p,pin)
    ttl=p['seconds']+28800
    def sign(pair,k,put=False):
        client,bucket=pair
        args=dict(Bucket=bucket,Key=k)
        if put:args['IfNoneMatch']='*'
        return client.generate_presigned_url('put_object' if put else 'get_object',Params=args,ExpiresIn=ttl)
    def obj(k):return dict(put=sign(out,k,True),get=sign(out,k))
    table=r.parent.PREFIX+r.PARENT+'/'
    resp=r.PREFIX+RESPONSE+'/'
    final=json.loads(get(out,table+'final',TABLE))
    ref=json.loads(get(out,resp+'final',p['manifest']))
    check(final['records']['pool']==POOL and ref['pool']==POOL and ref['plan']==RESPONSE)
    items={'pool':(table+'pool',POOL),'response-final':(resp+'final',p['manifest'])}
    for i in range(140):
        k='visit-'+str(i)
        items[k]=(table+k,final['records'][k])
        k='response-'+str(i)
        items[k]=(resp+k,ref['records'][k])
    for j in range(p['cursor']+250,2001,250):
        k='B0-%d-%d'%(p['fold'],j)
        items[k]=(table+k,final['records'][k])
    if p['resume']:
        prev,h=p['resume']
        items['resume']=(PREFIX['br19']+prev+'/BR-%d-%d'%(p['fold'],p['cursor']),h)
    def grant(k):
        key,h=items[k]
        check(re.fullmatch('[a-f0-9]{64}',h))
        n=out[0].head_object(Bucket=out[1],Key=key)['ContentLength']
        return k,dict(sha=h,size=n,url=sign(out,key))
    with ThreadPoolExecutor(10) as pool:inputs=dict(pool.map(grant,items))
    outputs={k:dict(obj(root+k),receipt=sign(out,root+k+'.json',True),proof=sign(out,root+k+'.json')) for k in names(p)|{'final'}}
    key='private-bench/bundles/'+p['bundle']+'.tar'
    get(src,key,p['bundle'],16000000)
    return dict(p,formal=True,plan=pin,source=p['code'],attempt=1,outputs=outputs,inputs=inputs,
                expires=int(time.time())+ttl,session=obj(root+'session'),bundle_url=sign(src,key))

def publish(api,out,p,pin,pkg):
    label=stem(p,pin)
    root=base(p,pin)
    gpu=p['role']=='sphere19'
    ds='mathewzhou/'+label+'-inputs'
    slug='mathewzhou/'+label+'-batch'
    check(pkg['plan']==pin and pkg['attempt']==1 and pkg['seconds']==p['seconds'])
    check(set(pkg['outputs'])==names(p)|{'final'} and pkg['formal']==(not gpu))
    check(not any(k.ref==slug for k in query(api.kernels_list,mine=True,search=label)))
    check(not any(d.ref==ds for d in query(api.dataset_list,mine=True,search=label)))
    body=dump(pkg)
    digest=sha(body)
    check(not ls(out,root))
    save(out,root+'plan',dump(p))
    with tempfile.TemporaryDirectory() as tmp:
        data=Path(tmp)/'data'
        job=Path(tmp)/'job'
        data.mkdir()
        job.mkdir()
        (data/'lease.json').write_bytes(body)
        (data/'dataset-metadata.json').write_bytes(dump(dict(id=ds,title=label.replace('-',' ')+' inputs',
                                                      licenses=[dict(name='other')],isPrivate=True)))
        cli('datasets','create','-p',str(data),'-q','-t')
        for i in range(48):
            rows=[d for d in query(api.dataset_list,mine=True,search=label) if d.ref==ds]
            if rows:
                item,=rows
                check(item.is_private and item.current_version_number==1)
                try:raw=lease(api,ds)
                except Exception:pass
                else:
                    check(raw==body and sha(raw)==digest)
                    break
            time.sleep(5)
        else:raise RuntimeError('grant unreadable')
        (job/'main.py').write_text(source(p,pin,digest))
        (job/'kernel-metadata.json').write_bytes(dump(dict(id=slug,title=label.replace('-',' ')+' batch',
            code_file='main.py',language='python',kernel_type='script',is_private=True,enable_gpu=gpu,
            enable_internet=True,dataset_sources=[ds],competition_sources=[],kernel_sources=[])))
        idle(api,cpu_job=not gpu)
        check(quota(api,gpu) and ls(out,root)=={'plan'} and not ls(out,ROOT+'halt'))
        check(pkg['expires']>time.time()+p['seconds']+7200)
        claim=dict(run=os.environ['GITHUB_RUN_ID'],plan=pin,grant=digest,code=p['code'],dataset_id=int(item.id),
                   seconds=p['seconds'],expires=pkg['expires'])
        save(out,root+'claim-1',dump(claim))
        result=cli('kernels','push','-p',str(job),'-t',str(p['seconds']),*(['--accelerator','NvidiaTeslaT4'] if gpu else []))
        check(re.search(r'version\s+1\b',result,re.I))
        log('SUBMITTED',p['role'],pin,slug,1,int(item.id),digest)
    # A submission is never repeated. Subsequent checks only read this exact v1.
    for _ in range(20):
        try:j=inspect_job(api,out,p,pin,claim)
        except Exception:
            time.sleep(12)
            continue
        log('PROVIDER',j['id'],j['state'])
        return
    raise RuntimeError('provider not yet confirmed')

def audit_br(out,p,pin,keys):
    root=base(p,pin)
    done=r.c.audit(out,root,pin,names(p)|{'final'},keys,p['code'])
    check('final' in done)
    v=json.loads(get(out,root+'final',done['final']['sha']))
    start,end,k=p['cursor'],v['cursor'],p['fold']
    check((v['plan'],v['fold'],v['identity'],v['start'])==(pin,k,p['identity'],start))
    check(start<=end<=2000 and end%250==0 and (end>start or v['scored']))
    check([row['cursor'] for row in v['segments']]==list(range(start+250,end+1,250)))
    required={'BR-%d-%d'%(k,i) for i in range(start+250,end+1,250)}
    for row in v['segments']:
        check(done['BR-%d-%d'%(k,row['cursor'])]['sha']==row['sha'] and re.fullmatch('[0-9a-f]{64}',row['stream']))
    if v['scored']:
        required.add('scores-BR-'+str(k))
        check(end==2000)
        name='scores-BR-'+str(k)
        obj=json.loads(get(out,root+name,done[name]['sha']))
        check((obj['arm'],obj['fold'],obj['cursor'],obj['identity'])==('BR',k,2000,p['identity']))
        parent=r.parent.PREFIX+r.PARENT+'/'
        table=json.loads(get(out,parent+'final',TABLE))
        key='scores-'+str(k)
        old=json.loads(get(out,parent+key,table['records'][key]))
        check(len(obj['scores'])==2)
        for part,reference in zip(obj['scores'],old['B0'],strict=True):
            check(set(part)==set(reference))
            for e,values in part.items():
                check(len(values)==len(reference[e]) and all(0<=v<=1 for v in values))
    check(set(done)==required|{'final'} and v['records']=={a:done[a]['sha'] for a in required})
    check(keys==set(done)|{a+'.json' for a in done}|{'plan','claim-1','session'})
    return done,dict(cursor=end,scored=v['scored'],fold=k)

def audit_fields(out,p,pin,keys):
    # Commit progress only after reassembling and hashing each field, including grid and finite checks.
    root=base(p,pin)
    progress=ROOT+'fields/'+pin+'/'
    allowed=names(p)
    found={key[:-5] for key in keys if key.endswith('.json')}
    check(found and found<=allowed|{'final'})
    if 'final' in found:check(found==allowed|{'final'})
    todo=sorted(found-{'final'})
    cached=ls(out,progress)
    check(cached<=set(todo))
    def one(tag):
        if tag in cached:
            mark=json.loads(read(out,progress+tag,2048))
            check(mark==json.loads(read(out,root+tag+'.json',2048)) and mark['plan']==pin and mark['name']==tag)
        else:
            mark=s.verify(out,root,pin,{tag+'.json'},{tag})[tag]
            save(out,progress+tag,dump(mark))
        return tag,mark
    with ThreadPoolExecutor(6) as pool:done=dict(pool.map(one,todo))
    if 'final' in found:
        rec=json.loads(read(out,root+'final.json',2048))
        check(rec['name']=='final' and rec['plan']==pin and rec['source']==s.CODE)
        blob=get(out,root+'final',rec['sha'])
        check(len(blob)==rec['n'] and blob==dump({k:v['sha'] for k,v in done.items()}))
        done['final']=rec
    check(todo)
    return done

def live(api,out,p,pin,claim,j,keys):
    root=base(p,pin)
    found=sorted(k for k in names(p) if k+'.json' in keys)
    if 'session' in keys:
        rec=json.loads(read(out,root+'session',2048))
        check(rec['plan']==pin and rec['lease']==claim['grant'] and rec['devices']==(2 if p['role']=='sphere19' else 0))
        check(claim['expires']>rec['started']+p['seconds'])
        if found:
            tag=found[-1]
            o=json.loads(read(out,root+tag+'.json',2048))
            check(o['name']==tag and o['source']==p['science'] and o['plan']==pin)
            check(len(get(out,root+tag,o['sha'],950000000))==o['n'])
        log(p['role'],j['id'],j['state'],'seconds',int(time.time()-rec['started']),'receipts',len(found),'of',len(names(p)))
        return rec['started']
    check(not found and 'final.json' not in keys)
    log(p['role'],j['id'],j['state'],'no session yet')
    return None

def check_or_launch(api,out,p,pin,armed,watch):
    root=base(p,pin)
    role=p['role']
    receipt=ROOT+'accepted/'+pin
    if ls(out,receipt)=={''}:
        rec=json.loads(read(out,receipt,1000000))
        check(rec['plan']==pin and rec['code']==p['code'] and rec['role']==role and rec['job']['state']=='COMPLETE')
        check(rec['digest']==sha(dump(rec['records'])))
        return rec
    keys=ls(out,root)
    if not keys:
        check(pin not in FIXED and role in ('br19','sphere19'))
        if not armed:
            log('READY',role,pin)
            return
        if not quota(api,role=='sphere19'):
            log('WAIT_QUOTA',role)
            return
        idle(api,cpu_job=role=='br19')
        check(not ls(out,ROOT+'halt'))
        if role=='sphere19':
            s.launch(api,connect(),out,root,pin,1,stem(p,pin),{},8400,arms=p['arms'],indices=p['indices'],
                     publish=lambda api,out,root,label,pkg:publish(api,out,p,pin,pkg))
        else:publish(api,out,p,pin,make_br(connect(),out,p,pin))
        keys=ls(out,root)
    claim=verify_plan(out,p,pin)
    j=inspect_job(api,out,p,pin,claim,True)
    started=live(api,out,p,pin,claim,j,keys)
    if j['state'] in ('QUEUED','RUNNING'):
        if armed and role=='sphere19' and (not started or time.time()-started<600):
            watch.append((p,pin,claim))
        return
    check(started is not None)
    logs=query(api.kernels_logs,j['slug']+'/1')
    check(isinstance(logs,str) and len(logs)>0)
    # Never persist provider logs with grants; retain only the worker's restricted markers.
    markers=re.findall(r'(?:P1_(?:PROGRESS|STOP)|S19_DEVICE|BR19_DEVICE|R19_DEVICE) [A-Za-z0-9@.,_ +\-]{1,340}',logs)
    check(markers and j['state']=='COMPLETE' and not any('P1_STOP' in x or '_stop ' in x for x in markers))
    if not armed:
        log('TERMINAL',role,j['id'],len(keys))
        return
    extra={}
    if role=='sphere19':
        done=audit_fields(out,p,pin,keys)
        check('final' in done or any('paused' in m for m in markers))
    elif role=='response19':
        done=r.verify_response(out,root,pin)
        check(done and 'final' in done)
    else:done,extra=audit_br(out,p,pin,keys)
    check(inspect_job(api,out,p,pin,claim)==j and ls(out,root)==keys)
    rec=dict(job=j,code=p['code'],role=role,plan=pin,producer=claim['run'],records=done,digest=sha(dump(done)),
             controller=os.environ['NOVO_SOURCE_SHA'],audit=os.environ['GITHUB_RUN_ID'],log_sha=sha(logs.encode()),**extra)
    archive=ROOT+'logs/'+pin
    if not ls(out,archive):save(out,archive,dump(markers))
    check(json.loads(read(out,archive,5000000))==markers)
    save(out,receipt,dump(rec))
    log('ACCEPTED',role,pin,len(done),rec['digest'])
    return rec

def already(out,pin,role):
    p=json.loads(get(out,PREFIX[role]+pin+'/plan',pin))
    check(p['role']==role and p['code']==PREVIOUS and p['task']==TASK and p['index']==INDEX and not p['training'])
    if role=='sphere19':
        check(p['arms']==list(s.ARMS) and p['indices']==s.INDICES and p['final']==s.FINAL and p['parent']==s.PARENT)
    else:check(p['parent']==r.PARENT)
    return p

def gpu_line(api,out,code,armed,watch):
    p=already(out,FIRST,'sphere19')
    fields={}
    history=[]
    pin=FIRST
    for _ in range(280):
        check(set(names(p))<=UNIVERSE and not set(fields).intersection(names(p)))
        receipt=check_or_launch(api,out,p,pin,armed,watch)
        if not receipt:return
        records=receipt['records']
        new=set(records)-{'final'}
        check(new and new<=names(p))
        history.append([pin,receipt['digest']])
        fields.update({k:[pin,records[k]['sha']] for k in new})
        if not split(fields):
            check(set(fields)==UNIVERSE)
            seal(out,'sphere19',dict(fields=fields,history=history),armed)
            return
        p=child(code,fields,history)
        pin=sha(dump(p))
    raise ValueError('no progress')

def cpu_line(api,out,code,armed,watch):
    p=already(out,RESPONSE,'response19')
    receipt=check_or_launch(api,out,p,RESPONSE,armed,watch)
    if not receipt:return
    check(set(receipt['records'])==r.NAMES)
    manifest=receipt['records']['final']['sha']
    finished=[]
    for k in range(5):
        cursor,resume=0,None
        for _ in range(9):
            p=brplan(code,manifest,k,cursor,resume)
            pin=sha(dump(p))
            rec=check_or_launch(api,out,p,pin,armed,watch)
            if not rec:return
            check(rec['fold']==k and cursor<=rec['cursor']<=2000)
            if rec['scored']:
                check(rec['cursor']==2000)
                finished.append([pin,rec['records']['scores-BR-'+str(k)]['sha']])
                break
            check(rec['cursor']>cursor)
            cursor=rec['cursor']
            resume=[pin,rec['records']['BR-%d-%d'%(k,cursor)]['sha']]
        else:raise ValueError('fold stalled')
    seal(out,'br19',dict(scores=finished,steps=10000,response=manifest),armed)

def seal(out,role,data,armed):
    key=ROOT+'sealed/'+role
    blob=dump(data)
    if armed and not ls(out,key):save(out,key,blob)
    if armed:check(get(out,key,sha(blob))==blob)
    log('SEALED',role,sha(blob))

def observe(api,out,p,pin,claim):
    limit=time.time()+1650
    while time.time()<limit:
        j=inspect_job(api,out,p,pin,claim)
        keys=ls(out,base(p,pin))
        t=live(api,out,p,pin,claim,j,keys)
        quota(api,True)
        if j['state'] not in ('QUEUED','RUNNING'):
            check(j['state']=='COMPLETE')
            return
        if t and time.time()-t>=600:
            log('WATCH',pin,int(time.time()-t),'seconds',sum(k+'.json' in keys for k in names(p)),'fields')
            return
        time.sleep(55)
    log('DEFERRED_WATCH',pin)

def start():
    from kaggle.api.kaggle_api_extended import KaggleApi
    env=os.environ
    policy=authorize(env)
    code=policy['code']
    out=connect(output=True)
    if ls(out,ROOT+'halt'):
        log('HALTED')
        return
    if ls(out,ROOT+'sealed/')=={'sphere19','br19'}:
        log('DONE','S0 S1 BR')
        return
    key=ROOT+'armed'
    if not ls(out,key):
        if env['MODE']=='formal':
            save(out,key,dump(dict(policy=policy,run=env['GITHUB_RUN_ID'],main=env['GITHUB_SHA'])))
        elif env['MODE']=='recover':
            log('NOT_ARMED')
            return
    armed=env['MODE']!='validate'
    if armed:
        a=json.loads(read(out,key,4096))
        check(a['policy']==policy and re.fullmatch('[0-9a-f]{40}',a['main']) and a['run'].isdigit())
        log('ARMED',a['run'],code)
    api=KaggleApi()
    api.authenticate()
    watch=[]
    failed=False
    for name,fn in [('CPU',cpu_line),('GPU',gpu_line)]:
        try:
            fn(api,out,code,armed,watch)
        except Exception as exc:
            failed=True
            diagnostic(name,exc)
    for task in watch:observe(api,out,*task)
    check(not failed)
    log('CHECKED',env['MODE'])

def diagnostic(stage,exc):
    frames=[Path(f.filename).name+'@'+str(f.lineno) for f in traceback.extract_tb(exc.__traceback__)[-6:]]
    log('STOP',stage,type(exc).__name__,','.join(frames))

if __name__=='__main__':
    try:start()
    except Exception as exc:
        diagnostic('control',exc)
        raise SystemExit(1) from None
