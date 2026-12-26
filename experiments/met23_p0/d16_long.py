"""Single D16 TRAIN-only paired update segment. No resume or input overrides."""
from . import p1_dispatch as c
from .p1_dispatch import dump,sha,check,get,read,ls,save,connect,INDEX,ROOT,WEIGHTS,RAW,VIS,ARCH,IMAGE
from concurrent.futures import ThreadPoolExecutor
import re,time,json,os,hashlib,traceback
from pathlib import Path
from .p1_long import targets,provider,TARGET
from .dispatch import cli
import tempfile,zipfile

PINNED={'arms': ['S0', 'S1'], 'bundle': '9d4495be7e221ee15959d20e8c0c03c38dcbeded7bb7f6d655d72ff2ded2fa03', 'bytes': 5795840, 'members': 623, 'science': '02baf6ec8b7de5a1358f3f0e6532cb160adccedb', 'seconds': 32400, 'steps': 7500}
CODE=PINNED['science']
PACKAGE=PINNED['bundle']
ARMS=('S0','S1')
REQUIRED={a+'-'+str(i) for a in ARMS for i in range(250,7501,250)}|{'final','native'}
PREVIOUS='mathewzhou/met23-d15-41b26cb47adb-batch'

def authorize(e):
    check(e['GITHUB_ACTOR'] == 'Strange-Noah' and e['GITHUB_REF'] == 'refs/heads/main')
    check(e['GITHUB_EVENT_NAME'] == 'workflow_dispatch')
    check(e['GITHUB_REPOSITORY'] == e['NOVO_REPOSITORY'] == 'Strange-Noah/BrainSeg-Longitudinal')
    check(e['NOVO_APPROVED_WORKSTREAM_REF'] == 'origin/model/longitudinal-tracking')
    check(re.fullmatch('[a-f0-9]{40}', e['NOVO_SOURCE_SHA']))
    check(e['ENTRYPOINT'] == 'experiments.met23_p0.d16_long')
    check(e['MODE'] in ('formal', 'collect') and not e['KERNEL'] and not e['DATASET'])
    check(e['FREE_RESOURCE_AUTHORIZED']=='true' and e['FORMAL_TRAINING_AUTHORIZED']=='true')
    check(int(e['APPROVED_GPU_BUDGET_SECONDS']) == 32400 and int(e['GPU_SESSION_SECONDS']) == 32400)
    check(PINNED['seconds']==32400 and PINNED['arms']==list(ARMS) and PINNED['steps']==7500)
    return dict(role='d16',source=CODE,code=e['NOVO_SOURCE_SHA'],parent=TARGET,reserve=10800,bundle=PACKAGE,
                index=INDEX,arms=list(ARMS),steps=7500,batch=2,task='met23-p0-20261223T193006-031c45',
                phase='P1.1',formal=True,seconds=32400,image=IMAGE['gpu'])

def wait_for_slot(api):
    from kaggle.api.kaggle_api_extended import ApiGetKernelRequest
    q=ApiGetKernelRequest()
    q.user_name,q.kernel_slug=PREVIOUS.split('/')
    until=time.monotonic()+4200
    last=''
    while True:
        with api.build_kaggle_client() as client:
            m=client.kernels.kernels_api_client.get_kernel(q).to_dict()['metadata']
        check(m['ref']==PREVIOUS and int(m['id'])==155282978 and m['currentVersionNumber']==1
              and m['isPrivate'] and m['enableGpu'])
        state=api.kernels_status(PREVIOUS).status.name.upper()
        if last!=state:print('D16_PRIOR',155282978,1,state,flush=True)
        last=state
        if state in ('COMPLETE','ERROR','CANCEL_ACKNOWLEDGED'):return
        check(state in ('RUNNING','QUEUED','CANCEL_REQUESTED') and time.monotonic()<until)
        time.sleep(45)

def idle(api):
    for k in api.kernels_list(mine=True, sort_by='dateRun', page_size=30):
        if k.ref.startswith('mathewzhou/'):
            check(api.kernels_status(k.ref).status.name in ('COMPLETE','ERROR','CANCEL_ACKNOWLEDGED'))
    check(api.kernels_status(PREVIOUS).status.name in ('COMPLETE','ERROR','CANCEL_ACKNOWLEDGED'))

def verify(out,base,pin,keys):
    done={}
    def one(key):
        r=json.loads(read(out,base+key+'.json',2048))
        tag=r['name']
        check(r['plan']==pin and r['source']==CODE)
        b=get(out,base+key,r['sha'],10000000 if key=='native' else 20000)
        check(len(b)==r['n'])
        obj=json.loads(b)
        if key=='native':
            check(tag==key and obj['identity']['plan']==pin and len(obj['records'])==606)
            check(sum(len(row['radii']) for row in obj['records'])==8133)
        elif key=='final':
            check(tag==key and set(obj)==set(ARMS) and all(obj[a]['cursor']==7500 for a in ARMS))
        else:
            arm=key.split('-')[0]
            k=obj['cursor']
            check(arm in ARMS and arm==obj['arm'] and 0<k<=7500 and obj['identity']==sha(dump([pin,arm])))
            check((key in REQUIRED and key==tag==arm+'-'+str(k)) or
                  (re.fullmatch(arm+'-pause-[0-9]+',key) and tag==key+'-'+str(k)))
            check(1<=len(obj['parts'])<=36)
            h=hashlib.sha256();n=0
            for i,expected in enumerate(obj['parts']):
                chunk=get(out,base+key+'.block'+str(i),expected,24*1024*1024)
                h.update(chunk);n+=len(chunk)
            check(n==obj['n'] and h.hexdigest()==obj['sha'])
            check(re.fullmatch('[0-9a-f]{64}',obj['stream']))
            return tag,dict(r,object=key,stream=obj['stream'])
        return tag,dict(r,object=key)
    tasks=sorted(k[:-5] for k in keys if k.endswith('.json') and k[:-5] in keys)
    with ThreadPoolExecutor(8) as pool:done.update(pool.map(one,tasks))
    check(len(done)==len(tasks))
    for tag in done:
        if tag.startswith('S0-'):
            peer='S1-'+tag[3:]
            check(peer in done and done[tag]['stream']==done[peer]['stream'])
        if tag.startswith('S1-'):check('S0-'+tag[3:] in done)
    if 'final' in done:
        result=json.loads(read(out,base+'final',20000))
        check(set(done)>=REQUIRED and all(result[a]['sha']==done[a+'-7500']['sha'] for a in ARMS))
    print('P1_VERIFIED',len(done),sha(dump(done)),flush=True)
    return done

def submit(api,out,base,stem,pkg):
    check(pkg['role']=='d16' and pkg['attempt']==1 and pkg['seconds']==32400)
    gpu=True
    attempt,seconds,pin,grants=(pkg[k] for k in ('attempt','seconds','plan','inputs'))
    body=dump(pkg);digest=sha(body)
    dataset='mathewzhou/'+stem+'-inputs';kernel='mathewzhou/'+stem+'-batch'
    check(not any(d.ref==dataset for d in api.dataset_list(mine=True,search=stem)))
    check(not any(k.ref==kernel for k in api.kernels_list(mine=True,search=stem)))
    def quota():
        q=api.quota_view().gpu_quota
        check(not q.is_pay_to_scale_enabled)
        left=(q.total_time_allowed-q.time_used-q.time_reserved).total_seconds()
        check(left>=10800+seconds+1200+180)
        print('D16_FREE',int(left),flush=True)
    idle(api)
    quota()
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp);data=path/'data';data.mkdir()
        (data/'lease.json').write_bytes(body)
        (data/'dataset-metadata.json').write_bytes(dump(dict(id=dataset,title=stem.replace('-',' ')+' inputs',licenses=[dict(name='other')],isPrivate=True)))
        save(out,base+'claim-'+str(attempt),dump(dict(run=os.environ['GITHUB_RUN_ID'],plan=pin,grant=digest,
            code=os.environ['NOVO_SOURCE_SHA'],seconds=seconds,expires=pkg['expires'])))
        cli('datasets','create','-p',str(data),'-q','-t')
        for _ in range(32):
            try:
                items = [d for d in api.dataset_list(mine=True, search=stem) if d.ref == dataset]
                if items:
                    break
            except Exception:
                pass
            time.sleep(5)
        else:
            raise RuntimeError('input pending')
        check(len(items) == 1 and items[0].is_private and items[0].current_version_number == 1)
        for _ in range(30):
            try:
                api.dataset_download_files(dataset, path=tmp, force=True, quiet=True)
                with zipfile.ZipFile(next(path.glob('*.zip'))) as archive:
                    check(archive.namelist() == ['lease.json'] and archive.read('lease.json') == body)
                break
            except Exception:
                time.sleep(5)
        else:
            raise RuntimeError('input readback')
        folder=path/'job';folder.mkdir()
        source='EXPECTED='+repr(digest)+'\nPIN='+repr(pin)+'\n'
        source+=Path(__file__).with_name('device.py').read_text()+'\n'+Path(__file__).with_name('d16_worker.py').read_text()
        (folder/'main.py').write_text(source)
        (folder/'kernel-metadata.json').write_bytes(dump(dict(id=kernel,title=stem.replace('-',' ')+' batch',code_file='main.py',
          language='python',kernel_type='script',is_private=True,enable_gpu=gpu,enable_internet=True,dataset_sources=[dataset],competition_sources=[],kernel_sources=[])))
        idle(api)
        quota()
        result=cli('kernels','push','-p',str(folder),'-t',str(seconds),*(['--accelerator','NvidiaTeslaT4'] if gpu else []))
        check(re.search(r'version\s+1\b',result,re.I))
        print('D16_SUBMITTED',pin,kernel,1,int(items[0].id),digest,len(grants),pkg['expires'],flush=True)

def launch(api,src,out,base,pin,attempt,stem,done,seconds,index):
    check(not done and attempt==1 and seconds==32400)
    approved=targets(api,out)
    check(len(get(src,'private-bench/bundles/'+PACKAGE+'.tar',PACKAGE,16000000))==PINNED['bytes'])
    ttl=seconds+14400
    def sign(pair,k,put=False):
        client,bucket=pair
        params=dict(Bucket=bucket,Key=k)
        if put:params['IfNoneMatch']='*'
        return client.generate_presigned_url('put_object' if put else 'get_object',Params=params,ExpiresIn=ttl)
    inputs={}
    def add(name,pair,key,h=None,n=None):
        if n is None:
            head=pair[0].head_object(Bucket=pair[1],Key=key)
            h=h or head['Metadata']['sha256'];n=head['ContentLength']
        check(re.fullmatch('[a-f0-9]{64}',h))
        inputs[name]=dict(sha=h,size=n,url=sign(pair,key))
    add('index',out,ROOT+INDEX+'.json',INDEX)
    vk=RAW+'manifests/'+VIS+'/visits.jsonl'
    add('visits',src,vk,VIS)
    add('long',src,ARCH+'private/long/'+WEIGHTS['long'],WEIGHTS['long'])
    for key,(prefix,r) in approved.items():
        if key!='weights':add('targets' if key=='final' else key.replace('case-','target-'),out,prefix+key,r['sha'],r['n'])
    train=set(index['train'])
    by={x['exam_id']:x for x in map(json.loads,get(src,vk,VIS).splitlines()) if x['exam_id'] in train}
    check(len(by)==606 and not train&set(index['test']) and len({x['patient_id'] for x in by.values()})==168)
    paths={x['modalities'][k] for x in by.values() for k in ('t1n','t1c','t2','t2f')}
    paths.update(x['segmentation'] for x in by.values())
    def grant(path):
        check(re.fullmatch(r'[a-zA-Z0-9_./-]+\.nii\.gz',path) and '..' not in path and not path.startswith('/'))
        add(sha(path.encode()),src,RAW+'raw/'+path)
    with ThreadPoolExecutor(12) as pool:list(pool.map(grant,sorted(paths)))
    outputs={}
    def obj(k,write):
        v=dict(get=sign(out,k))
        if write:v['put']=sign(out,k,True)
        return v
    for tag in (REQUIRED-set(done))|set(done)|{a+'-pause-'+str(attempt) for a in ARMS}:
        key=base+(done[tag]['object'] if tag in done else tag)
        write=tag not in done
        rec=obj(key,write)
        if write:rec.update(receipt=sign(out,key+'.json',True),proof=sign(out,key+'.json'))
        if tag not in ('native','final'):rec['blocks']=[obj(key+'.block'+str(i),write) for i in range(36)]
        outputs[tag]=rec
    pkg=dict(plan=pin,role='d16',formal=True,attempt=attempt,source=CODE,inputs=inputs,outputs=outputs,
             completed=done,expires=int(time.time())+ttl,seconds=seconds,bundle=PACKAGE,
             bundle_url=sign(src,'private-bench/bundles/'+PACKAGE+'.tar'))
    submit(api,out,base,stem,pkg)

def start():
    from kaggle.api.kaggle_api_extended import KaggleApi
    plan=dump(authorize(os.environ))
    mode=os.environ['MODE']
    pin=sha(plan)
    base='private-bench/met23-p1-d16/'+pin+'/'
    stem='met23-p1-d16-'+pin[:10]+'-r1'
    print('D16_PLAN',pin,PACKAGE,flush=True)
    api=KaggleApi()
    api.authenticate()
    src,out=connect(),connect(output=True)
    keys=ls(out,base)
    if mode=='formal':
        check(not keys and not ls(out,'private-bench/met23-p1-d16/'))
        wait_for_slot(api)
        idle(api)
        index=json.loads(get(out,ROOT+INDEX+'.json',INDEX))
        check(index['weights']==WEIGHTS and not index['off_grid'] and not index['prior_differences'] and index['visits']==VIS)
        if 'plan' not in keys:save(out,base+'plan',plan)
        check(get(out,base+'plan',pin)==plan and ls(out,base)=={'plan'})
        check(not any(k.ref.startswith('mathewzhou/met23-p1-d16-') for k in api.kernels_list(mine=True,sort_by='dateRun',page_size=30)))
        launch(api,src,out,base,pin,1,stem,{},32400,index)
        return
    check(mode=='collect' and get(out,base+'plan',pin)==plan)
    claim=json.loads(read(out,base+'claim-1',2048))
    check(claim['plan']==pin and claim['code']==os.environ['NOVO_SOURCE_SHA'] and claim['seconds']==32400)
    slug='mathewzhou/'+stem+'-batch'
    state=provider(api,slug,True)
    if state not in ('COMPLETE','ERROR','CANCEL_ACKNOWLEDGED'):return
    logs=api.kernels_logs(slug+'/1')
    done=verify(out,base,pin,keys)
    check(state=='COMPLETE' and 'native' in done and 'D16_DEVICE T4 2' in logs and 'P1_PROGRESS start16 '+pin in logs)
    last=max(int(k.split('-')[-1]) for k in done if k.startswith('S0-'))
    check(all(a+'-'+str(k) in done for k in range(250,last+1,250) for a in ARMS))
    tags=[a+('-' if last%250==0 else '-pause-1-')+str(last) for a in ARMS]
    check('P1_PROGRESS saved16 '+str(last)+' '+' '.join(done[k]['sha'] for k in tags) in logs)
    if 'final' in done:
        check(last==7500 and 'P1_PROGRESS complete16 7500 '+done['final']['sha'] in logs)
        print('D16_ACCEPTED',pin,last,done['final']['sha'],flush=True)
    else:
        check(0<last<7500 and 'P1_PROGRESS paused16 '+str(last) in logs)
        print('D16_PAUSED',pin,last,sha(dump(done)),flush=True)

if __name__=='__main__':
    try:start()
    except Exception as exc:
        print('D16_STOP',type(exc).__name__,[f.lineno for f in traceback.extract_tb(exc.__traceback__) if f.filename==__file__])
        raise RuntimeError('Private pair stopped') from None
