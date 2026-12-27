"""D18. One private Batch continuation from the authenticated D17 pair."""
from . import d17_continue as prev
from .d16_long import idle
from . import p1_dispatch as c
from .p1_dispatch import dump,sha,check,get,read,ls,save,connect,INDEX,ROOT,WEIGHTS,RAW,VIS,ARCH,IMAGE
from concurrent.futures import ThreadPoolExecutor
import re,time,json,os,hashlib,traceback
from pathlib import Path
from .p1_long import targets,provider,TARGET
from .dispatch import cli
import tempfile,zipfile

PINNED={'arms': ['S0', 'S1'], 'bundle': '77b66eba7d049ff917f12b241662abe792cf45abd84fb56bf5e677c278adb1fd', 'bytes': 5826560, 'members': 627, 'science': 'dadefd5341be63c61df84bcaeab3e078a21363d9', 'seconds': 28800, 'steps': 7500}
CODE=PINNED['science']
PACKAGE=PINNED['bundle']
ARMS=('S0','S1')
PARENT='fb10a463971c1f151db8b605f393959d6d773b03624a1fd1f9018d89f7237e60'
PARENT_SOURCE='6ef1d42b17e571beac116c0570891ef6fde2b4ed'
NATIVE_PLAN='872d05cefc569c62c6d55ba2bf601a4da378e8f7cecb1826ec63d99b79f4031d'
NATIVE='d412404838b870e59232fbf27854a1c2f4e9abceca8c4c46bf1451b039f609f7'
BEGIN=5250
META={'S0': '299d6b79973b9c87b8942a1250590d90ba0980be417c06c150822b5c3282658b', 'S1': '82eaab940ea035fd35cbcdd6005388946220c12ff31c67b4071cd1ed5c4dddc2'}
FULL={'S0': 'd8d5b87064b0eafc6b62625283d1ccda36c2f9de1a5baa22dfde42db8a38a6ea', 'S1': 'fe6957a4a0cc1668f2a4ce2b4278d9779dad9c66abf2eed3a698fc53ad8dc29e'}
STREAM='fd01ee9759377be734ed91e2dff52f0a8397b71bee78c4a95279ae186e4a3f9c'


ROOT16=prev.ROOT16
ROOT17=prev.PREFIX+PARENT+'/'
PRODUCER='c74d5ee22934ca241c226f964af1bb4e22a8ef10'
GRANT='0e29957827fc5b8b95f1aeb80e39878b403cf9932f14104da6c05ca522e71508'
HISTORY='fd127180de72151c2b6ffbf28c3e88849b09deea66665c4e2c6609bf30118855'
PREFIX='private-bench/met23-p1-d18/'
HEALTH={'health-'+str(k) for k in (5251,5260,5275,5300,5325,5350,5375,5400)}
REQUIRED={a+'-'+str(i) for a in ARMS for i in range(5500,7501,250)}|{'final','restored'}|HEALTH
BEFORE={'native','S0-5250','S1-5250'}
def authorize(e):
    check(e['GITHUB_ACTOR'] == 'Strange-Noah' and e['GITHUB_REF'] == 'refs/heads/main')
    check(e['GITHUB_EVENT_NAME'] == 'workflow_dispatch')
    check(e['GITHUB_REPOSITORY'] == e['NOVO_REPOSITORY'] == 'Strange-Noah/BrainSeg-Longitudinal')
    check(e['NOVO_APPROVED_WORKSTREAM_REF'] == 'origin/model/longitudinal-tracking')
    check(re.fullmatch('[a-f0-9]{40}', e['NOVO_SOURCE_SHA']))
    check(e['ENTRYPOINT'] == 'experiments.met23_p0.d18_continue')
    check(e['MODE'] in ('formal', 'collect') and not e['KERNEL'] and not e['DATASET'])
    if e['MODE']=='formal':
        check(e['FREE_RESOURCE_AUTHORIZED']=='true' and e['FORMAL_TRAINING_AUTHORIZED']=='true')
        check(int(e['APPROVED_GPU_BUDGET_SECONDS'])==int(e['GPU_SESSION_SECONDS'])==28800)
    else:
        check(e['FREE_RESOURCE_AUTHORIZED']=='false' and e['FORMAL_TRAINING_AUTHORIZED']=='false')
        check(int(e['APPROVED_GPU_BUDGET_SECONDS'])==0)
    check(PINNED['seconds']==28800 and PINNED['steps']==7500 and PINNED['arms']==list(ARMS))
    return dict(role='d18',source=CODE,code=e['NOVO_SOURCE_SHA'],parent=PARENT,verified=HISTORY,
                restore=META,stream=STREAM,targets=TARGET,reserve=10800,bundle=PACKAGE,index=INDEX,
                arms=list(ARMS),initial=5250,steps=7500,batch=2,task='met23-p0-20261223T193006-031c45',
                phase='P1.1',formal=True,seconds=28800,image=IMAGE['gpu'])


def ancestor(out):
    # Match the fixed, previously verified inventory. Both devices reassemble
    # their own checkpoint and validate every block again before the first step.
    parent=json.loads(get(out,ROOT17+'plan',PARENT))
    check(parent['code']==PRODUCER and parent['source']==PARENT_SOURCE==prev.CODE
          and parent['bundle']==prev.PACKAGE and parent['index']==INDEX and parent['parent']==NATIVE_PLAN)
    claim=json.loads(read(out,ROOT17+'claim-1',2048))
    check(claim['plan']==PARENT and claim['code']==PRODUCER and claim['grant']==GRANT
          and str(claim['run'])=='52079453278' and claim['seconds']==21600)
    session=json.loads(read(out,ROOT17+'session',1024))
    check(session['lease']==GRANT and session['devices']==2 and session['plan']==PARENT
          and session['started']==1798359853)
    native=json.loads(read(out,ROOT16+'native.json',2048))
    check(native['sha']==NATIVE and native['plan']==NATIVE_PLAN==prev.PARENT and native['name']=='native'
          and native['source']==prev.prev.CODE and native['n']==len(get(out,ROOT16+'native',NATIVE,10000000)))
    tags={a+'-'+str(k) for k in range(4750,5251,250) for a in ARMS}|prev.HEALTH|{'restored'}
    def one(tag):
        r=json.loads(read(out,ROOT17+tag+'.json',2048))
        check(r['source']==PARENT_SOURCE and r['plan']==PARENT and r['name']==tag)
        v=get(out,ROOT17+tag,r['sha'],20000)
        check(len(v)==r['n'])
        m=json.loads(v)
        if tag=='restored':
            check(m['cursor']==4500 and m['stream']==prev.STREAM and m['hashes']==prev.FULL and m['plan']==PARENT)
        elif tag in prev.HEALTH:
            check(m['step']==int(tag[7:]) and m['parent_stream']==prev.STREAM and m['plan']==PARENT)
        else:
            arm=tag[:2]
            check(m['arm']==arm and m['cursor']==int(tag[3:]) and m['identity']==sha(dump([PARENT,arm])))
            check(len(m['parts'])==34)
            if tag in BEFORE:
                check(r['sha']==META[arm] and m['sha']==FULL[arm] and m['stream']==STREAM)
            return tag,dict(r,object=tag,stream=m['stream']),len(m['parts'])
        return tag,dict(r,object=tag),0
    expected={'plan','claim-1','session'}
    proofs={}
    with ThreadPoolExecutor(8) as pool:
        for k,rec,n in pool.map(one,sorted(tags)):
            proofs[k]=rec
            expected.update((k,k+'.json'))
            expected.update(k+'.block'+str(i) for i in range(n))
    check(ls(out,ROOT17)==expected and len(proofs)==15 and sha(dump(proofs))==HISTORY)
    print('D18_PARENT',PARENT,HISTORY,5250,flush=True)
    return dict({k:proofs[k] for k in BEFORE if k!='native'},native=dict(native,object='native'))

def verify(out,base,pin,keys):
    done={}
    def one(key):
        r=json.loads(read(out,base+key+'.json',2048))
        tag=r['name']
        check(r['plan']==pin and r['source']==CODE)
        b=get(out,base+key,r['sha'],10000000 if key=='native' else 20000)
        check(len(b)==r['n'])
        obj=json.loads(b)
        if key=='restored':
            check(tag==key and obj['plan']==pin and obj['cursor']==5250 and obj['parent']==PARENT
                  and obj['stream']==STREAM and obj['hashes']==FULL)
        elif key in HEALTH:
            check(tag==key and obj['plan']==pin and obj['parent_stream']==STREAM and obj['step']==int(key[7:]))
            for arm in ARMS:
                z=obj['arms'][arm]
                check(z['step']==obj['step'] and z['norm']>0 and z['loss']>0 and z['scale']>0)
        elif key=='final':
            check(tag==key and set(obj)==set(ARMS) and all(obj[a]['cursor']==7500 for a in ARMS))
        else:
            arm=key.split('-')[0]
            k=obj['cursor']
            check(arm in ARMS and arm==obj['arm'] and 5250<k<=7500 and obj['identity']==sha(dump([pin,arm])))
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
    expected={'plan','claim-1','session'}
    for rec in done.values():
        name=rec['object']
        expected.update((name,name+'.json'))
        if name.startswith(('S0-','S1-')):
            meta=json.loads(get(out,base+name,rec['sha'],20000))
            expected.update(name+'.block'+str(i) for i in range(len(meta['parts'])))
    check(keys==expected and ls(out,base)==expected)
    return done

def submit(api,out,base,stem,pkg):
    check(pkg['role']=='d18' and pkg['attempt']==1 and pkg['seconds']==28800)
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
        print('D18_FREE',int(left),flush=True)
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
        source+=Path(__file__).with_name('device.py').read_text()+'\n'+Path(__file__).with_name('d18_worker.py').read_text()
        (folder/'main.py').write_text(source)
        (folder/'kernel-metadata.json').write_bytes(dump(dict(id=kernel,title=stem.replace('-',' ')+' batch',code_file='main.py',
          language='python',kernel_type='script',is_private=True,enable_gpu=gpu,enable_internet=True,dataset_sources=[dataset],competition_sources=[],kernel_sources=[])))
        idle(api)
        quota()
        check(ancestor(out)==pkg['completed'])
        result=cli('kernels','push','-p',str(folder),'-t',str(seconds),*(['--accelerator','NvidiaTeslaT4'] if gpu else []))
        check(re.search(r'version\s+1\b',result,re.I))
        print('D18_SUBMITTED',pin,kernel,1,int(items[0].id),digest,len(grants),pkg['expires'],flush=True)

def launch(api,src,out,base,pin,attempt,stem,done,seconds,index):
    check(set(done)==BEFORE and attempt==1 and seconds==28800)
    approved=targets(api,out)
    check(len(get(src,'private-bench/bundles/'+PACKAGE+'.tar',PACKAGE,16000000))==PINNED['bytes'])
    ttl=seconds+28800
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
        key=(ROOT16 if tag=='native' else ROOT17 if tag in done else base)+(done[tag]['object'] if tag in done else tag)
        write=tag not in done
        rec=obj(key,write)
        if write:rec.update(receipt=sign(out,key+'.json',True),proof=sign(out,key+'.json'))
        if tag.startswith(('S0-','S1-')):rec['blocks']=[obj(key+'.block'+str(i),write) for i in range(36 if write else 34)]
        outputs[tag]=rec
    pkg=dict(session=obj(base+'session',True),plan=pin,parent=PARENT,role='d18',formal=True,attempt=attempt,source=CODE,inputs=inputs,outputs=outputs,
             completed=done,expires=int(time.time())+ttl,seconds=seconds,bundle=PACKAGE,
             bundle_url=sign(src,'private-bench/bundles/'+PACKAGE+'.tar'))
    submit(api,out,base,stem,pkg)

def start():
    from kaggle.api.kaggle_api_extended import KaggleApi,ApiGetKernelRequest
    plan=dump(authorize(os.environ))
    pin=sha(plan)
    base=PREFIX+pin+'/'
    stem='met23-p1-d18-'+pin[:10]+'-r1'
    print('D18_PLAN',pin,PACKAGE,flush=True)
    out=connect(output=True)
    done=ancestor(out)
    keys=ls(out,base)
    if os.environ['MODE']=='formal':
        check(not keys and not ls(out,PREFIX))
        api=KaggleApi()
        api.authenticate()
        old='mathewzhou/met23-p1-d17-fb10a46397-r1-batch'
        q=ApiGetKernelRequest()
        q.user_name,q.kernel_slug=old.split('/')
        with api.build_kaggle_client() as client:
            m=client.kernels.kernels_api_client.get_kernel(q).to_dict()['metadata']
        check(m['ref']==old and int(m['id'])==155410107 and m['currentVersionNumber']==1 and m['isPrivate'])
        check(api.kernels_status(old).status.name=='CANCEL_ACKNOWLEDGED')
        idle(api)
        check(not any(k.ref.startswith('mathewzhou/met23-p1-d18-') for k in api.kernels_list(mine=True,search='met23-p1-d18')))
        index=json.loads(get(out,ROOT+INDEX+'.json',INDEX))
        check(index['weights']==WEIGHTS and not index['off_grid'] and not index['prior_differences'] and index['visits']==VIS)
        save(out,base+'plan',plan)
        check(get(out,base+'plan',pin)==plan and ls(out,base)=={'plan'})
        launch(api,connect(),out,base,pin,1,stem,done,28800,index)
        return
    check(os.environ['MODE']=='collect' and get(out,base+'plan',pin)==plan)
    claim=json.loads(read(out,base+'claim-1',2048))
    check(claim['plan']==pin and claim['code']==os.environ['NOVO_SOURCE_SHA'] and claim['seconds']==28800)
    print('D18_CLAIM',claim['run'],claim['grant'],flush=True)
    if 'session' not in keys:
        check(keys=={'plan','claim-1'})
        print('D18_NO_SESSION',pin,flush=True)
        return
    session=json.loads(read(out,base+'session',1024))
    check(session['plan']==pin and session['lease']==claim['grant'] and session['devices']==2)
    verified=verify(out,base,pin,keys)
    steps=sorted(int(k.split('-')[-1]) for k in verified if k.startswith('S0-'))
    if not steps:
        print('D18_NO_NEW_PAIR',pin,flush=True)
        return
    last=steps[-1]
    check('restored' in verified and steps==list(range(5500,last+1,250))+([last] if last%250 else []))
    tag='-'+str(last) if last%250==0 else '-pause-1-'+str(last)
    print('D18_PAIR',last,verified['S0'+tag]['sha'],verified['S1'+tag]['sha'],verified['S0'+tag]['stream'],flush=True)
    if 'final' in verified:
        check(last==7500 and set(verified)==REQUIRED)
        print('D18_COMPLETE',pin,last,verified['final']['sha'],sha(dump(verified)),flush=True)
    else:
        print('D18_PAUSE_PAIR' if last%250 else 'D18_PAIR_ONLY',pin,last,sha(dump(verified)),flush=True)

if __name__=='__main__':
    try:start()
    except Exception as exc:
        print('D18_STOP',type(exc).__name__,[f.lineno for f in traceback.extract_tb(exc.__traceback__) if f.filename==__file__])
        raise RuntimeError('Private pair stopped') from None
