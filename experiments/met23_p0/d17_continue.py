"""Manual continuation of one D16 pair. New storage namespace. No D16 output writes."""
from . import d16_long as prev
from .d16_readback import PLAN as PARENT, PRODUCER, GRANT
from .d16_long import idle
from . import p1_dispatch as c
from .p1_dispatch import dump,sha,check,get,read,ls,save,connect,INDEX,ROOT,WEIGHTS,RAW,VIS,ARCH,IMAGE
from concurrent.futures import ThreadPoolExecutor
import re,time,json,os,hashlib,traceback
from pathlib import Path
from .p1_long import targets,provider,TARGET
from .dispatch import cli
import tempfile,zipfile

PINNED={'arms': ['S0', 'S1'], 'bundle': '2a35628be85989519e2f5efb1d68a1b7ff31502045b997036ab57e24f63152aa', 'bytes': 5816320, 'members': 625, 'science': '6ef1d42b17e571beac116c0570891ef6fde2b4ed', 'seconds': 21600, 'steps': 7500}
CODE=PINNED['science']
PACKAGE=PINNED['bundle']
ARMS=('S0','S1')
STREAM='3804379dc8d894dbac83b9c32bbdadfdef3008473574146d9c49402daf6b29dc'
META={'S0':'449aff51efd5b79d66e29e2a9587e36bff3dbbacfc3de6430988655efebf942a',
      'S1':'49b7696f20388994299edb1a9fadbb3137d98d166ef2d069c08ac78ee6a6e81e'}
FULL={'S0':'04047be053534c616ef2967c7aed250107a6e9473ec0f8d8f968d8aa2db7016d',
      'S1':'bfe57eae06a1bae8a7928089dd3bac400959bfc39a71c6058dcd6990e6a7a9b8'}
NATIVE='d412404838b870e59232fbf27854a1c2f4e9abceca8c4c46bf1451b039f609f7'
BEGIN=4500


ROOT16='private-bench/met23-p1-d16/'+PARENT+'/'
HISTORY='aa1f55842a4953c904a699b07b2b5b048176c05938bd86c775f425c4d270ccc9'
PREFIX='private-bench/met23-p1-d17/'
HEALTH={'health-'+str(k) for k in (4501,4510,4525,4550,4575,4600,4625,4650)}
REQUIRED={a+'-'+str(i) for a in ARMS for i in range(4750,7501,250)}|{'final','restored'}|HEALTH
BEFORE={'native','S0-4500','S1-4500'}
def authorize(e):
    check(e['GITHUB_ACTOR'] == 'Strange-Noah' and e['GITHUB_REF'] == 'refs/heads/main')
    check(e['GITHUB_EVENT_NAME'] == 'workflow_dispatch')
    check(e['GITHUB_REPOSITORY'] == e['NOVO_REPOSITORY'] == 'Strange-Noah/BrainSeg-Longitudinal')
    check(e['NOVO_APPROVED_WORKSTREAM_REF'] == 'origin/model/longitudinal-tracking')
    check(re.fullmatch('[a-f0-9]{40}', e['NOVO_SOURCE_SHA']))
    check(e['ENTRYPOINT'] == 'experiments.met23_p0.d17_continue')
    check(e['MODE'] in ('formal', 'collect') and not e['KERNEL'] and not e['DATASET'])
    if e['MODE']=='formal':
        check(e['FREE_RESOURCE_AUTHORIZED']=='true' and e['FORMAL_TRAINING_AUTHORIZED']=='true')
        check(int(e['APPROVED_GPU_BUDGET_SECONDS'])==int(e['GPU_SESSION_SECONDS'])==21600)
    else:
        check(e['FREE_RESOURCE_AUTHORIZED']=='false' and e['FORMAL_TRAINING_AUTHORIZED']=='false')
        check(int(e['APPROVED_GPU_BUDGET_SECONDS'])==0)
    check(PINNED['seconds']==21600 and PINNED['steps']==7500 and PINNED['arms']==list(ARMS))
    return dict(role='d17',source=CODE,code=e['NOVO_SOURCE_SHA'],parent=PARENT,verified=HISTORY,
                restore=META,stream=STREAM,targets=TARGET,reserve=10800,bundle=PACKAGE,index=INDEX,
                arms=list(ARMS),initial=4500,steps=7500,batch=2,task='met23-p0-20261223T193006-031c45',
                phase='P1.1',formal=True,seconds=21600,image=IMAGE['gpu'])

def ancestor(out):
    # The independent D16 audit verified all blocks. Recheck its entire inventory,
    # then reassemble both 4500 states independently on the target devices.
    ps=json.loads(get(out,ROOT16+'plan',PARENT))
    check(ps['code']==PRODUCER and ps['source']==prev.CODE and ps['bundle']==prev.PACKAGE and ps['index']==INDEX)
    claim=json.loads(read(out,ROOT16+'claim-1',2048))
    check(claim['plan']==PARENT and claim['code']==PRODUCER and claim['grant']==GRANT
          and str(claim['run'])=='52011756685' and claim['seconds']==32400)
    required={a+'-'+str(k) for k in range(250,4501,250) for a in ARMS}|{'native'}
    keys=ls(out,ROOT16)
    def one(k):
        r=json.loads(read(out,ROOT16+k+'.json',2048))
        check(r['source']==prev.CODE and r['plan']==PARENT and r['name']==k)
        obj=get(out,ROOT16+k,r['sha'],1000000)
        check(len(obj)==r['n'])
        if k=='native':
            check(r['sha']==NATIVE)
            return k,dict(r,object=k),0
        m=json.loads(obj)
        arm=k[:2]
        check(m['arm']==arm and m['cursor']==int(k[3:]) and m['identity']==sha(dump([PARENT,arm])))
        if k in BEFORE:
            check(r['sha']==META[arm] and m['sha']==FULL[arm] and m['stream']==STREAM and len(m['parts'])==34)
        return k,dict(r,object=k,stream=m['stream']),len(m['parts'])
    expected={'plan','claim-1'}
    proofs={}
    with ThreadPoolExecutor(8) as pool:
        for k,rec,n in pool.map(one,sorted(required)):
            proofs[k]=rec
            expected.update((k,k+'.json'))
            expected.update(k+'.block'+str(i) for i in range(n))
    check(keys==expected and sha(dump(proofs))==HISTORY)
    print('D17_PARENT',PARENT,HISTORY,4500,flush=True)
    return {k:proofs[k] for k in BEFORE}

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
            check(tag==key and obj['plan']==pin and obj['cursor']==4500 and obj['parent']==PARENT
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
            check(arm in ARMS and arm==obj['arm'] and 4500<k<=7500 and obj['identity']==sha(dump([pin,arm])))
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
    check(pkg['role']=='d17' and pkg['attempt']==1 and pkg['seconds']==21600)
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
        print('D17_FREE',int(left),flush=True)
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
        source+=Path(__file__).with_name('device.py').read_text()+'\n'+Path(__file__).with_name('d17_worker.py').read_text()
        (folder/'main.py').write_text(source)
        (folder/'kernel-metadata.json').write_bytes(dump(dict(id=kernel,title=stem.replace('-',' ')+' batch',code_file='main.py',
          language='python',kernel_type='script',is_private=True,enable_gpu=gpu,enable_internet=True,dataset_sources=[dataset],competition_sources=[],kernel_sources=[])))
        idle(api)
        quota()
        check(ancestor(out)==pkg['completed'])
        result=cli('kernels','push','-p',str(folder),'-t',str(seconds),*(['--accelerator','NvidiaTeslaT4'] if gpu else []))
        check(re.search(r'version\s+1\b',result,re.I))
        print('D17_SUBMITTED',pin,kernel,1,int(items[0].id),digest,len(grants),pkg['expires'],flush=True)

def launch(api,src,out,base,pin,attempt,stem,done,seconds,index):
    check(set(done)==BEFORE and attempt==1 and seconds==21600)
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
        key=(ROOT16 if tag in done else base)+(done[tag]['object'] if tag in done else tag)
        write=tag not in done
        rec=obj(key,write)
        if write:rec.update(receipt=sign(out,key+'.json',True),proof=sign(out,key+'.json'))
        if tag.startswith(('S0-','S1-')):rec['blocks']=[obj(key+'.block'+str(i),write) for i in range(36 if write else 34)]
        outputs[tag]=rec
    pkg=dict(session=obj(base+'session',True),plan=pin,parent=PARENT,role='d17',formal=True,attempt=attempt,source=CODE,inputs=inputs,outputs=outputs,
             completed=done,expires=int(time.time())+ttl,seconds=seconds,bundle=PACKAGE,
             bundle_url=sign(src,'private-bench/bundles/'+PACKAGE+'.tar'))
    submit(api,out,base,stem,pkg)

def start():
    from kaggle.api.kaggle_api_extended import KaggleApi,ApiGetKernelRequest
    plan=dump(authorize(os.environ))
    pin=sha(plan)
    base=PREFIX+pin+'/'
    stem='met23-p1-d17-'+pin[:10]+'-r1'
    print('D17_PLAN',pin,PACKAGE,flush=True)
    out=connect(output=True)
    done=ancestor(out)
    keys=ls(out,base)
    if os.environ['MODE']=='formal':
        check(not keys and not ls(out,PREFIX))
        api=KaggleApi()
        api.authenticate()
        old='mathewzhou/met23-p1-d16-872d05cefc-r1-batch'
        q=ApiGetKernelRequest()
        q.user_name,q.kernel_slug=old.split('/')
        with api.build_kaggle_client() as client:
            m=client.kernels.kernels_api_client.get_kernel(q).to_dict()['metadata']
        check(m['ref']==old and int(m['id'])==155290343 and m['currentVersionNumber']==1 and m['isPrivate'])
        check(api.kernels_status(old).status.name=='CANCEL_ACKNOWLEDGED')
        idle(api)
        check(not any(k.ref.startswith('mathewzhou/met23-p1-d17-') for k in api.kernels_list(mine=True,search='met23-p1-d17')))
        index=json.loads(get(out,ROOT+INDEX+'.json',INDEX))
        check(index['weights']==WEIGHTS and not index['off_grid'] and not index['prior_differences'] and index['visits']==VIS)
        save(out,base+'plan',plan)
        check(get(out,base+'plan',pin)==plan and ls(out,base)=={'plan'})
        launch(api,connect(),out,base,pin,1,stem,done,21600,index)
        return
    check(os.environ['MODE']=='collect' and get(out,base+'plan',pin)==plan)
    claim=json.loads(read(out,base+'claim-1',2048))
    check(claim['plan']==pin and claim['code']==os.environ['NOVO_SOURCE_SHA'] and claim['seconds']==21600)
    print('D17_CLAIM',claim['run'],claim['grant'],flush=True)
    if 'session' not in keys:
        check(keys=={'plan','claim-1'})
        print('D17_NO_SESSION',pin,flush=True)
        return
    session=json.loads(read(out,base+'session',1024))
    check(session['plan']==pin and session['lease']==claim['grant'] and session['devices']==2)
    verified=verify(out,base,pin,keys)
    steps=sorted(int(k.split('-')[-1]) for k in verified if k.startswith('S0-'))
    if not steps:
        print('D17_NO_NEW_PAIR',pin,flush=True)
        return
    last=steps[-1]
    check('restored' in verified and steps==list(range(4750,last+1,250))+([last] if last%250 else []))
    tag='-'+str(last) if last%250==0 else '-pause-1-'+str(last)
    print('D17_PAIR',last,verified['S0'+tag]['sha'],verified['S1'+tag]['sha'],verified['S0'+tag]['stream'],flush=True)
    if 'final' in verified:
        check(last==7500 and set(verified)==REQUIRED)
        print('D17_COMPLETE',pin,last,verified['final']['sha'],sha(dump(verified)),flush=True)
    else:
        print('D17_PAUSE_PAIR' if last%250 else 'D17_PAIR_ONLY',pin,last,sha(dump(verified)),flush=True)

if __name__=='__main__':
    try:start()
    except Exception as exc:
        print('D17_STOP',type(exc).__name__,[f.lineno for f in traceback.extract_tb(exc.__traceback__) if f.filename==__file__])
        raise RuntimeError('Private pair stopped') from None
