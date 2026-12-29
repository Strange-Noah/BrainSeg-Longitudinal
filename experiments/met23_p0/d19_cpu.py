from .d19_idle import idle
from . import p1_dispatch as c
from .p1_dispatch import dump,sha,check,get,read,ls,save,connect,INDEX,ROOT,WEIGHTS,RAW,VIS,ARCH,IMAGE
from concurrent.futures import ThreadPoolExecutor
import re,time,json,os,hashlib,traceback
from pathlib import Path
from .p1_long import targets,provider,TARGET
from .dispatch import cli
import tempfile,zipfile

from .p1_dispatch import SCR,MP,MAPS
PINNED={'arms': ['H', 'B0'], 'bundle': '9950d8ea57e3b55eef8e84f90742ee8e39510b4474dc3b37d32d5c0067b6b39c', 'bytes': 5888000, 'folds': 5, 'members': 631, 'science': '6f28e4381bcaccf50dcbe919ece410de566a6030', 'seconds': 7200, 'steps': 2000}
CODE=PINNED['science']
PACKAGE=PINNED['bundle']
PREFIX='private-bench/met23-p1-table19/'
NAMES=({'pool','final'}|{'visit-'+str(k) for k in range(140)}|
       {a+'-'+str(k) for a in ('H','scores') for k in range(5)}|
       {'B0-%d-%d'%(k,j) for k in range(5) for j in range(250,2001,250)})
def authorize(e):
    check(e['GITHUB_ACTOR'] == 'Strange-Noah' and e['GITHUB_REF'] == 'refs/heads/main')
    check(e['GITHUB_EVENT_NAME'] == 'workflow_dispatch')
    check(e['GITHUB_REPOSITORY'] == e['NOVO_REPOSITORY'] == 'Strange-Noah/BrainSeg-Longitudinal')
    check(e['NOVO_APPROVED_WORKSTREAM_REF'] == 'origin/model/longitudinal-tracking')
    check(re.fullmatch('[a-f0-9]{40}', e['NOVO_SOURCE_SHA']))
    check(e['ENTRYPOINT'] == 'experiments.met23_p0.d19_cpu')
    check(e['MODE'] in ('formal', 'collect') and not e['KERNEL'] and not e['DATASET'])
    if e['MODE']=='formal':
        check(e['FREE_RESOURCE_AUTHORIZED']=='false' and e['FORMAL_TRAINING_AUTHORIZED']=='true')
        check(int(e['APPROVED_GPU_BUDGET_SECONDS'])==0 and int(e['GPU_SESSION_SECONDS'])==7200)
    else:
        check(e['FREE_RESOURCE_AUTHORIZED']=='false' and e['FORMAL_TRAINING_AUTHORIZED']=='false')
        check(int(e['APPROVED_GPU_BUDGET_SECONDS'])==0)
    return dict(PINNED,role='table19',code=e['NOVO_SOURCE_SHA'],index=INDEX,scratch=SCR,maps=MP,
                image=IMAGE['cpu'],gpu=False,phase='P1.1',seed=20261223,reserve=10800,task='met23-p0-20261223T193006-031c45')

def lease_bytes(api, dataset):
    with tempfile.TemporaryDirectory() as scratch:
        api.dataset_download_file(dataset+'/1','lease.json',path=scratch,force=True,quiet=True)
        candidate,=Path(scratch).iterdir()
        if zipfile.is_zipfile(candidate):
            with zipfile.ZipFile(candidate) as z:
                if z.namelist()!=['lease.json']:
                    raise ValueError('unexpected input members')
                return z.read('lease.json')
        return candidate.read_bytes()

def submit(api,out,base,stem,pkg):
    check(pkg['role']=='table19' and pkg['attempt']==1 and pkg['seconds']==7200)
    gpu=False
    attempt,seconds,pin,grants=(pkg[k] for k in ('attempt','seconds','plan','inputs'))
    body=dump(pkg);digest=sha(body)
    dataset='mathewzhou/'+stem+'-inputs';kernel='mathewzhou/'+stem+'-batch'
    check(not any(d.ref==dataset for d in api.dataset_list(mine=True,search=stem)))
    check(not any(k.ref==kernel for k in api.kernels_list(mine=True,search=stem)))
    def quota():
        q=api.quota_view().gpu_quota
        check(not q.is_pay_to_scale_enabled)
        left=(q.total_time_allowed-q.time_used-q.time_reserved).total_seconds()
        check(left>=10800)
        print('D19_FREE',int(left),flush=True)
    idle(api, cpu_job=True)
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
        for i in range(16):
            try:
                received=lease_bytes(api,dataset)
                break
            except Exception as ex:
                if i==15:raise
                time.sleep(5)
        check(received==body and sha(received)==digest)
        print('D19_FILE_OK',len(received),digest,flush=True)
        folder=path/'job';folder.mkdir()
        source='EXPECTED='+repr(digest)+'\nPIN='+repr(pin)+'\n'
        source+=Path(__file__).with_name('device.py').read_text()+'\n'+Path(__file__).with_name('d19_worker.py').read_text()
        (folder/'main.py').write_text(source)
        (folder/'kernel-metadata.json').write_bytes(dump(dict(id=kernel,title=stem.replace('-',' ')+' batch',code_file='main.py',
          language='python',kernel_type='script',is_private=True,enable_gpu=gpu,enable_internet=True,dataset_sources=[dataset],competition_sources=[],kernel_sources=[])))
        idle(api, cpu_job=True)
        quota()
        check(not pkg['completed'] and ls(out,base)=={'plan','claim-1'})
        result=cli('kernels','push','-p',str(folder),'-t',str(seconds),*(['--accelerator','NvidiaTeslaT4'] if gpu else []))
        check(re.search(r'version\s+1\b',result,re.I))
        print('D19_SUBMITTED',pin,kernel,1,int(items[0].id),digest,len(grants),pkg['expires'],flush=True)

def launch(api,src,out,base,pin,stem):
    import numpy as np
    idx=json.loads(get(out,ROOT+INDEX+'.json',INDEX))
    check(idx['visits']==VIS and not idx['off_grid'] and not idx['prior_differences'])
    dev=set(idx['test'])
    check(len(dev)==140 and len(idx['train'])==606 and not set(idx['train'])&dev)
    rows={x['exam_id']:x for x in map(json.loads,get(src,RAW+'manifests/'+VIS+'/visits.jsonl',VIS).splitlines()) if x['exam_id'] in dev}
    patients={r['patient_id'] for r in rows.values()}
    check(len(patients)==42 and patients==set(idx['groups']['f0']) and set(rows)==dev)
    groups={p:i%5 for i,p in enumerate(np.random.default_rng(20261223).permutation(sorted(patients)))}
    check(len(get(src,'private-bench/bundles/'+PACKAGE+'.tar',PACKAGE,16000000))==PINNED['bytes'])
    ttl=7200+28800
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
    add('scratch',src,ARCH+'private/scratch/'+SCR,SCR)
    add('maps',src,MAPS+MP,MP)
    def case(e):
        row=rows[e];pid=row['patient_id']
        prev=idx['history'][e];grid=idx['grid'][e]
        check((prev is None)==(row['visit_order']==1))
        if prev is not None:
            check(rows[prev]['patient_id']==pid and rows[prev]['visit_order']+1==row['visit_order'])
        rec=dict(prev=prev,grid=grid,patient_id=pid,fold=groups[pid])
        for name,path in [('seg',row['segmentation']),('ref',row['modalities']['t1c'])]:
            check(re.fullmatch(r'[a-zA-Z0-9_./-]+[.]nii[.]gz',path) and '..' not in path and not path.startswith('/'))
            key=sha(path.encode());rec[name]=key
            add(key,src,RAW+'raw/'+path)
            if name=='ref':check(inputs[key]['sha']==grid['sha'])
        return e,rec
    with ThreadPoolExecutor(10) as pool:cases=dict(pool.map(case,sorted(dev)))
    check(len(inputs)==282)
    def obj(k):
        return dict(get=sign(out,k),put=sign(out,k,True))
    outputs={k:dict(obj(base+k),proof=sign(out,base+k+'.json'),receipt=sign(out,base+k+'.json',True)) for k in NAMES}
    pkg=dict(session=obj(base+'session'),plan=pin,role='table19',formal=True,attempt=1,source=CODE,inputs=inputs,
             cases=cases,outputs=outputs,completed={},expires=int(time.time())+ttl,seconds=7200,bundle=PACKAGE,
             bundle_url=sign(src,'private-bench/bundles/'+PACKAGE+'.tar'))
    submit(api,out,base,stem,pkg)

def start():
    from kaggle.api.kaggle_api_extended import KaggleApi
    plan=dump(authorize(os.environ));pin=sha(plan)
    base=PREFIX+pin+'/'
    stem='met23-p1-table19-'+pin[:10]+'-r1'
    print('D19_PLAN',pin,PACKAGE,flush=True)
    out=connect(output=True)
    if os.environ['MODE']=='formal':
        prior='34c06c12ad1bf2c89e8d9779b5c3ed18ed6ad27db372fccba3202cd5ddd4fba8'
        failed='3ecc7aceab2b30480cc457a63d9c00f181e18628c3b27dbe1e72af3b04d69769'
        check(pin not in (failed,prior))
        check(ls(out,PREFIX)=={prior+'/plan',failed+'/plan',failed+'/claim-1'})
        previous=dump(authorize(dict(os.environ,NOVO_SOURCE_SHA='3b1b6248d1afbb8b338bbdaf6e3b66aedd64a071')))
        check(get(out,PREFIX+failed+'/plan',failed)==previous)
        abandoned=json.loads(read(out,PREFIX+failed+'/claim-1',2048))
        check(abandoned==dict(run='52436917317',plan=failed,code='3b1b6248d1afbb8b338bbdaf6e3b66aedd64a071',
             grant='446b26541394e9c91e4c309df853303fbb4c0a9b8651643484c5016154faa789',seconds=7200,expires=1798549042))
        print('D19_UNSTARTED_VERIFIED',failed,flush=True)
        old=dump(authorize(dict(os.environ,NOVO_SOURCE_SHA='119cdf2e18964a8370857ed40eb4f31bfb7991ef')))
        check(get(out,PREFIX+prior+'/plan',prior)==old)
        print('D19_PRIOR_PLAN_ONLY',prior,flush=True)
        api=KaggleApi();api.authenticate()
        idle(api, cpu_job=True)
        check(not api.quota_view().gpu_quota.is_pay_to_scale_enabled)
        check(not any(k.ref.startswith('mathewzhou/met23-p1-table19-') for k in api.kernels_list(mine=True,search='met23-p1-table19')))
        save(out,base+'plan',plan)
        check(get(out,base+'plan',pin)==plan and ls(out,base)=={'plan'})
        launch(api,connect(),out,base,pin,stem)
        return
    check(os.environ['MODE']=='collect' and get(out,base+'plan',pin)==plan)
    claim=json.loads(read(out,base+'claim-1',2048))
    check(claim['plan']==pin and claim['code']==os.environ['NOVO_SOURCE_SHA'] and claim['seconds']==7200)
    session=json.loads(read(out,base+'session',2048))
    check(session['plan']==pin and session['devices']==0 and session['lease']==claim['grant'])
    print('D19_CLAIM',claim['run'],claim['grant'],flush=True)
    keys=ls(out,base)
    done=c.audit(out,base,pin,NAMES,keys,CODE)
    print('D19_VERIFIED',len(done),sha(dump(done)),flush=True)
    if 'final' not in done:
        print('D19_INCOMPLETE',len(done),flush=True)
        return
    check(set(done)==NAMES and keys==NAMES|{k+'.json' for k in NAMES}|{'plan','claim-1','session'})
    v=json.loads(get(out,base+'final',done['final']['sha']))
    check(v['records']=={k:x['sha'] for k,x in done.items() if k!='final'} and v['plan']==pin and v['source']==CODE)
    check([v[k] for k in ('visits','n','winners','steps','folds')]==[140,12207,1423,10000,5])
    pool=json.loads(get(out,base+'pool',done['pool']['sha']))
    check(pool['bins']==[181,308,461,405,251] and pool['winners']==1423 and len(pool['groups'])==42)
    check(pool['visits']=={k:x['sha'] for k,x in done.items() if k.startswith('visit-')})
    for arm in ('H','B0'):
        for budget in ('1','2','4'):
            for scheme in ('calibrated','fixed','froc'):
                rows=[x[scheme] for x in v['metrics'][arm][budget]]
                a=[sum(x[k] for x in rows) for k in ('scans','micro_n','available','micro','tp','fp','fn','merges','duplicates','rescued')]
                check(len(rows)==5 and a[:3]==[140,489,1423] and a[4]+a[6]==1606)
                print('D19_TOTAL',arm,budget,scheme,*a,flush=True)
    print('D19_COMPLETE',pin,done['final']['sha'],sha(dump(done)),flush=True)

if __name__=='__main__':
    try:start()
    except Exception as exc:
        print('D19_STOP',type(exc).__name__,[f.lineno for f in traceback.extract_tb(exc.__traceback__) if f.filename==__file__])
        raise RuntimeError('Private CPU job stopped') from None
