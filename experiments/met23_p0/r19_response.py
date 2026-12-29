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
from . import d19_cpu as parent
PINNED={'arms': ['BR'], 'bundle': '5127a8c3174af44969fd5c7fac0dfdd098a733be6e57820551fd562c942ea53a', 'bytes': 5908480, 'members': 634, 'science': '8c51d4031f08340ca34d27be4af3f5bbe27fcc20', 'seconds': 7200, 'steps': 0}
CODE=PINNED['science']
PACKAGE=PINNED['bundle']
PREFIX='private-bench/met23-p1-response19/'
PARENT='246cf3039c083aba8c35a2280edf5d4b81a9f0498a461f3ca338f599b0750539'
PREV='54b5489710f29d3f37f15c19629b6811f69f9a66'
NAMES={'response-'+str(i) for i in range(140)}|{'final'}
def authorize(e):
    check(e['GITHUB_ACTOR'] == 'Strange-Noah' and e['GITHUB_REF'] == 'refs/heads/main')
    check(e['GITHUB_EVENT_NAME'] == 'workflow_dispatch')
    check(e['GITHUB_REPOSITORY'] == e['NOVO_REPOSITORY'] == 'Strange-Noah/BrainSeg-Longitudinal')
    check(e['NOVO_APPROVED_WORKSTREAM_REF'] == 'origin/model/longitudinal-tracking')
    check(re.fullmatch('[a-f0-9]{40}', e['NOVO_SOURCE_SHA']))
    check(e['ENTRYPOINT'] == 'experiments.met23_p0.r19_response')
    check(e['MODE'] in ('prepare', 'collect') and not e['KERNEL'] and not e['DATASET'])
    if e['MODE']=='prepare':
        check(e['FREE_RESOURCE_AUTHORIZED']=='false' and e['FORMAL_TRAINING_AUTHORIZED']=='false')
        check(int(e['APPROVED_GPU_BUDGET_SECONDS'])==0 and int(e['GPU_SESSION_SECONDS'])==7200)
    else:
        check(e['FREE_RESOURCE_AUTHORIZED']=='false' and e['FORMAL_TRAINING_AUTHORIZED']=='false')
        check(int(e['APPROVED_GPU_BUDGET_SECONDS'])==0)
    return dict(PINNED,role='response19',parent=PARENT,training=False,code=e['NOVO_SOURCE_SHA'],index=INDEX,scratch=SCR,maps=MP,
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
    check(pkg['role']=='response19' and pkg['attempt']==1 and pkg['seconds']==7200)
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
        print('R19_FREE',int(left),flush=True)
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
        print('R19_FILE_OK',len(received),digest,flush=True)
        folder=path/'job';folder.mkdir()
        source='EXPECTED='+repr(digest)+'\nPIN='+repr(pin)+'\n'
        source+=Path(__file__).with_name('device.py').read_text()+'\n'+Path(__file__).with_name('r19_worker.py').read_text()
        (folder/'main.py').write_text(source)
        (folder/'kernel-metadata.json').write_bytes(dump(dict(id=kernel,title=stem.replace('-',' ')+' batch',code_file='main.py',
          language='python',kernel_type='script',is_private=True,enable_gpu=gpu,enable_internet=True,dataset_sources=[dataset],competition_sources=[],kernel_sources=[])))
        idle(api, cpu_job=True)
        quota()
        check(not pkg['completed'] and ls(out,base)=={'plan','claim-1'})
        result=cli('kernels','push','-p',str(folder),'-t',str(seconds),*(['--accelerator','NvidiaTeslaT4'] if gpu else []))
        check(re.search(r'version\s+1\b',result,re.I))
        print('R19_SUBMITTED',pin,kernel,1,int(items[0].id),digest,len(grants),pkg['expires'],flush=True)

def prior(out):
    root=parent.PREFIX+PARENT+'/'
    plan=json.loads(get(out,root+'plan',PARENT))
    check(plan['code']==PREV and plan['science']==parent.CODE and plan['role']=='table19')
    check(plan['maps']==MP and plan['index']==INDEX and plan['scratch']==SCR)
    claim=json.loads(read(out,root+'claim-1',2048))
    session=json.loads(read(out,root+'session',2048))
    check(str(claim['run'])=='52438911707' and claim['code']==PREV and claim['plan']==PARENT)
    check(session['plan']==PARENT and session['devices']==0 and session['lease']==claim['grant'])
    keys=ls(out,root)
    check(keys==parent.NAMES|{k+'.json' for k in parent.NAMES}|{'plan','claim-1','session'})
    def load(name,h=None):
        rec=json.loads(read(out,root+name+'.json',2048))
        check(rec['source']==parent.CODE and rec['plan']==PARENT and rec['name']==name)
        check(h is None or h==rec['sha'])
        raw=get(out,root+name,rec['sha'],16000000)
        check(len(raw)==rec['n'])
        return json.loads(raw),rec['sha']
    result,finalsha=load('final')
    check(result['plan']==PARENT and result['source']==parent.CODE and set(result['records'])==parent.NAMES-{'final'})
    check([result[k] for k in ('visits','n','winners','steps','folds')]==[140,12207,1423,10000,5])
    pool,h=load('pool',result['records']['pool'])
    check(pool['n']==12207 and pool['winners']==1423 and len(pool['groups'])==42)
    check(pool['visits']=={k:v for k,v in result['records'].items() if k.startswith('visit-')})
    idx=json.loads(get(out,ROOT+INDEX+'.json',INDEX))
    exams=sorted(idx['test'])
    check(len(exams)==len(set(exams))==140 and not set(exams)&set(idx['train']))
    check(idx['visits']==VIS and not idx['off_grid'] and not idx['prior_differences'])
    check(set(idx['groups']['f0'])==set(pool['groups']))
    def case(i):
        import numpy as np
        k='visit-'+str(i)
        v,_=load(k,pool['visits'][k])
        exam=exams[i]
        check(v['exam']==exam and v['fold']==pool['groups'][v['pid']])
        grid=idx['grid'][exam]
        check(np.allclose(grid['aff'],v['affine'],atol=1e-4,rtol=0))
        check(len(v['supports'])==len(v['peaks'])==len(v['h']))
        check(all(re.fullmatch('[a-f0-9]{64}',a) for a in v['supports']))
        return dict(exam=exam,shape=grid['shape'],aff=v['affine'],peaks=v['peaks'],supports=v['supports'])
    with ThreadPoolExecutor(6) as pool_workers:
        cases=list(pool_workers.map(case,range(140)))
    check(sum(len(c['supports']) for c in cases)==12207)
    print('R19_PARENT',PARENT,finalsha,h,flush=True)
    return cases,h,finalsha

def launch(api,src,out,base,pin,stem,cases,h):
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
    add('maps',src,MAPS+MP,MP)
    def obj(k):
        return dict(get=sign(out,k),put=sign(out,k,True))
    outputs={k:dict(obj(base+k),proof=sign(out,base+k+'.json'),receipt=sign(out,base+k+'.json',True)) for k in NAMES}
    pkg=dict(session=obj(base+'session'),plan=pin,role='response19',formal=False,parent=PARENT,pool=h,attempt=1,source=CODE,inputs=inputs,
             cases=cases,outputs=outputs,completed={},expires=int(time.time())+ttl,seconds=7200,bundle=PACKAGE,
             bundle_url=sign(src,'private-bench/bundles/'+PACKAGE+'.tar'))
    submit(api,out,base,stem,pkg)

def start():
    from kaggle.api.kaggle_api_extended import KaggleApi
    plan=dump(authorize(os.environ));pin=sha(plan)
    base=PREFIX+pin+'/'
    stem='met23-p1-response19-'+pin[:10]+'-r1'
    print('R19_PLAN',pin,PACKAGE,flush=True)
    out=connect(output=True)
    if os.environ['MODE']=='prepare':
        check(not ls(out,PREFIX))
        cases,h,finalsha=prior(out)
        api=KaggleApi();api.authenticate()
        idle(api, cpu_job=True)
        check(not api.quota_view().gpu_quota.is_pay_to_scale_enabled)
        check(not any(k.ref.startswith('mathewzhou/met23-p1-response19-') for k in api.kernels_list(mine=True,search='met23-p1-response19')))
        save(out,base+'plan',plan)
        check(get(out,base+'plan',pin)==plan and ls(out,base)=={'plan'})
        launch(api,connect(),out,base,pin,stem,cases,h)
        return
    check(os.environ['MODE']=='collect' and get(out,base+'plan',pin)==plan)
    claim=json.loads(read(out,base+'claim-1',2048))
    check(claim['plan']==pin and claim['code']==os.environ['NOVO_SOURCE_SHA'] and claim['seconds']==7200)
    session=json.loads(read(out,base+'session',2048))
    check(session['plan']==pin and session['devices']==0 and session['lease']==claim['grant'])
    print('R19_CLAIM',claim['run'],claim['grant'],flush=True)
    verify_response(out,base,pin)

def verify_response(out,base,pin):
    keys=ls(out,base)
    done=c.audit(out,base,pin,NAMES,keys,CODE)
    print('R19_VERIFIED',len(done),sha(dump(done)),flush=True)
    if 'final' not in done:
        print('R19_INCOMPLETE',len(done),flush=True)
        return
    check(set(done)==NAMES and keys==NAMES|{k+'.json' for k in NAMES}|{'plan','claim-1','session'})
    v=json.loads(get(out,base+'final',done['final']['sha']))
    check(v['records']=={k:x['sha'] for k,x in done.items() if k!='final'} and v['plan']==pin and v['source']==CODE)
    cases,h,finalsha=prior(out)
    check(v['pool']==h and v['parent']==PARENT and v['version']=='response19-v1')
    check(len(v['rows'])==140 and sum(r['n'] for r in v['rows'])==12207)
    for i,(row,case) in enumerate(zip(v['rows'],cases,strict=True)):
        check(row['n']==len(case['supports']) and row['bytes']==done['response-'+str(i)]['n'])
        check(all(0<=row[k]<=row['n'] for k in ('rescued','truncated','padding')))
    print('R19_COMPLETE',pin,done['final']['sha'],sha(dump(done)),flush=True)
    return done

if __name__=='__main__':
    try:start()
    except Exception as exc:
        print('R19_STOP',type(exc).__name__,[f.lineno for f in traceback.extract_tb(exc.__traceback__) if f.filename==__file__])
        raise RuntimeError('Private CPU job stopped') from None
