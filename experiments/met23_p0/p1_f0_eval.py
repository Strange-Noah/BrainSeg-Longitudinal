"""D12 exact prediction continuation and native paired scoring. No optimizer or team test."""
import subprocess
from . import p1_f0 as f, p1_dispatch as c
from .p1_f0_metrics import analyze, MODELS
from .p1_dispatch import dump,sha,check,get,read,ls,save,connect,INDEX,ROOT,RAW,VIS,ARCH,MP,MAPS
from .p1_long import provider
from .formal import ORIG
from concurrent.futures import ThreadPoolExecutor
import io,os,json,re,time,traceback,zlib,base64,zipfile
import numpy as np
GPU_REV='c40d5cd77f8577770d85adef38b5bc20c65d6e91'
GPU='e9c990238cec92cdbe10a447cb1d2635b374a2dfea255515c2b27521b9512628'
PRED='private-bench/met23-p1-f0/'+GPU+'/'
CODE='f909953a1d3d29d2d3e6268c50f4065289ac43f6'
PACKAGE='8509ccf45ee96e8db416411f87b524cec8730a1e961928ec4b907a03e4ff0aaf'
SCANS={'scan-'+str(i) for i in range(140)}
def plan(rev):
    return dump(dict(role='e',source=CODE,code=rev,parent=GPU,index=INDEX,bundle=PACKAGE,old=ORIG,maps=MP,
        task='met23-p0-20261223T193006-031c45',phase='D12',training=False,fold=0,seed=20261223,bootstrap=2000))

def status(api,out,base,pin,keys,stem,gpu):
    i=sum(k.startswith('claim-') for k in keys)
    check(i>0 and json.loads(read(out,base+'claim-'+str(i),2048))['plan']==pin)
    slug='mathewzhou/'+stem(i)+'-batch'
    state=provider(api,slug,gpu)
    print('P1_HEALTH',sum(k.endswith('.json') for k in keys),flush=True)
    if state not in ('COMPLETE','ERROR','CANCELLED'):return i,state,''
    logs=api.kernels_logs(slug+'/1')
    for line in re.findall(r'P1_(?:STOP|IMPORT|PROGRESS) [A-Za-z0-9@.,_ -]{1,180}',logs)[-4:]:print(line,flush=True)
    return i,state,logs

def launch(api,src,out,base,pin,attempt,stem,done,parent):
    idx=json.loads(get(out,ROOT+INDEX+'.json',INDEX))
    test=idx['test']
    check(len(set(test))==len(test)==140 and not set(test)&set(idx['train']))
    check(not idx['prior_differences'] and not idx['off_grid'] and idx['visits']==VIS)
    get(src,'private-bench/bundles/'+PACKAGE+'.tar',PACKAGE,16000000)
    seconds=21600;ttl=seconds+10800
    def sign(pair,k,put=False):
        client,bucket=pair
        params=dict(Bucket=bucket,Key=k)
        if put:params['IfNoneMatch']='*'
        return client.generate_presigned_url('put_object' if put else 'get_object',Params=params,ExpiresIn=ttl)
    inputs={}
    def add(name,pair,key,h=None,n=None):
        if n is None:
            head=pair[0].head_object(Bucket=pair[1],Key=key)
            n=head['ContentLength'];h=h or head['Metadata']['sha256']
        check(re.fullmatch('[a-f0-9]{64}',h))
        inputs[name]=dict(sha=h,size=n,url=sign(pair,key))
    add('index',out,ROOT+INDEX+'.json',INDEX)
    vk=RAW+'manifests/'+VIS+'/visits.jsonl'
    add('visits',src,vk,VIS);add('maps',src,MAPS+MP,MP);add('original',src,ARCH+'private/original/'+ORIG,ORIG)
    by={v['exam_id']:v for v in map(json.loads,get(src,vk,VIS).splitlines()) if v['exam_id'] in set(test)}
    check(len(by)==140 and {v['patient_id'] for v in by.values()}==set(idx['groups']['f0']))
    def grant(i):
        if 'scan-'+str(i) in done:return
        v=by[test[i]]
        for path in (v['modalities']['t1c'],v['segmentation']):
            check(re.fullmatch(r'[a-zA-Z0-9_./-]+\.nii\.gz',path) and '..' not in path and not path.startswith('/'))
            add(sha(path.encode()),src,RAW+'raw/'+path)
        for a in f.ARMS:
            k=a+'-'+str(i);r=parent[k]
            meta=json.loads(get(out,PRED+k,r['sha'],60000))
            add(k,out,PRED+k,r['sha'],r['n'])
            for j,h in enumerate(meta['parts']):
                add(k+'-'+str(j),out,PRED+k+'.block'+str(j),h,min(f.CHUNK,meta['n']-j*f.CHUNK))
    with ThreadPoolExecutor(10) as pool:list(pool.map(grant,range(140)))
    outputs={}
    for tag in (SCANS|{'final'})-set(done):
        k=base+tag
        outputs[tag]=dict(get=sign(out,k),put=sign(out,k,True),receipt=sign(out,k+'.json',True),proof=sign(out,k+'.json'))
    pkg=dict(plan=pin,role='e',formal=False,attempt=attempt,parent=GPU,source=CODE,inputs=inputs,outputs=outputs,
             completed=done,expires=int(time.time())+ttl,seconds=seconds,bundle=PACKAGE,
             bundle_url=sign(src,'private-bench/bundles/'+PACKAGE+'.tar'))
    c.submit(api,out,base,stem,pkg)


from array import array

class ScoreRows:
    """Preserve row order and every field used by match and cutoff, including ties."""
    def __init__(self, rows):
        self.keys=array('I')
        self.peaks=array('d')
        self.sizes=array('I')
        self.points=array('I')
        self.hits={}
        for i,(j,peak,n,hits,at,*_) in enumerate(rows):
            self.keys.append(j)
            self.peaks.append(peak)
            self.sizes.append(n)
            self.points.append(at)
            if hits:
                self.hits[i]=hits
    def __iter__(self):
        for i,(j,peak,n,at) in enumerate(zip(self.keys,self.peaks,self.sizes,self.points)):
            yield j,peak,n,self.hits.get(i,()),at
    def __len__(self):
        return len(self.keys)

def results(out,base,pin,done):
    idx=json.loads(get(out,ROOT+INDEX+'.json',INDEX))
    def one(i):
        k='scan-'+str(i)
        b=get(out,base+k,done[k]['sha'],256*1024**2)
        with zipfile.ZipFile(io.BytesIO(b)) as zipf:
            check(sum(v.file_size for v in zipf.infolist())<600*1024**2)
        with np.load(io.BytesIO(b),allow_pickle=False) as obj:
            record=json.loads(obj['record'].tobytes())
            e=idx['test'][i]
            check(record['exam']==e and record['pid'] in idx['groups']['f0'] and record['first']==(idx['history'][e] is None))
            check(record['shape']==idx['grid'][e]['shape'] and np.allclose(record['aff'],idx['grid'][e]['aff'],rtol=0,atol=1e-4))
            check(set(record['models'])==set(MODELS) and set(record['masks'])==set(MODELS[:-1]))
            for method,suff in [('models',''),('masks','mask')]:
                for arm,v in record[method].items():
                    pts=obj[arm+suff]
                    check(pts.dtype==np.int32 and len(np.unique(pts))==len(pts) and np.all((pts>=0)&(pts<np.prod(record['shape']))))
                    check(len(v['lost'])+len(v['rows'])==v['network'] and sum(r[2] for r in v['rows'])==len(pts))
                    check({r[0] for r in v['rows']}|set(v['lost'])==set(range(v['network'])))
                    v['rows']=ScoreRows(v['rows'])
            return record
    import resource
    records=[]
    for i in range(140):
        records.append(one(i))
        if (i+1)%20==0:
            print('P1_RESTORED',i+1,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    aggregate=analyze(records)
    payload=dump(aggregate);h=sha(payload)
    key=base+'aggregate-'+h
    if key[len(base):] not in ls(out,base):save(out,key,payload)
    check(get(out,key,h,6000000)==payload)
    print('P1_PAIRED',140,42,1606,489,h,len(payload),flush=True)
    # Numeric cohort summaries only. No raw labels, rows, IDs, paths or signed locators.
    encoded=base64.b64encode(zlib.compress(payload,9)).decode()
    for i in range(0,len(encoded),1600):print('P1_AGG',i,encoded[i:i+1600],flush=True)

def audited_r1(api,logs,parent,prior):
    # One known pre-PUT capacity failure, independently verified in run 51802992681.
    from kaggle.api.kaggle_api_extended import ApiGetKernelRequest
    q=ApiGetKernelRequest();q.user_name='mathewzhou';q.kernel_slug='met23-p1-f-e9c990238c-r1-batch'
    with api.build_kaggle_client() as client:
        m=client.kernels.kernels_api_client.get_kernel(q).to_dict()['metadata']
    check(str(m['id'])=='154929096' and m['currentVersionNumber']==1 and m['isPrivate'])
    check('P1_STOP ValueError thread.py@59,_contextlib.py@124,f0_predict.py@178,_base.py@453,_base.py@402,thread.py@59,f0_predict.py@139,native.py@21' in logs)
    check(logs.count('P1_STOP')==1 and 'P1_IMPORT' not in logs)
    check(set(parent)=={a+'-'+str(i) for a in f.ARMS for i in (0,1)})
    check(sha(dump(parent))=='33cea86358d12d81b094f45b2f625dff3cc8416101eb43d0f551b4ab0ad8ced3')
    check(all(k in ('plan','claim-1') or k.split('.')[0] in parent for k in prior))

def start():
    from kaggle.api.kaggle_api_extended import KaggleApi
    e=os.environ;mode=e['MODE'];seconds=int(e['GPU_SESSION_SECONDS'])
    check(e['GITHUB_REPOSITORY']=='Strange-Noah/BrainSeg-Longitudinal' and e['GITHUB_ACTOR']=='Strange-Noah'
          and e['GITHUB_REF']=='refs/heads/main' and e['GITHUB_EVENT_NAME']=='workflow_dispatch'
          and mode in ('prepare','collect','recover') and e['FORMAL_TRAINING_AUTHORIZED']=='false')
    if mode=='recover':
        check(900<=seconds<=32400 and e['FREE_RESOURCE_AUTHORIZED']=='true' and int(e['APPROVED_GPU_BUDGET_SECONDS'])==seconds)
    else:
        check(e['APPROVED_GPU_BUDGET_SECONDS']=='0' and e['FREE_RESOURCE_AUTHORIZED']=='false' and seconds==21600)
    src,out=connect(),connect(output=True)
    api=KaggleApi();api.authenticate()
    check(get(out,PRED+'plan',GPU)==f.plan(GPU_REV))
    # This verifier can only read the already completed, immutable D12 plan.
    check(mode=='collect')
    check(e['NOVO_SOURCE_SHA']==subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    data=plan('1bf7b33c86b986d585c5e334e058a379002665a1')
    pin=sha(data);base='private-bench/met23-p1-paired/'+pin+'/'
    check(pin=='4619e2d27224acf55ba5cd31b4bd9206f6a4f4d46c95bd41d4b3a856416d6ede')
    keys=ls(out,base)
    check('final' in keys and 'claim-1' in keys and 'claim-2' not in keys)
    stem=lambda i:'met23-p1-e-'+pin[:10]+'-r'+str(i)
    print('P1_PLAN e',pin,flush=True)
    done={};attempt=0
    if keys:
        check(get(out,base+'plan',pin)==data and mode!='recover')
        attempt,state,logs=status(api,out,base,pin,keys,stem,False)
        if not logs:return
        done=c.audit(out,base,pin,SCANS|{'final'},keys,CODE)
        print('P1_VERIFIED e',len(done),sha(dump(done)),flush=True)
        check(sha(dump(done))=='67145193638220a0307998b3cfef52028a1fcd753d034e799a511e2a034d89af')
        if 'final' in done:
            check(state=='COMPLETE' and set(done)==SCANS|{'final'} and done['final']['sha'] in logs)
            check(sha(dump({k:done[k]['sha'] for k in SCANS}))==done['final']['sha'])
            results(out,base,pin,done)
            print('P1_ACCEPTED e',done['final']['sha'],flush=True)
            return
        if mode!='prepare':return
        check(state=='COMPLETE' and 'P1_PROGRESS paused' in logs)
    prior=ls(out,PRED)
    kernel=lambda i:'met23-p1-f-'+GPU[:10]+'-r'+str(i)
    i,state,logs=status(api,out,PRED,GPU,prior,kernel,True)
    if not logs:return
    parent=f.verify(out,PRED,GPU,prior)
    if 'final' not in parent:
        if mode!='recover':return
        if state=='ERROR' and i==1:
            audited_r1(api,logs,parent,prior)
        else:
            check(state=='COMPLETE' and 'P1_PROGRESS paused '+str(len(parent)) in logs and 'P1_STOP' not in logs)
        check(0<len(parent)<420 and i<10 and not keys)
        check(all(k.split('.')[0] in parent for k in prior if '.block' in k))
        f.launch(api,src,out,PRED,GPU,i+1,kernel(i+1),parent,seconds)
        return
    check(state=='COMPLETE' and parent['final']['sha'] in logs)
    print('P1_ACCEPTED f',parent['final']['sha'],flush=True)
    if mode!='prepare':return
    if not keys:save(out,base+'plan',data)
    check(attempt<4)
    launch(api,src,out,base,pin,attempt+1,stem(attempt+1),done,parent)

if __name__=='__main__':
    try:start()
    except Exception as exc:
        print('P1_ROUTE_ERROR',type(exc).__name__,[f.lineno for f in traceback.extract_tb(exc.__traceback__) if 'met23_p0' in f.filename])
        raise RuntimeError('Private paired analysis stopped') from None
