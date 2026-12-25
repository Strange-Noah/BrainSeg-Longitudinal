"""Fixed D08 formal tasks. No external code runs with storage credentials."""
import json,re,os,time,zipfile,tempfile,traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from cloud.storage import connect
from .dispatch import cli
from .p1_index import get,ROOT,WEIGHTS
from .inputs import ARCH,RAW,VIS,MP,MAPS
from .formal import SCR,SLUG,read,sha,check,IMAGE

SOURCE='22c1de1c9e720840df52e5bb10199f89cdc58897'
BUNDLE='9e72b08004b295d7da65aa68ed9294fa0cb151489d02b3451afd39257d4b2b69'
OLD='a05f1902a118839feba62a378ddcb2806820dde9'
ORIGINAL='10d4f68df6d960f9a1c2d865e9665b0d90545ec8a2e56c91da0a27d315770b6a'
INDEX='11584eb5607de2369ed9bcd49900283b2730e8d1876ce95382faa335c77c6a1a'
BUDGET=14400
PRIOR={
 'b':('f702adc9dd56f44ca8c690b5c36287f1bc6ec1c4cafb0213f97542ab56d6269c',127,'3a9920b8af459fbb9d128f7931280f52417f7422f7f7420666269ac4ce5939ea'),
 'a':('5ebe6e38ba840d18768b96a038625680e83671e121cf4f8c26281418c175162a',26,'9b84194ad9b13446db318c253f1234e03d25f4e1b390fda8e426addc05da6ea3')}

def dump(v):return json.dumps(v,sort_keys=True,separators=(',',':')).encode()

def ls(pair,prefix):
    c,b=pair
    return {o['Key'][len(prefix):] for pg in c.get_paginator('list_objects_v2').paginate(Bucket=b,Prefix=prefix)
            for o in pg.get('Contents',[])}

def save(pair,key,data):
    c,b=pair
    c.put_object(Bucket=b,Key=key,Body=data,IfNoneMatch='*',Metadata={'sha256':sha(data)})
    check(read(pair,key,len(data))==data)

def audit(out,base,pin,names,keys,source=SOURCE):
    done={}
    def verify(key):
        rec=json.loads(read(out,base+key+'.json',2048))
        tag=rec['name']
        check(rec['source']==source and rec['plan']==pin and (tag==key or
              ('-pause-' in key and tag.startswith(key+'-') and tag[len(key)+1:].isdigit())))
        check(key in names or re.fullmatch(r'I(?:-minus|0|2)-[0-4]-pause-[1-9]',key))
        b=read(out,base+key,950000000)
        check(len(b)==rec['n'] and sha(b)==rec['sha'])
        if key.startswith('case-') and b.startswith(b'{"parts":'):
            import hashlib
            obj=json.loads(b)
            full=hashlib.sha256();n=0
            for i,h in enumerate(obj['parts']):
                part=key+'-part-'+str(i)
                check(part in keys and part+'.json' in keys)
                v=read(out,base+part,24*1024*1024)
                check(sha(v)==h)
                full.update(v);n+=len(v)
            check(n==obj['size'] and full.hexdigest()==obj['sha'])
        return tag,dict(rec,object=key)
    tasks=[k[:-5] for k in keys if k.endswith('.json') and k[:-5] in keys]
    with ThreadPoolExecutor(4) as pool:done.update(pool.map(verify,tasks))
    check(len(done)==len(tasks))
    return done

def publish(api,src,out,role,pin,index,base,attempt,stem,seconds,done,names):
    gpu=role=='b'
    ttl=seconds+10800
    grants={}
    def sign(pair,key,put=False):
        c,b=pair
        p=dict(Bucket=b,Key=key)
        if put:p['IfNoneMatch']='*'
        return c.generate_presigned_url('put_object' if put else 'get_object',Params=p,ExpiresIn=ttl)
    def add(name,pair,key,h):
        head=pair[0].head_object(Bucket=pair[1],Key=key)
        digest=h or head['Metadata']['sha256']
        check(re.fullmatch('[a-f0-9]{64}',digest))
        grants[name]=dict(url=sign(pair,key),sha=digest,size=head['ContentLength'])
    add('index',out,ROOT+INDEX+'.json',INDEX)
    vk=RAW+'manifests/'+VIS+'/visits.jsonl'
    add('visits',src,vk,VIS)
    w='resenc_m' if gpu else 'long'
    add(w,src,ARCH+'private/'+w+'/'+WEIGHTS[w],WEIGHTS[w])
    if gpu:
        add('scratch',src,ARCH+'private/scratch/'+SCR,SCR)
        add('maps',src,MAPS+MP,MP)
    rows=index['test' if gpu else 'train']
    by={j['exam_id']:j for j in map(json.loads,get(src,vk,VIS).splitlines()) if j['exam_id'] in set(rows)}
    paths=set()
    for i,x in enumerate(rows):
        if 'case-'+str(i) in done:continue
        paths.add(by[x]['segmentation'])
        for k in (['t1n','t1c','t2','t2f'] if gpu else ['t1c']):paths.add(by[x]['modalities'][k])
    def one(s):
        check(re.fullmatch(r'[a-zA-Z0-9_./-]+\.nii\.gz',s) and '..' not in s and not s.startswith('/'))
        add(sha(s.encode()),src,RAW+'raw/'+s,None)
    with ThreadPoolExecutor(12) as pool:list(pool.map(one,sorted(paths)))
    outputs={}
    for key in names-set(done):
        k=base+key
        outputs[key]=dict(get=sign(out,k),put=sign(out,k,True),receipt=sign(out,k+'.json',True),proof=sign(out,k+'.json'))
    for key,rec in done.items():
        location=base if rec['plan']==pin else 'private-bench/met23-p1-d10/'+PRIOR[role][0]+'/'
        outputs[key]=dict(get=sign(out,location+rec['object']))
    pkg=dict(plan=pin,role=role,formal=True,attempt=attempt,source=SOURCE,inputs=grants,outputs=outputs,
             completed=done,expires=int(time.time())+ttl,seconds=seconds,bundle=BUNDLE,
             bundle_url=sign(src,'private-bench/bundles/'+BUNDLE+'.tar'))
    submit(api,out,base,stem,pkg)

def submit(api,out,base,stem,pkg):
    gpu=pkg['role'] in ('b','l','f')
    attempt,seconds,pin,grants=(pkg[k] for k in ('attempt','seconds','plan','inputs'))
    body=dump(pkg);digest=sha(body)
    dataset='mathewzhou/'+stem+'-inputs';kernel='mathewzhou/'+stem+'-batch'
    check(not any(d.ref==dataset for d in api.dataset_list(mine=True,search=stem)))
    check(not any(k.ref==kernel for k in api.kernels_list(mine=True,search=stem)))
    def quota():
        q=api.quota_view().gpu_quota
        check(not q.is_pay_to_scale_enabled)
        if gpu:check((q.total_time_allowed-q.time_used-q.time_reserved).total_seconds()>=10800+seconds)
    quota()
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp);data=path/'data';data.mkdir()
        (data/'lease.json').write_bytes(body)
        (data/'dataset-metadata.json').write_bytes(dump(dict(id=dataset,title=stem.replace('-',' ')+' inputs',licenses=[dict(name='other')],isPrivate=True)))
        save(out,base+'claim-'+str(attempt),dump(dict(run=os.environ['GITHUB_RUN_ID'],plan=pin,grant=digest,
            code=os.environ['NOVO_SOURCE_SHA'],seconds=seconds,expires=pkg['expires'])))
        cli('datasets','create','-p',str(data),'-q','-t')
        for _ in range(36):
            try:
                api.dataset_download_files(dataset,path=tmp,force=True,quiet=True)
                with zipfile.ZipFile(next(path.glob('*.zip'))) as z:check(z.read('lease.json')==body)
                break
            except Exception:time.sleep(10)
        else:raise RuntimeError('private input not ready')
        folder=path/'job';folder.mkdir()
        source='EXPECTED='+repr(digest)+'\nPIN='+repr(pin)+'\n'
        source+=Path(__file__).with_name('device.py').read_text()+'\n'+Path(__file__).with_name('p1_entry.py').read_text()
        (folder/'main.py').write_text(source)
        (folder/'kernel-metadata.json').write_bytes(dump(dict(id=kernel,title=stem.replace('-',' ')+' batch',code_file='main.py',
          language='python',kernel_type='script',is_private=True,enable_gpu=gpu,enable_internet=True,dataset_sources=[dataset],competition_sources=[],kernel_sources=[])))
        quota()
        result=cli('kernels','push','-p',str(folder),'-t',str(seconds),*(['--accelerator','NvidiaTeslaT4'] if gpu else []))
        check(re.search(r'version\s+1\b',result,re.I))
        print('P1_SUBMITTED',kernel,1,digest,len(grants),flush=True)

def start(role):
    from kaggle.api.kaggle_api_extended import KaggleApi,ApiGetKernelRequest
    e=os.environ
    gpu=role=='b'
    check(e['GITHUB_REPOSITORY']=='Strange-Noah/BrainSeg-Longitudinal' and e['GITHUB_ACTOR']=='Strange-Noah'
          and e['GITHUB_REF']=='refs/heads/main' and e['GITHUB_EVENT_NAME']=='workflow_dispatch'
          and e['MODE'] in ('formal','collect','recover') and e['FORMAL_TRAINING_AUTHORIZED']=='true'
          and e['FREE_RESOURCE_AUTHORIZED']=='true' and int(e['APPROVED_GPU_BUDGET_SECONDS'])==(BUDGET if gpu else 0))
    seconds=BUDGET if gpu else 21600
    check(int(e['GPU_SESSION_SECONDS'])==seconds)
    src,out=connect(),connect(output=True)
    index=json.loads(get(out,ROOT+INDEX+'.json',INDEX))
    check(index['code']=='e1ffdafb1cb62f463ff8937ca0d7506aba27062d' and not index['off_grid'] and not index['prior_differences'])
    check(index['weights']==WEIGHTS and index['visits']==VIS)
    groups=index['groups']
    if gpu:
        v=index['reports']['resenc_m']
        check(v['epoch']==39 and v['exclude_fold']==0 and v['num_classes']==v['classes']==25 and v['encoder']==448)
        a,b,c=map(set,(groups['res_fit'],groups['res_monitor'],groups['f0']))
        check([len(a),len(b),len(c),len(a|b|c)]==[157,10,42,209] and a|b==set(groups['long'])-set(groups['qc']))
    else:
        v=index['reports']['long']
        check(v['current_epoch']==300 and v['fold']==0 and v['is_long'] and v['fusion']==30)
        check(len(set(groups['long']))==168 and not set(groups['long'])&set(groups['f0']))
    get(src,'private-bench/bundles/'+BUNDLE+'.tar',BUNDLE,16000000)
    parent,count,verified=PRIOR[role]
    prior='private-bench/met23-p1-d10/'+parent+'/'
    raw=json.loads(get(out,prior+'plan',parent))
    check(raw['source']==OLD and raw['bundle']==ORIGINAL and raw['index']==INDEX and raw['role']==role)
    oldkeys=ls(out,prior)
    inherited={'case-'+str(i) for i in range(count)}|{'weights'}
    check(not any(x+'.json' not in oldkeys or x not in oldkeys for x in inherited))
    print('P1_OLD',count,'unreceipted_next',int('case-'+str(count) in oldkeys),flush=True)
    plan=dump(dict(role=role,source=SOURCE,code=os.environ['NOVO_SOURCE_SHA'],parent=parent,parent_digest=verified,reserve=10800,bundle=BUNDLE,index=INDEX,seconds=seconds,
                   task='met23-p0-20261223T193006-031c45',phase='P1',formal=True))
    pin=sha(plan)
    base='private-bench/met23-p1-d11/'+pin+'/'
    keys=ls(out,base)
    if 'plan' not in keys:
        check(e['MODE']=='formal' and not keys)
        save(out,base+'plan',plan)
    check(get(out,base+'plan',pin)==plan)
    names={'case-'+str(i) for i in range(140 if gpu else 606)}|{'weights','final'}
    stems=[mode+'-'+str(f) for mode in ('I-minus','I0','I2') for f in range(5)]
    if gpu:names.update(s+'-'+t for s in stems for t in ['oof']+[str(i) for i in range(250,2001,250)])
    api=KaggleApi();api.authenticate()
    def stem(i):return 'met23-p1-'+role+'-'+pin[:10]+'-r'+str(i)
    def status(i):
        slug='mathewzhou/'+stem(i)+'-batch'
        req=ApiGetKernelRequest();req.user_name,req.kernel_slug=slug.split('/')
        for _ in range(16):
            with api.build_kaggle_client() as client:
                meta=client.kernels.kernels_api_client.get_kernel(req).to_dict()['metadata']
            check(meta['ref']==slug and meta['isPrivate'] and meta['currentVersionNumber']==1)
            if meta.get('dockerImage'):break
            time.sleep(5)
        check(meta.get('dockerImage','').endswith('@sha256:'+IMAGE['gpu' if gpu else 'cpu']))
        state=api.kernels_status(slug).status.name.upper()
        print('P1_STATE',slug,int(meta['id']),1,state,flush=True)
        return state
    required=names.copy()
    if gpu:names.update('case-'+str(i)+'-part-'+str(j) for i in range(count,140) for j in range(64))
    attempt=sum(k.startswith('claim-') for k in keys)
    if attempt:
        check(json.loads(read(out,base+'claim-'+str(attempt),2048))['plan']==pin)
        state=status(attempt)
        print('P1_HEALTH',count+sum(bool(re.fullmatch(r'case-[0-9]+\.json',k)) for k in keys),
              sum(k.startswith('I') and k.endswith('.json') for k in keys),flush=True)
        if state not in ('COMPLETE','ERROR'):return
    else:check(e['MODE']=='formal')
    done=audit(out,prior,parent,inherited,oldkeys,OLD)
    check(set(done)==inherited and sha(dump(done))==verified)
    print('P1_INHERITED',len(done),verified,flush=True)
    print('P1_PLAN',role,pin,attempt,flush=True)
    if attempt:
        logs=api.kernels_logs('mathewzhou/'+stem(attempt)+'-batch/1')
        for m in re.findall(r'P1_(?:STOP|IMPORT|PROGRESS) [A-Za-z0-9@.,_ -]{1,180}',logs)[-5:]:
            print(m,flush=True)
        extra=audit(out,base,pin,names,keys)
        check(not set(extra)&set(done))
        done.update(extra)
        print('P1_VERIFIED',len(done),sha(dump(done)),flush=True)
        if 'final' in done:
            check(set(done)>=required and state=='COMPLETE' and done['final']['sha'] in logs)
            print('P1_ACCEPTED',role,done['final']['sha'],flush=True)
            return
        check(state=='COMPLETE' and 'P1_PROGRESS paused' in logs)
        if e['MODE']!='recover':return

    attempt+=1
    check(1<=attempt<=4)
    if gpu:names.update(s+'-pause-'+str(attempt) for s in stems)
    publish(api,src,out,role,pin,index,base,attempt,stem(attempt),seconds,done,names)
    status(attempt)


def run(role):
    try:start(role)
    except Exception as exc:
        print('P1_ROUTE_ERROR',type(exc).__name__,[f.lineno for f in traceback.extract_tb(exc.__traceback__) if f.filename==__file__])
        raise RuntimeError('Private P1 task stopped') from None
