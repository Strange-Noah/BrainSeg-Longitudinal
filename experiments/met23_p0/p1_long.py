"""D11 Long training. This launcher only accepts the completed and verified target set."""
from . import p1_dispatch as c
from .p1_dispatch import dump,sha,check,get,read,ls,save,connect,INDEX,ROOT,WEIGHTS,RAW,VIS,ARCH,IMAGE
from concurrent.futures import ThreadPoolExecutor
import re,time,json,os,hashlib,traceback
CODE='4d915126b9356e92b051dc47fae484a835969dd9'
PACKAGE='cf45f48a0423876b963e79656bf9a0a43f24c67e4bc81c6662852b2a5facd083'
TARGET='c2f3f0e0dc6a2293bb50168507803da0417addc426494e12bc3c4034f1782a5e'
BRAIN='mathewzhou/met23-p1-b-5a17f98bd4-r1-batch'
TAG='mathewzhou/met23-p1-a-c2f3f0e0dc-r'
ARMS=('A0','A1','A2')
REQUIRED={a+'-'+str(i) for a in ARMS for i in range(250,7501,250)}|{'final'}

def provider(api,slug,gpu):
    from kaggle.api.kaggle_api_extended import ApiGetKernelRequest
    q=ApiGetKernelRequest();q.user_name,q.kernel_slug=slug.split('/')
    with api.build_kaggle_client() as client:
        m=client.kernels.kernels_api_client.get_kernel(q).to_dict()['metadata']
    check(m['ref']==slug and m['isPrivate'] and m['currentVersionNumber']==1 and bool(m.get('enableGpu'))==gpu)
    state=api.kernels_status(slug).status.name.upper()
    if state!='QUEUED':check(m.get('dockerImage','').endswith('@sha256:'+IMAGE['gpu' if gpu else 'cpu']))
    print('P1_STATE',slug,m['id'],1,state,flush=True)
    return state

def targets(api,out):
    parent,n,verified=c.PRIOR['a']
    orig='private-bench/met23-p1-d10/'+parent+'/'
    base='private-bench/met23-p1-d11/'+TARGET+'/'
    v=json.loads(get(out,base+'plan',TARGET))
    check(v['source']==c.SOURCE and v['bundle']==c.BUNDLE and v['parent']==parent and v['index']==INDEX and v['role']=='a')
    keys=ls(out,base)
    attempt=sum(k.startswith('claim-') for k in keys)
    slug=TAG+str(attempt)+'-batch'
    check(provider(api,slug,False)=='COMPLETE' and 'final.json' in keys)
    names={'case-'+str(i) for i in range(606)}|{'weights','final'}
    prev=c.audit(out,orig,parent,names,ls(out,orig),c.OLD)
    check(sha(dump(prev))==verified and len(prev)==n+1)
    new=c.audit(out,base,TARGET,names,keys)
    check(not set(prev)&set(new) and set(prev)|set(new)==names)
    check(new['final']['sha'] in api.kernels_logs(slug+'/1'))
    print('P1_VERIFIED_TARGETS',608,sha(dump({**prev,**new})),flush=True)
    return {k:(orig if k in prev else base,v) for k,v in {**prev,**new}.items()}

def verify(out,base,pin,keys):
    done={}
    def one(key):
        r=json.loads(read(out,base+key+'.json',2048))
        tag=r['name']
        check(r['plan']==pin and r['source']==CODE)
        b=get(out,base+key,r['sha'],20000)
        check(len(b)==r['n'])
        obj=json.loads(b)
        if key=='final':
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
        return tag,dict(r,object=key)
    tasks=sorted(k[:-5] for k in keys if k.endswith('.json') and k[:-5] in keys)
    with ThreadPoolExecutor(8) as pool:done.update(pool.map(one,tasks))
    check(len(done)==len(tasks))
    if 'final' in done:
        result=json.loads(read(out,base+'final',20000))
        check(set(done)>=REQUIRED and all(result[a]['sha']==done[a+'-7500']['sha'] for a in ARMS))
    print('P1_VERIFIED',len(done),sha(dump(done)),flush=True)
    return done

def launch(api,src,out,base,pin,attempt,stem,done,seconds,index):
    check(provider(api,BRAIN,True) in ('COMPLETE','ERROR'))
    approved=targets(api,out)
    get(src,'private-bench/bundles/'+PACKAGE+'.tar',PACKAGE,16000000)
    ttl=seconds+10800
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
        if tag!='final':rec['blocks']=[obj(key+'.block'+str(i),write) for i in range(36)]
        outputs[tag]=rec
    pkg=dict(plan=pin,role='l',formal=True,attempt=attempt,source=CODE,inputs=inputs,outputs=outputs,
             completed=done,expires=int(time.time())+ttl,seconds=seconds,bundle=PACKAGE,
             bundle_url=sign(src,'private-bench/bundles/'+PACKAGE+'.tar'))
    c.submit(api,out,base,stem,pkg)

def start():
    from kaggle.api.kaggle_api_extended import KaggleApi
    e=os.environ;mode=e['MODE'];seconds=int(e['GPU_SESSION_SECONDS'])
    check(e['GITHUB_REPOSITORY']=='Strange-Noah/BrainSeg-Longitudinal' and e['GITHUB_ACTOR']=='Strange-Noah'
          and e['GITHUB_REF']=='refs/heads/main' and e['GITHUB_EVENT_NAME']=='workflow_dispatch'
          and mode in ('formal','collect','recover') and e['FORMAL_TRAINING_AUTHORIZED']=='true'
          and e['FREE_RESOURCE_AUTHORIZED']=='true' and int(e['APPROVED_GPU_BUDGET_SECONDS'])==seconds
          and 1800<=seconds<=32400)
    src,out=connect(),connect(output=True)
    index=json.loads(get(out,ROOT+INDEX+'.json',INDEX))
    check(index['weights']==WEIGHTS and not index['off_grid'] and not index['prior_differences'] and index['visits']==VIS)
    plan=dump(dict(role='l',source=CODE,code=e['NOVO_SOURCE_SHA'],parent=TARGET,reserve=10800,bundle=PACKAGE,index=INDEX,
              arms=ARMS,steps=7500,batch=2,task='met23-p0-20261223T193006-031c45',phase='P1',formal=True))
    pin=sha(plan);base='private-bench/met23-p1-long/'+pin+'/'
    keys=ls(out,base)
    api=KaggleApi();api.authenticate()
    stem=lambda i:'met23-p1-l-'+pin[:10]+'-r'+str(i)
    if 'plan' not in keys:
        check(mode=='formal' and not keys)
        save(out,base+'plan',plan)
    check(get(out,base+'plan',pin)==plan)
    attempt=sum(k.startswith('claim-') for k in keys)
    print('P1_PLAN l',pin,attempt,flush=True)
    if attempt:
        slug='mathewzhou/'+stem(attempt)+'-batch'
        check(json.loads(read(out,base+'claim-'+str(attempt),2048))['plan']==pin)
        state=provider(api,slug,True)
        print('P1_HEALTH',sum(k.endswith('.json') for k in keys),flush=True)
        if state not in ('COMPLETE','ERROR'):return
        logs=api.kernels_logs(slug+'/1')
        for m in re.findall(r'P1_(?:STOP|IMPORT|PROGRESS) [A-Za-z0-9@.,_ -]{1,180}',logs)[-6:]:print(m,flush=True)
        done=verify(out,base,pin,keys)
        if 'final' in done:
            check(state=='COMPLETE' and done['final']['sha'] in logs)
            print('P1_ACCEPTED long',done['final']['sha'],flush=True)
            return
        check(state=='COMPLETE' and 'P1_PROGRESS paused' in logs)
        if mode!='recover':return
    else:
        check(mode=='formal')
        done={}
    check(attempt<12)
    launch(api,src,out,base,pin,attempt+1,stem(attempt+1),done,seconds,index)

if __name__=='__main__':
    try:start()
    except Exception as exc:
        print('P1_ROUTE_ERROR',type(exc).__name__,[f.lineno for f in traceback.extract_tb(exc.__traceback__) if f.filename==__file__])
        raise RuntimeError('Private Long stopped') from None
