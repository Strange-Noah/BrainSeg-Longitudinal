"""D12 F0 imaging only. No training, new target production, or validation/test grants."""
from . import p1_dispatch as c
from .p1_dispatch import dump,sha,check,get,read,ls,save,connect,INDEX,ROOT,RAW,VIS
from .p1_long import ARMS,provider,CODE as TRAIN
from concurrent.futures import ThreadPoolExecutor
import re,time,json,os,hashlib,traceback
CODE='06fd020f461f3feb1f4b070d08a09dfa8077466f'
PACKAGE='806cb031f7cabb494d1d1c389400106784e1ac6d84b51c008fac1b743502aa15'
PARENT='56aadf10e4b14e73708d7a794784b96131981ee7cc72bddd68c9d09ecdbf8aa2'
FINAL='849268be1a1a3c4b9ecba13c2464a47342ba12f8a5273412743df6457440b4da'
NAMES={a+'-'+str(i) for a in ARMS for i in range(140)}
CHUNK=24*1024*1024
def plan(rev):
    return dump(dict(role='f',source=CODE,code=rev,parent=PARENT,final=FINAL,index=INDEX,bundle=PACKAGE,
        task='met23-p0-20261223T193006-031c45',phase='D12',training=False,reserve=10800,arms=ARMS,fold=0,
        gaussian=True,step=.5,tta=False,threshold=.1,edge=.5,steps=7500))

def block_count(index,tag):
    # Same axes and physical steps as f0_predict.lattice. Bound even a dense
    # selection, allow one rounding voxel per axis and NPZ headers/metadata.
    import math
    check(tag in NAMES)
    arm,i=tag.split('-')
    grid=index['grid'][index['test'][int(i)]]
    shape=grid['shape'];aff=grid['aff']
    check(len(shape)==3 and all(type(n) is int and n>0 for n in shape))
    net=[]
    for axis,spacing in enumerate((.5,.5,.6)):
        scale=math.hypot(*(aff[j][axis] for j in range(3)))
        check(math.isfinite(scale) and scale>0)
        net.append(math.ceil((shape[axis]-1)*scale/spacing)+2)
    size=4*math.prod(shape)+(10 if arm=='A2' else 8)*math.prod(net)+1048576
    return max(16,(size+CHUNK-1)//CHUNK)

def verify(out,base,pin,keys):
    index=json.loads(get(out,ROOT+INDEX+'.json',INDEX))
    def one(k):
        r=json.loads(read(out,base+k+'.json',2048))
        check(r['name']==k and r['source']==CODE and r['plan']==pin)
        b=get(out,base+k,r['sha'],60000)
        check(len(b)==r['n'])
        if k!='final':
            meta=json.loads(b)
            check(meta['name']==k and meta['plan']==pin and 1<=len(meta['parts'])<=block_count(index,k))
            check(len(meta['parts'])==(meta['n']+CHUNK-1)//CHUNK)
            h=hashlib.sha256();n=0
            for i,d in enumerate(meta['parts']):
                part=get(out,base+k+'.block'+str(i),d,CHUNK)
                check(len(part)==min(CHUNK,meta['n']-n))
                h.update(part);n+=len(part)
            check(n==meta['n'] and h.hexdigest()==meta['sha'])
        return k,r
    with ThreadPoolExecutor(8) as pool:
        done=dict(pool.map(one,sorted(k for k in NAMES|{'final'} if k+'.json' in keys)))
    if 'final' in done:
        check(set(done)==NAMES|{'final'} and sha(dump({k:done[k]['sha'] for k in NAMES}))==done['final']['sha'])
    print('P1_VERIFIED',len(done),sha(dump(done)),flush=True)
    return done

def launch(api,src,out,base,pin,attempt,stem,done,seconds):
    index=json.loads(get(out,ROOT+INDEX+'.json',INDEX))
    check(not index['off_grid'] and not index['prior_differences'] and index['visits']==VIS)
    g=index['groups']
    check(len(set(g['f0']))==42 and len(set(g['long']))==168 and not set(g['long'])&set(g['f0']))
    test=index['test']
    check(len(set(test))==len(test)==140 and not set(test)&set(index['train']))
    prior='private-bench/met23-p1-long/'+PARENT+'/'
    parent=json.loads(get(out,prior+'plan',PARENT))
    check(parent['source']==TRAIN and parent['index']==INDEX and parent['steps']==7500 and parent['arms']==list(ARMS))
    final=json.loads(get(out,prior+'final',FINAL))
    get(src,'private-bench/bundles/'+PACKAGE+'.tar',PACKAGE,16000000)
    ttl=seconds+10800
    def sign(pair,k,put=False):
        client,bucket=pair
        params=dict(Bucket=bucket,Key=k)
        if put:params['IfNoneMatch']='*'
        return client.generate_presigned_url('put_object' if put else 'get_object',Params=params,ExpiresIn=ttl)
    inputs={}
    def add(name,pair,key,h=None):
        head=pair[0].head_object(Bucket=pair[1],Key=key)
        h=h or head['Metadata']['sha256']
        check(re.fullmatch('[a-f0-9]{64}',h))
        inputs[name]=dict(sha=h,size=head['ContentLength'],url=sign(pair,key))
    add('index',out,ROOT+INDEX+'.json',INDEX)
    vk=RAW+'manifests/'+VIS+'/visits.jsonl'
    add('visits',src,vk,VIS)
    add('final',out,prior+'final',FINAL)
    for a in ARMS:
        k=a+'-7500';h=final[a]['sha']
        rec=json.loads(read(out,prior+k+'.json',2048))
        check(rec['plan']==PARENT and rec['source']==TRAIN and rec['name']==k and rec['sha']==h)
        meta=json.loads(get(out,prior+k,h,20000))
        check(final[a]['cursor']==meta['cursor']==7500 and meta['arm']==a and meta['identity']==sha(dump([PARENT,a])))
        check(1<=len(meta['parts'])<=36)
        add(k,out,prior+k,h)
        for j,d in enumerate(meta['parts']):add(k+'-'+str(j),out,prior+k+'.block'+str(j),d)
    by={v['exam_id']:v for v in map(json.loads,get(src,vk,VIS).splitlines()) if v['exam_id'] in set(test)}
    check(len(by)==140 and {v['patient_id'] for v in by.values()}==set(g['f0']))
    paths={v['modalities'][k] for v in by.values() for k in ('t1n','t1c','t2','t2f')}
    def grant(path):
        check(re.fullmatch(r'[a-zA-Z0-9_./-]+\.nii\.gz',path) and '..' not in path and not path.startswith('/'))
        add(sha(path.encode()),src,RAW+'raw/'+path)
    with ThreadPoolExecutor(12) as pool:list(pool.map(grant,sorted(paths)))
    def obj(k):return dict(get=sign(out,k),put=sign(out,k,True))
    outputs={}
    for tag in (NAMES|{'final'})-set(done):
        k=base+tag
        rec=obj(k)
        rec.update(receipt=sign(out,k+'.json',True),proof=sign(out,k+'.json'))
        if tag!='final':rec['blocks']=[obj(k+'.block'+str(i)) for i in range(block_count(index,tag))]
        outputs[tag]=rec
    pkg=dict(plan=pin,role='f',formal=False,attempt=attempt,parent=PARENT,source=CODE,inputs=inputs,outputs=outputs,
             completed=done,expires=int(time.time())+ttl,seconds=seconds,bundle=PACKAGE,
             bundle_url=sign(src,'private-bench/bundles/'+PACKAGE+'.tar'))
    c.submit(api,out,base,stem,pkg)

def start():
    from kaggle.api.kaggle_api_extended import KaggleApi
    e=os.environ;mode=e['MODE'];seconds=int(e['GPU_SESSION_SECONDS'])
    check(e['GITHUB_REPOSITORY']=='Strange-Noah/BrainSeg-Longitudinal' and e['GITHUB_ACTOR']=='Strange-Noah'
          and e['GITHUB_REF']=='refs/heads/main' and e['GITHUB_EVENT_NAME']=='workflow_dispatch'
          and mode in ('prepare','collect','recover') and e['FORMAL_TRAINING_AUTHORIZED']=='false')
    if mode=='collect':check(int(e['APPROVED_GPU_BUDGET_SECONDS'])==0)
    else:check(600<=seconds<=10200 and e['FREE_RESOURCE_AUTHORIZED']=='true' and int(e['APPROVED_GPU_BUDGET_SECONDS'])==seconds)
    src,out=connect(),connect(output=True)
    data=plan(e['NOVO_SOURCE_SHA'])
    pin=sha(data);base='private-bench/met23-p1-f0/'+pin+'/'
    keys=ls(out,base)
    api=KaggleApi();api.authenticate()
    stem=lambda i:'met23-p1-f-'+pin[:10]+'-r'+str(i)
    if 'plan' not in keys:
        check(mode=='prepare' and not keys)
        save(out,base+'plan',data)
    check(get(out,base+'plan',pin)==data)
    attempt=sum(k.startswith('claim-') for k in keys)
    print('P1_PLAN f',pin,attempt,flush=True)
    done={}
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
            print('P1_ACCEPTED f',done['final']['sha'],flush=True)
            return
        if mode!='recover':return
        check(state=='COMPLETE' and 'P1_PROGRESS paused' in logs)
    else:check(mode=='prepare')
    check(attempt<5)
    launch(api,src,out,base,pin,attempt+1,stem(attempt+1),done,seconds)

if __name__=='__main__':
    try:start()
    except Exception as exc:
        print('P1_ROUTE_ERROR',type(exc).__name__,[f.lineno for f in traceback.extract_tb(exc.__traceback__) if 'met23_p0' in f.filename])
        raise RuntimeError('Private F0 stopped') from None
