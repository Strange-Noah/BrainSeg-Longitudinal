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
PINNED={'arms': ['S0', 'S1'], 'bundle': '0f630e15d6e1c046de16c823d0f7c94b6eef1dc00e7a8c3d2152a90afd801547', 'bytes': 5898240, 'members': 633, 'science': '5f6e944f3529114da21fb6ead28512e82a0a270b', 'seconds': 8400, 'steps': 7500}
CODE=PINNED['science']
PACKAGE=PINNED['bundle']
PARENT='0d2b552ecf1af7d1ff437fdcdc6475d3a859d8f0b6ad68a717412a604afad23d'
FINAL='2b2e37959eb7fd6d0a71c51e1cdc974242ff283556d4daf54b97e7d5128e9ad7'
TRAIN='dadefd5341be63c61df84bcaeab3e078a21363d9'
PREFIX='private-bench/met23-p1-sphere19/'
ARMS=('S0','S1')
INDICES=list(range(32))
NAMES={a+'-'+str(i) for i in INDICES for a in ARMS}
CHUNK=24*1024*1024
def authorize(e):
    check(e['GITHUB_ACTOR'] == 'Strange-Noah' and e['GITHUB_REF'] == 'refs/heads/main')
    check(e['GITHUB_EVENT_NAME'] == 'workflow_dispatch')
    check(e['GITHUB_REPOSITORY'] == e['NOVO_REPOSITORY'] == 'Strange-Noah/BrainSeg-Longitudinal')
    check(e['NOVO_APPROVED_WORKSTREAM_REF'] == 'origin/model/longitudinal-tracking')
    check(re.fullmatch('[a-f0-9]{40}', e['NOVO_SOURCE_SHA']))
    check(e['ENTRYPOINT'] == 'experiments.met23_p0.s19_infer')
    check(e['MODE'] in ('prepare', 'collect') and not e['KERNEL'] and not e['DATASET'])
    check(e['FORMAL_TRAINING_AUTHORIZED']=='false')
    if e['MODE']=='prepare':
        check(e['FREE_RESOURCE_AUTHORIZED']=='true' and int(e['GPU_SESSION_SECONDS'])==int(e['APPROVED_GPU_BUDGET_SECONDS'])==8400)
    else:
        check(e['FREE_RESOURCE_AUTHORIZED']=='false' and int(e['APPROVED_GPU_BUDGET_SECONDS'])==0)
    return dict(PINNED,role='sphere19',code=e['NOVO_SOURCE_SHA'],index=INDEX,indices=INDICES,parent=PARENT,
                final=FINAL,training=False,image=IMAGE['gpu'],phase='P1.1',reserve=10800,task='met23-p0-20261223T193006-031c45')

def block_count(index,tag,names=NAMES):
    import math
    check(tag in names)
    a,i=tag.split('-')
    g=index['grid'][index['test'][int(i)]]
    n=1
    for axis,spacing in enumerate((.5,.5,.6)):
        scale=math.hypot(*(g['aff'][j][axis] for j in range(3)))
        check(math.isfinite(scale) and scale>0)
        n*=math.ceil((g['shape'][axis]-1)*scale/spacing)+2
    return (n*(16 if a=='S0' else 20)+CHUNK-1)//CHUNK

def verify(out,base,pin,keys,names=NAMES):
    import zlib,numpy as np
    index=json.loads(get(out,ROOT+INDEX+'.json',INDEX))
    def one(tag):
        rec=json.loads(read(out,base+tag+'.json',2048))
        check(rec['plan']==pin and rec['name']==tag and rec['source']==CODE)
        data=get(out,base+tag,rec['sha'],1000000)
        check(len(data)==rec['n'])
        v=json.loads(data)
        if tag!='final':
            a,i=tag.split('-')
            e=index['test'][int(i)]
            grid=index['grid'][e]
            check(v['plan']==pin and v['name']==tag and v['arm']==a and v['exam']==e)
            check(v['codec']=='shuffle4-zlib1' and v['dtype']=='<f4' and v['source_shape']==grid['shape'])
            aff=np.array(grid['aff']);step=np.array([.6,.5,.5])/np.linalg.norm(aff[:3,:3],axis=0)[::-1]
            shape=np.floor((np.array(grid['shape'][::-1])-1)/step).astype(int)+1
            mat=np.eye(4);mat[:3,:3]=np.diag(step)[::-1]
            check(v['shape']==[4 if a=='S0' else 5,*shape.tolist()] and np.allclose(v['grid'],aff@mat,rtol=0,atol=1e-7))
            check(np.allclose(v['aff'],aff,rtol=0,atol=1e-7))
            check(v['n']==int(np.prod(v['shape']))*4 and len(v['parts'])==(v['n']+CHUNK-1)//CHUNK<=block_count(index,tag,names))
            total=hashlib.sha256();n=0
            for j,(h,size,unpacked) in enumerate(v['parts']):
                block=get(out,base+tag+'.block'+str(j),h,CHUNK+65536)
                check(len(block)==size)
                z=zlib.decompressobj()
                a0=z.decompress(block,CHUNK+1)
                check(z.eof and not z.unused_data and len(a0)==min(v['n']-n,CHUNK))
                raw=np.frombuffer(a0,np.uint8).reshape(4,-1).T.copy().tobytes()
                check(sha(raw)==unpacked and np.isfinite(np.frombuffer(raw,'<f4')).all())
                total.update(raw);n+=len(raw)
            check(total.hexdigest()==v['sha'] and n==v['n'])
        return tag,rec
    with ThreadPoolExecutor(8) as pool:
        done=dict(pool.map(one,sorted(k for k in names|{'final'} if k+'.json' in keys)))
    if 'final' in done:
        check(set(done)==names|{'final'} and sha(dump({k:done[k]['sha'] for k in names}))==done['final']['sha'])
    print('S19_VERIFIED',len(done),sha(dump(done)),flush=True)
    return done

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
    check(pkg['role']=='sphere19' and pkg['attempt']==1 and pkg['seconds']==8400)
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
        check(left>=10800+8400+1380 and q.time_reserved.total_seconds()==0)
        print('S19_FREE',int(left),flush=True)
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
        source+=Path(__file__).with_name('device.py').read_text()+'\n'+Path(__file__).with_name('s19_worker.py').read_text()
        (folder/'main.py').write_text(source)
        (folder/'kernel-metadata.json').write_bytes(dump(dict(id=kernel,title=stem.replace('-',' ')+' batch',code_file='main.py',
          language='python',kernel_type='script',is_private=True,enable_gpu=gpu,enable_internet=True,dataset_sources=[dataset],competition_sources=[],kernel_sources=[])))
        idle(api)
        quota()
        check(not pkg['completed'] and ls(out,base)=={'plan','claim-1'})
        result=cli('kernels','push','-p',str(folder),'-t',str(seconds),*(['--accelerator','NvidiaTeslaT4'] if gpu else []))
        check(re.search(r'version\s+1\b',result,re.I))
        print('S19_SUBMITTED',pin,kernel,1,int(items[0].id),digest,len(grants),pkg['expires'],flush=True)

def launch(api,src,out,base,pin,attempt,stem,done,seconds,*,arms=ARMS,indices=INDICES,publish=submit):
    names={a+'-'+str(i) for a in arms for i in indices}
    index=json.loads(get(out,ROOT+INDEX+'.json',INDEX))
    check(not index['off_grid'] and not index['prior_differences'] and index['visits']==VIS)
    g=index['groups']
    check(len(set(g['f0']))==42 and len(set(g['long']))==168 and not set(g['long'])&set(g['f0']))
    test=index['test']
    check(len(set(test))==len(test)==140 and not set(test)&set(index['train']))
    prior='private-bench/met23-p1-d18/'+PARENT+'/'
    parent=json.loads(get(out,prior+'plan',PARENT))
    check(parent['source']==TRAIN and parent['index']==INDEX and parent['steps']==7500 and parent['arms']==list(ARMS))
    final=json.loads(get(out,prior+'final',FINAL))
    get(src,'private-bench/bundles/'+PACKAGE+'.tar',PACKAGE,16000000)
    ttl=seconds+28800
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
    for a in arms:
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
    need={test[i] for i in indices}
    need|={index['history'][e] for e in list(need) if index['history'][e] is not None}
    check(need<=set(by))
    paths={v['modalities'][k] for v in by.values() if v['exam_id'] in need for k in ('t1n','t1c','t2','t2f')}
    def grant(path):
        check(re.fullmatch(r'[a-zA-Z0-9_./-]+\.nii\.gz',path) and '..' not in path and not path.startswith('/'))
        add(sha(path.encode()),src,RAW+'raw/'+path)
    with ThreadPoolExecutor(12) as pool:list(pool.map(grant,sorted(paths)))
    def obj(k):return dict(get=sign(out,k),put=sign(out,k,True))
    outputs={}
    for tag in (names|{'final'})-set(done):
        k=base+tag
        rec=obj(k)
        rec.update(receipt=sign(out,k+'.json',True),proof=sign(out,k+'.json'))
        if tag!='final':rec['blocks']=[obj(k+'.block'+str(i)) for i in range(block_count(index,tag,names))]
        outputs[tag]=rec
    pkg=dict(plan=pin,role='sphere19',session=obj(base+'session'),indices=indices,formal=False,attempt=attempt,parent=PARENT,source=CODE,inputs=inputs,outputs=outputs,
             completed=done,expires=int(time.time())+ttl,seconds=seconds,bundle=PACKAGE,
             bundle_url=sign(src,'private-bench/bundles/'+PACKAGE+'.tar'))
    publish(api,out,base,stem,pkg)

def start():
    from kaggle.api.kaggle_api_extended import KaggleApi
    plan=dump(authorize(os.environ));pin=sha(plan)
    base=PREFIX+pin+'/'
    stem='met23-p1-sphere19-'+pin[:10]+'-r1'
    print('S19_PLAN',pin,PACKAGE,flush=True)
    out=connect(output=True)
    if os.environ['MODE']=='prepare':
        check(not ls(out,PREFIX))
        api=KaggleApi();api.authenticate()
        idle(api)
        check(not api.quota_view().gpu_quota.is_pay_to_scale_enabled)
        check(not any(k.ref.startswith('mathewzhou/met23-p1-sphere19-') for k in api.kernels_list(mine=True,search='met23-p1-sphere19')))
        save(out,base+'plan',plan)
        check(get(out,base+'plan',pin)==plan and ls(out,base)=={'plan'})
        launch(api,connect(),out,base,pin,1,stem,{},8400)
        return
    check(os.environ['MODE']=='collect' and get(out,base+'plan',pin)==plan)
    claim=json.loads(read(out,base+'claim-1',2048))
    check(claim['plan']==pin and claim['code']==os.environ['NOVO_SOURCE_SHA'] and claim['seconds']==8400)
    session=json.loads(read(out,base+'session',2048))
    check(session['plan']==pin and session['devices']==2 and session['lease']==claim['grant'])
    print('S19_CLAIM',claim['run'],claim['grant'],flush=True)
    done=verify(out,base,pin,ls(out,base))
    if 'final' in done:print('S19_COMPLETE',pin,done['final']['sha'],flush=True)
    else:print('S19_PARTIAL',len(done),flush=True)

if __name__=='__main__':
    try:start()
    except Exception as exc:
        print('S19_STOP',type(exc).__name__,[f.lineno for f in traceback.extract_tb(exc.__traceback__) if f.filename==__file__])
        raise RuntimeError('Private inference stopped') from None
