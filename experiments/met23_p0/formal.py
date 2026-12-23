"""Formal MET23 Scratch HGB only. Five patient folds, one immutable private CPU submission."""
import io,json,os,re,time,zipfile,tarfile,math
from concurrent.futures import ThreadPoolExecutor
from .native import check,read,sha,IMAGE,CFG,quota
from .inputs import REG,ARCH,VIS,RAW,MAPS,MP
SLUG='met23-p1-hgb'
CLAIM='private-bench/met23-p1-hgb/d08/claim.json'
ORIG='1605478167e9eb0c02bedcc5368072d9cc96be73e0d55c572e2e654eb978198d'
SCR='ce841a74e79c980861b2325c9e2073237c55ef95f9fbfb547611148436bd402c'
SPLIT='06706a298a8239f823ccfbed24280d765a37d1f53d602a5afad6ee478138f76e'

def issue(pair):
    c,b=pair
    def get(key,h,limit=6000000):
        data=read(pair,key,limit)
        check(sha(data)==h)
        return data
    def grant(key,h):
        obj=c.head_object(Bucket=b,Key=key)
        digest=h or obj['Metadata']['sha256']
        check(re.fullmatch('[0-9a-f]{64}',digest))
        return dict(sha=digest,size=obj['ContentLength'],url=c.generate_presigned_url(
            'get_object',Params=dict(Bucket=b,Key=key),ExpiresIn=14400))
    reg=json.loads(get(ARCH+'manifests/'+REG+'.json',REG))
    check(reg['bucket']==b)
    keys={}
    for role,h in [('scratch',SCR),('original',ORIG)]:
        key=ARCH+'private/'+role+'/'+h
        check(any(a['role']==role and a['key']==key and a['sha256']==h for a in reg['assets']))
        keys[role]=key
    with zipfile.ZipFile(io.BytesIO(get(keys['original'],ORIG,128000000))) as z:
        raw=z.read('P0_splits/splits_final.json')
        check(sha(raw)==SPLIT)
        ids=set(json.loads(raw)[0]['val'])
        check(len(ids)==140 and ids==set(z.read('P0_splits/holdout_f0_exams.txt').decode('utf-8-sig').split()))
    vk=RAW+'manifests/'+VIS+'/visits.jsonl'
    rows=[v for v in map(json.loads,get(vk,VIS).splitlines()) if v['exam_id'] in ids]
    check(len(rows)==len(ids)==len({v['exam_id'] for v in rows}) and len({v['patient_id'] for v in rows})==42)
    files={'scratch':grant(keys['scratch'],SCR),'original':grant(keys['original'],ORIG),
           'visits':grant(vk,VIS),'maps':grant(MAPS+MP,MP)}
    def one(v):
        s=v['segmentation']
        check(re.fullmatch(r'[A-Za-z0-9_./-]+\.nii\.gz',s) and '..' not in s and not s.startswith('/'))
        return sha(s.encode()),grant(RAW+'raw/'+s,None)
    with ThreadPoolExecutor(8) as pool:files.update(pool.map(one,rows))
    check(len(files)==144)
    # The protocol requires an aligned T1c for the known missing-unit masks.
    import ast
    from pathlib import Path
    source=Path('research/geometry.py').read_bytes()
    check(sha(source)=='8d27e2642f38abe6c71e56fd189e4fc4dc6ebdcb36aa12e0c7bf0e0229d5a727')
    special,=[ast.literal_eval(n.value) for n in ast.parse(source).body if isinstance(n,ast.Assign)
              and getattr(n.targets[0],'id','')=='UNKNOWN_UNIT_MASKS']
    for v in rows:
        if v['exam_id'] in special:
            name,g=one(dict(segmentation=v['modalities']['t1c']))
            check(name not in files)
            files[name]=g
    return files

def collect(body,plan):
    files={}
    with tarfile.open(fileobj=io.BytesIO(body),mode='r:') as tar:
        for m in tar:
            if m.isdir() and m.name=='result':continue
            check(m.isfile() and re.fullmatch(r'result/[a-zA-Z0-9_.-]+',m.name) and m.name[7:] not in files)
            files[m.name[7:]]=tar.extractfile(m).read()
    check(json.loads(files.pop('hash.json'))=={k:sha(v) for k,v in files.items()})
    d=json.loads(files['summary.json'])
    check(d['source']==plan['source'] and d['formal'] is True and d['folds']==5 and
          d['patients']==42 and d['scans']==140 and d['candidates']==12207 and d['restored']==5)
    for i in range(5):
        check(len(files[f'model-{i}.pkl'])>1000 and len(files[f'oof-{i}.json'])>1000)
    for lim in ('1','2','4'):
        a=d['metrics'][lim]
        check(a['total']['all']==1606 and a['total']['micro']==489 and a['scans']==140)
        nums=[a['tp'],a['matched'].get('micro',0),a['fp_scan'],a['recall']['micro'],a['recall']['large'],
              a['macro']['micro']['mean'],a['merged'],a['n']]
        check(all(type(x) in (int,float) and math.isfinite(x) and 0<=x<=12207 for x in nums))
        print('MET23_FORMAL_HGB',lim,json.dumps(nums),flush=True)

def main():
    e=os.environ
    check(e['GITHUB_REPOSITORY']=='Strange-Noah/BrainSeg-Longitudinal' and e['GITHUB_ACTOR']=='Strange-Noah'
          and e['GITHUB_REF']=='refs/heads/main' and e['GITHUB_EVENT_NAME']=='workflow_dispatch'
          and e['MODE'] in ('formal','collect') and e['FORMAL_TRAINING_AUTHORIZED']=='true'
          and e['FREE_RESOURCE_AUTHORIZED']=='true' and int(e['APPROVED_GPU_BUDGET_SECONDS'])==0)
    from . import dispatch
    from cloud.storage import connect
    from kaggle.api.kaggle_api_extended import KaggleApi, ApiGetKernelRequest
    src=connect();out=connect(output=True)
    pin=e['MET23_HGB_SHA256']
    check(re.fullmatch('[0-9a-f]{64}',pin))
    prefix='private-bench/'+SLUG+'/'+pin+'/'
    raw=read(src,prefix+'plan.json',8192)
    d=json.loads(raw)
    check(sha(raw)==pin and d['controller']==e['NOVO_SOURCE_SHA'] and d['config']==CFG and
          d['role']==SLUG and d['formal'] is True and d['folds']==5 and d['seconds']==2700 and
          d['attempt']==1 and re.fullmatch('[0-9a-f]{40}',d['source']) and re.fullmatch('[a-f0-9]{64}',d['bundle']))
    blob=read(src,'private-bench/bundles/'+d['bundle']+'.tar',16000000)
    check(sha(blob)==d['bundle'])
    with tarfile.open(fileobj=io.BytesIO(blob),mode='r:') as t:
        members={}
        for m in t:
            check(m.isfile() and not m.name.startswith('/') and '..' not in m.name.split('/') and m.name not in members)
            members[m.name]=sha(t.extractfile(m).read())
        spec=json.load(t.extractfile('runtime.json'));members.pop('runtime.json')
        check(spec['files']==members and spec['role']=='hgb' and spec['phase']=='P1' and spec['source']==d['source']
              and members['common/config.json']==CFG and spec['image']=='sha256:'+IMAGE['cpu'] and 'formal_hgb.py' in members)
    api=KaggleApi();api.authenticate()
    slug='mathewzhou/'+SLUG+'-d08-'+pin[:10]+'-bench'
    try:claim=json.loads(read(out,CLAIM,2048))
    except out[0].exceptions.NoSuchKey:
        check(e['MODE']=='formal')
        check(not api.quota_view().gpu_quota.is_pay_to_scale_enabled)
        files=issue(src)
        print('MET23_FORMAL_INPUTS',len(files),flush=True)
        dispatch.publish(e,api,src,out,'hgb',pin,d,files)
        claim=json.loads(read(out,CLAIM,2048))
    check(claim['plan']==pin)
    last=None
    deadline=time.monotonic()+5100
    while time.monotonic()<deadline:
        state=api.kernels_status(slug).status.name.upper()
        if state!=last:
            print('MET23_FORMAL_STATE',state,flush=True)
            last=state
        if state in ('COMPLETE','ERROR'):break
        check(state in ('PENDING','QUEUED','RUNNING'))
        time.sleep(15)
    else:raise TimeoutError()
    req=ApiGetKernelRequest();req.user_name,req.kernel_slug=slug.split('/')
    with api.build_kaggle_client() as k:info=k.kernels.kernels_api_client.get_kernel(req).to_dict()['metadata']
    check(info['ref']==slug and info['currentVersionNumber']==1 and info['isPrivate'] is True
          and info['dockerImage'].endswith('@sha256:'+IMAGE['cpu']))
    print('MET23_FORMAL_ID',int(info['id']),1,flush=True)
    logs=api.kernels_logs(slug+'/1')
    if state=='ERROR':
        for v in re.findall(r'MET23_NATIVE (?:detail [a-zA-Z_-]{1,20}|location [0-9.]{5,12})',logs):print(v,flush=True)
        raise RuntimeError()
    key=prefix+'result.tar'
    proof=json.loads(read(out,key+'.receipt',2048))
    body=read(out,key,300000000)
    check(proof['plan']==pin and proof['sha256']==sha(body) and 'P1 output '+sha(body) in logs)
    collect(body,d)
    print('MET23_FORMAL_ACCEPTED',sha(body),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        import traceback
        frames=traceback.extract_tb(exc.__traceback__)
        print('stage',[x.lineno for x in frames if x.filename==__file__],flush=True)
        raise RuntimeError('Formal CPU entry stopped: '+type(exc).__name__) from None
