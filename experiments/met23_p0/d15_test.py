"""Private fit-only dual GPU validation. No formal dispatch or checkpoint export."""
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
import traceback
import zipfile

from .dispatch import cli, require as check
from cloud.storage import connect

PINNED = {'arms': {'B2': 64, 'BR': 64, 'S0': 48, 'S1': 48}, 'bundle': 'ef0ac6bfc939ad316657d412223f81dd4b079498acec1dda6cf0c4a2b8c7648f', 'bytes': 5744640, 'members': 622, 'science': '561bbde8751e89682b5b2c85485509be23e68ef0'}
IMAGE = 'fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def authorize(e):
    check(e['GITHUB_ACTOR'] == 'Strange-Noah' and e['GITHUB_REF'] == 'refs/heads/main')
    check(e['GITHUB_EVENT_NAME'] == 'workflow_dispatch')
    check(e['GITHUB_REPOSITORY'] == e['NOVO_REPOSITORY'] == 'Strange-Noah/BrainSeg-Longitudinal')
    check(e['NOVO_APPROVED_WORKSTREAM_REF'] == 'origin/model/longitudinal-tracking')
    check(re.fullmatch('[a-f0-9]{40}', e['NOVO_SOURCE_SHA']))
    check(e['ENTRYPOINT'] == 'experiments.met23_p0.d15_test')
    check(e['MODE'] in ('validate', 'benchmark', 'collect') and not e['KERNEL'] and not e['DATASET'])
    check(e['FREE_RESOURCE_AUTHORIZED']=='true' and e['FORMAL_TRAINING_AUTHORIZED']=='false')
    check(int(e['APPROVED_GPU_BUDGET_SECONDS']) == 1200 and int(e['GPU_SESSION_SECONDS']) == 1200)
    return dict(PINNED, controller=e['NOVO_SOURCE_SHA'], formal=False, mode='pilot_dual',
                seconds=1200, image=IMAGE)


def get(pair, key, limit=64000):
    result = pair[0].get_object(Bucket=pair[1], Key=key)
    check(0 < result['ContentLength'] <= limit)
    data = result['Body'].read()
    check(len(data) == result['ContentLength'])
    return data


def once(pair, key, data):
    pair[0].put_object(Bucket=pair[1], Key=key, Body=data, IfNoneMatch='*',
                       Metadata={'sha256':sha(data)})
    check(data == get(pair, key))


def grant(pair, key, write=False):
    params = dict(Bucket=pair[1], Key=key)
    if write:
        params['IfNoneMatch'] = '*'
    return pair[0].generate_presigned_url('put_object' if write else 'get_object',
                                         Params=params, ExpiresIn=7200)



INDEX='11584eb5607de2369ed9bcd49900283b2730e8d1876ce95382faa335c77c6a1a'
TARGET='c2f3f0e0dc6a2293bb50168507803da0417addc426494e12bc3c4034f1782a5e'
FINAL='4d66fd81f54078c0d0a154cd0a5ecc61a0f71b1df9b9f77e8ebd6ad03f263e93'
"""D15. Only two A fit exams and two B inner-fit exams. No holdout images."""
def resolve(src, out, signed):
    import io
    import numpy as np
    from .inputs import ARCH, VIS, RAW, MAPS, MP
    from .formal import SCR
    from .p1_index import ROOT, WEIGHTS

    def checked(pair, key, h, limit=6000000):
        v = get(pair, key, limit)
        check(sha(v) == h)
        return v
    idx = json.loads(checked(out, ROOT+INDEX+'.json', INDEX))
    check(not idx['off_grid'] and not idx['prior_differences'] and idx['visits'] == VIS)
    targets = json.loads(checked(out, 'private-bench/met23-p1-d11/'+TARGET+'/final', FINAL))
    fit, dev = idx['train'], idx['test']
    check(len(fit)==606 and len(dev)==140 and not set(fit)&set(dev))
    all_ids = set(fit+dev)
    rows = {x['exam_id']: x for x in map(json.loads, checked(src, RAW+'manifests/'+VIS+'/visits.jsonl', VIS).splitlines())
            if x['exam_id'] in all_ids}
    patient = lambda e: rows[e]['patient_id']
    train_pat = set(map(patient,fit))
    hold = set(map(patient,dev))
    check(len(train_pat)==168 and len(hold)==42 and not train_pat&hold)
    check([r[0] for r in targets['cases']]==fit and sum(r[2] for r in targets['cases'])==8133)
    history = idx['history']
    check(all(patient(e)==p and targets['history'][e]==history[e] for e,p,n in targets['cases']))
    folds = {p:i%5 for i,p in enumerate(np.random.default_rng(20261223).permutation(sorted(hold)))}
    rank = lambda e:sha(('D15|'+e).encode())
    eligible = [e for e,p,n in targets['cases'] if 4<=n<=20]
    a = []
    for prior in (False, True):
        a.append(min((e for e in eligible if bool(history[e])==prior and patient(e) not in set(map(patient,a))),key=rank))
    table = checked(src,ARCH+'private/scratch/'+SCR,SCR)
    b = []
    with zipfile.ZipFile(io.BytesIO(table)) as z:
        for prior in (False, True):
            for e in sorted(dev,key=rank):
                if folds[patient(e)]<2 or bool(history[e])!=prior or patient(e) in set(map(patient,b)):
                    continue
                data = z.read('P2_candidate_tables/oof_longdap_scratch/'+e+'.npz')
                with np.load(io.BytesIO(data),allow_pickle=False) as f:
                    check(str(f['exam'])==e and str(f['patient'])==patient(e) and int(f['fold'])==0)
                    hits = json.loads(str(f['hits']))
                    if sum(len(v)==1 for v in hits)>=5 and sum(not v for v in hits)>=8:
                        b.append(e)
                        break
    check(len(b)==2 and all(folds[patient(e)]>=2 for e in b))
    objects = {}
    def add(name, key, pin=None):
        head = src[0].head_object(Bucket=src[1], Key=key)
        digest = pin or head['Metadata']['sha256']
        check(re.fullmatch('[0-9a-f]{64}',digest) and head['ContentLength']>0)
        rec = dict(sha=digest, size=head['ContentLength'])
        if signed:
            rec['url'] = grant(src,key)
        objects[name]=rec
    for w in ['long','resenc_m']:
        check(idx['weights'][w]==WEIGHTS[w])
        add(w,ARCH+'private/'+w+'/'+WEIGHTS[w],WEIGHTS[w])
    add('scratch',ARCH+'private/scratch/'+SCR,SCR)
    add('maps',MAPS+MP,MP)
    cases = {}
    for e in a+b:
        prev = history[e]
        v = rows[e]
        check((prev is None)==(v['visit_order']==1))
        if prev:
            check(patient(prev)==patient(e) and rows[prev]['visit_order']+1==v['visit_order'])
        cases[e] = dict(patient_id=patient(e),prev=prev,grid=idx['grid'][e],
                        n=dict((x,n) for x,p,n in targets['cases']).get(e),fold=folds.get(patient(e)))
        for k,exam in [('now',e),('prev',prev if e in a else None)]:
            if not exam:continue
            for mod in ['t1n','t1c','t2','t2f']+(['seg'] if k=='now' else []):
                rel=rows[exam]['segmentation'] if mod=='seg' else rows[exam]['modalities'][mod]
                check(re.fullmatch(r'[a-zA-Z0-9_./-]+\.nii\.gz',rel) and '..' not in rel and not rel.startswith('/'))
                name=sha(rel.encode())
                cases[e][k+'_'+mod]=name
                if name not in objects:add(name,RAW+'raw/'+rel)
    return dict(a=a,b=b,cases=cases,objects=objects)

def inventory(x):
    return sha(encode(dict(x,objects={k:dict(sha=v['sha'],size=v['size']) for k,v in x['objects'].items()})))


def quota(api):
    q=api.quota_view().gpu_quota
    left=(q.total_time_allowed-q.time_used-q.time_reserved).total_seconds()
    check(not q.is_pay_to_scale_enabled and left>=10800+1200+180)
    print('D15_FREE',int(left),flush=True)


def verify(record, plan, claim, logs):
    rec=json.loads(record)
    check(rec['plan']==plan and rec['lease']==claim['lease'] and rec['inventory']==claim['inventory'])
    check('D15_SAVED %s %d' % (sha(record),len(record)) in logs)
    check('D15_DEVICE T4 2' in logs)
    r=rec['result']
    check(r['cuda']==2)
    for arm in ('S0','S1','BR','B2'):
        x=r[arm]
        check(x['steps']==(48 if arm.startswith('S') else 64) and x['seconds']>0 and x['peak_mib']>0)
        check('T4' in x['device'])
        if arm.startswith('S'):
            check(x['targets']>0 and x['restored'] and x['batch_sha']==r['prep_A']['batch_sha'])
        else:
            check(x['frozen_ok'] and x['restored_at']==32 and x['sample_sha256']==r['prep_B']['sample_sha256'])
    check(r['BR']['initial_head_sha256']==r['B2']['initial_head_sha256'] and r['B2']['encoded']==16)
    check(r['usage_S0']['overlap_s']>0 and r['usage_S0']['all']['n']>0)
    check(r['usage_BR']['overlap_s']>0)
    return r


def ready(api, stem):
    quota(api)
    check(not any(k.ref.startswith('mathewzhou/'+stem+'-') for k in api.kernels_list(mine=True, search=stem)))
    check(not any(d.ref.startswith('mathewzhou/'+stem+'-') for d in api.dataset_list(mine=True, search=stem)))
    for k in api.kernels_list(mine=True, sort_by='dateRun', page_size=30):
        if k.ref.startswith('mathewzhou/'):
            check(api.kernels_status(k.ref).status.name in ('COMPLETE', 'ERROR', 'CANCELLED'))


def publish(api, src, out, base, bundle, plan, stem, pin, selection, ident):
    dataset = 'mathewzhou/'+stem+'-inputs'
    kernel = 'mathewzhou/'+stem+'-batch'
    result = base+'result.json'
    expires = int(time.time()) + 7200
    lease = encode(dict(plan=plan, selection=selection, inventory=ident, expires=expires, get=grant(src, bundle),
                        put=grant(out, result, True), confirm=grant(out, result)))
    digest = sha(lease)
    once(out, base+'claim.json', encode(dict(plan=plan, lease=digest, inventory=ident, expires=expires,
                                             run=os.environ['GITHUB_RUN_ID'])))
    with tempfile.TemporaryDirectory() as wd:
        root = Path(wd)
        data = root/'input'
        data.mkdir()
        (data/'lease.json').write_bytes(lease)
        (data/'dataset-metadata.json').write_bytes(encode(dict(id=dataset, isPrivate=True,
            title=stem.replace('-', ' ')+' inputs', licenses=[dict(name='other')])))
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
                api.dataset_download_files(dataset, path=wd, force=True, quiet=True)
                with zipfile.ZipFile(next(root.glob('*.zip'))) as archive:
                    check(archive.namelist() == ['lease.json'] and archive.read('lease.json') == lease)
                break
            except Exception:
                time.sleep(5)
        else:
            raise RuntimeError('input readback')
        folder = root/'job'
        folder.mkdir()
        prefix = 'EXPECTED='+repr(digest)+'\nPLAN='+repr(plan)+'\n'
        script = prefix + '\n'.join(Path(__file__).with_name(f).read_text()
                                     for f in ('device.py','d15_worker.py'))
        (folder/'main.py').write_text(script)
        (folder/'kernel-metadata.json').write_bytes(encode(dict(id=kernel, is_private=True,
            title=stem.replace('-', ' ')+' batch', code_file='main.py', language='python',
            kernel_type='script', enable_gpu=True, enable_internet=True,
            dataset_sources=[dataset], competition_sources=[], kernel_sources=[])))
        quota(api)
        message = cli('kernels','push','-p',str(folder),'-t',str(plan['seconds']),'--accelerator','NvidiaTeslaT4')
        check(re.search(r'version\s+1\b',message,re.I))
        print('D15_SUBMITTED',pin,1,int(items[0].id),digest,flush=True)


def run():
    plan = authorize(os.environ)
    mode = os.environ['MODE']
    pin = sha(encode(plan))
    stem = 'met23-d15-'+pin[:12]
    base = 'private-bench/met23-d15/'+pin+'/'
    src, out = connect(), connect(output=True)
    bundle = 'private-bench/bundles/'+plan['bundle']+'.tar'
    check(sha(get(src,bundle,16000000)) == plan['bundle'])
    print('D15_PLAN',pin,plan['bundle'],plan['members'],flush=True)
    from kaggle import api
    if mode != 'collect':
        check(out[0].list_objects_v2(Bucket=out[1],Prefix=base,MaxKeys=1)['KeyCount'] == 0)
        ready(api,stem)
        selection = resolve(src,out,mode=='benchmark')
        ident = inventory(selection)
        print('D15_INVENTORY',ident,len(selection['objects']),flush=True)
        if mode == 'validate':
            print('D15_VALIDATED',pin,flush=True)
            return
        publish(api,src,out,base,bundle,plan,stem,pin,selection,ident)
        return
    from kaggle.api.kaggle_api_extended import ApiGetKernelRequest
    claim = json.loads(get(out,base+'claim.json'))
    check(claim['plan'] == plan)
    kernel = 'mathewzhou/'+stem+'-batch'
    req = ApiGetKernelRequest()
    req.user_name, req.kernel_slug = kernel.split('/')
    with api.build_kaggle_client() as client:
        m = client.kernels.kernels_api_client.get_kernel(req).to_dict()['metadata']
    check(m['ref'] == kernel and m['isPrivate'] and m['currentVersionNumber'] == 1)
    check(m.get('enableGpu') and m['dockerImage'].endswith('@sha256:'+IMAGE))
    state = api.kernels_status(kernel).status.name
    print('D15_STATE',int(m['id']),1,state,flush=True)
    check(state == 'COMPLETE')
    record = get(out,base+'result.json')
    report = verify(record,plan,claim,api.kernels_logs(kernel+'/1'))
    check(get(out,base+'result.json') == record)
    print('D15_VERIFIED',sha(record),len(record),report['cuda'],claim['inventory'],flush=True)
    print('D15_ACCEPTED',pin,sha(record),flush=True)


if __name__ == '__main__':
    try:
        run()
    except Exception as exc:
        print('D15_STOP',type(exc).__name__,
              [f.lineno for f in traceback.extract_tb(exc.__traceback__) if f.filename == __file__])
        raise RuntimeError('Private pilot stopped') from None
