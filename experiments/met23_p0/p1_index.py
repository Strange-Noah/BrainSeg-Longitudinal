"""D08 production input index. No model updates, grants or patient identifiers in logs."""
import csv, io, json, os, re, tempfile, traceback, zipfile, zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import nibabel as nib
import requests
from cloud.storage import connect
from .formal import check, read, sha, ORIG, SPLIT
from .inputs import REG, ARCH, ARCHIVE, VIS, RAW, HR

ROOT = 'private-bench/met23-p1-index/'
QC = '156a7f13f26370d4a3bc3e738bf0639c3416e156ab7669049a47f138cc7cb009'
TEAM = '590671bf96dd35032ad5488b6e63dbc3e6e8bf93'
WEIGHTS = {'resenc_m':'bd8a7beed9a90ed4f71f592584f7c9a30ce7961ce2b8ef018420e8545b2bf4c4',
           'long':'75c8dca80ddd94438d98041a853e61b2b8b28c99fd3d4eaf24b2af6effa46068', 'hrnet':HR}


def get(src, key, digest, limit=6000000):
    b = read(src, key, limit)
    check(sha(b) == digest)
    return b


def error(exc):
    return [type(exc).__name__, [f.lineno for f in traceback.extract_tb(exc.__traceback__) if f.filename == __file__]]


def metadata(src, key, role):
    import torch
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'weight'
        src[0].download_file(src[1], key, str(path))
        import hashlib
        with path.open('rb') as f:
            check(hashlib.file_digest(f,'sha256').hexdigest() == WEIGHTS[role])
        types = [np.dtype, type(np.dtype('float64')), type(np.dtype('float32')), type(np.dtype('int64')),
                 np._core.multiarray.scalar, (np._core.multiarray.scalar, 'numpy.core.multiarray.scalar'),
                 np.ndarray, (np._core.multiarray._reconstruct,'numpy.core.multiarray._reconstruct')]
        with torch.serialization.safe_globals(types):
            ck = torch.load(path, weights_only=True, map_location='cpu')
        state = ck.get('network_weights', ck.get('state_dict', ck))
        tensors = {k:v for k,v in state.items() if torch.is_tensor(v)}
        check(len(tensors)>0 and all(torch.isfinite(t).all() for t in tensors.values() if t.is_floating_point()))
        init = ck.get('init_args', {})
        info = dict(tensors=len(tensors), encoder=sum(k.startswith('encoder.') for k in tensors),
                    aliases=sum(k.startswith('decoder.encoder.') for k in tensors),
                    fusion=sum(k.startswith('fuse.') for k in tensors),
                    is_long=ck.get('trainer_name')=='nnUNetTrainer_Long',
                    has_roster=any(k in ck for k in ['records','train_patients','patient_ids','train_ids']))
        for k in ['epoch','current_epoch','exclude_fold','num_classes','fold']:
            v=ck.get(k,init.get(k))
            if isinstance(v,int) and -1<=v<=10000:
                info[k]=v
        if 'classes' in ck:
            info['classes']=len(ck['classes'])
        for k,v in tensors.items():
            if k.startswith('decoder.encoder.'):
                check(k[8:] in tensors and torch.equal(v,tensors[k[8:]]))
        return info


def main():
    e = os.environ
    check(e['GITHUB_REPOSITORY']=='Strange-Noah/BrainSeg-Longitudinal' and e['GITHUB_ACTOR']=='Strange-Noah'
          and e['GITHUB_REF']=='refs/heads/main' and e['GITHUB_EVENT_NAME']=='workflow_dispatch'
          and e['MODE']=='prepare' and e['APPROVED_GPU_BUDGET_SECONDS']=='0'
          and e['FORMAL_TRAINING_AUTHORIZED']=='true' and e['FREE_RESOURCE_AUTHORIZED']=='true')
    src=connect()
    out=connect(output=True)
    c,b=src
    registry=json.loads(get(src, ARCH+'manifests/'+REG+'.json', REG))
    keys={a['role']:a['key'] for a in registry['assets']}
    check(keys['original']==ARCH+'private/original/'+ORIG)
    raw=get(src,keys['original'],ORIG,128000000)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        part=z.read('P0_splits/splits_final.json')
        check(sha(part)==SPLIT)
        f=json.loads(part)[0]
        prior=json.loads(z.read('P0_splits/prior_map.json'))
        check(set(f['val'])==set(z.read('P0_splits/holdout_f0_exams.txt').decode('utf-8-sig').split()))
    vk=RAW+'manifests/'+VIS+'/visits.jsonl'
    v=get(src,vk,VIS)
    team=requests.get('https://raw.githubusercontent.com/Strange-Noah/BrainSeg-Longitudinal/'+TEAM+'/protocol/v1/patients.csv',timeout=60).content
    check(sha(team)=='57f5af55141e16ecb0b85fdda63cc355175d9b35271126784eb22766698b36f0')
    train={p['patient_id'] for p in csv.DictReader(team.decode('utf-8-sig').splitlines()) if p['partition']=='train'}
    by={j['exam_id']:j for j in map(json.loads,v.splitlines()) if j['patient_id'] in train}
    tr,te=map(set,(f['train'],f['val']))
    check(len(tr)==606 and len(te)==140 and tr|te==set(by) and not tr&te)
    pats=lambda exams:{by[x]['patient_id'] for x in exams}
    fit,f0=pats(tr),pats(te)
    check(len(fit)==168 and len(f0)==42 and len(train)==210 and fit|f0==train)
    q=json.loads(get(src,ROOT+QC+'.json',QC))
    dropped={p for p in train if sha('\n'.join(sorted(train-{p})).encode())==q['train_after_qc']}
    print('P1_COHORT',len(fit),len(f0),len(dropped),len(dropped&fit),flush=True)
    people=sorted(fit-dropped)
    np.random.default_rng(2026).shuffle(people)
    groups=dict(long=sorted(fit),f0=sorted(f0),qc=sorted(dropped),
                res_fit=people[10:],res_monitor=people[:10])
    check(not set(people)&f0)
    hist={}
    for p in train:
        xs=sorted([x for x in by if by[x]['patient_id']==p],key=lambda x:by[x]['visit_order'])
        for j,x in enumerate(xs):
            check(by[x]['visit_order']==j+1)
            hist[x]=xs[j-1] if j else None
    print('P1_PRIOR',len(hist),sum(p is not None for p in hist.values()),
          sum(hist[x]!=prior.get(x) for x in hist),flush=True)
    def image(x):
        path=by[x]['modalities']['t1c']
        check(re.fullmatch(r'[A-Za-z0-9_./-]+\.nii\.gz',path) and '..' not in path and not path.startswith('/'))
        r=c.get_object(Bucket=b,Key=RAW+'raw/'+path,Range='bytes=0-8191')
        h=nib.Nifti1Header(zlib.decompressobj(31).decompress(r['Body'].read(),348),check=False)
        aff=h.get_best_affine()
        check(len(h.get_data_shape())==3 and np.isfinite(aff).all() and abs(np.linalg.det(aff[:3,:3]))>1e-10)
        return dict(shape=list(map(int,h.get_data_shape())),aff=aff.tolist(),sha=r['Metadata']['sha256'])
    with ThreadPoolExecutor(10) as pool:
        grids=dict(zip(sorted(by),pool.map(image,sorted(by))))
    def same(x,y):
        a,b=grids[x],grids[y]
        return a['shape']==b['shape'] and np.allclose(a['aff'],b['aff'],atol=1e-3,rtol=0)
    cross=[x for x,y in hist.items() if y and not same(x,y)]
    print('P1_GRID',len(grids),len(cross),len(set(cross)&tr),flush=True)
    reports={}
    for role in WEIGHTS:
        try:
            if role=='hrnet':
                key,=[o['Key'] for pg in c.get_paginator('list_objects_v2').paginate(Bucket=b,Prefix=ARCHIVE)
                      for o in pg.get('Contents',[]) if o['Key'].endswith('anatomy_pretrain_epoch15.pth') and o['Size']==119338061]
            else:
                key=ARCH+'private/'+role+'/'+WEIGHTS[role]
                check(key==keys[role])
            reports[role]=metadata(src,key,role)
        except Exception as exc:
            reports[role]=dict(error=error(exc))
        print('P1_METADATA',role,json.dumps(reports[role]),flush=True)
    manifest=dict(code=e['NOVO_SOURCE_SHA'],run='met23-p0-20261223T193006-031c45',split=SPLIT,visits=VIS,
                  registry=REG,groups=groups,group_source='reconstructed from frozen split and logged QC, seed 2026',
                  train=sorted(tr),test=sorted(te),history=hist,grid=grids,off_grid=cross,
                  prior_differences=[x for x in sorted(hist) if hist[x]!=prior.get(x)],
                  weights=WEIGHTS,reports=reports,qc_source=QC)
    data=json.dumps(manifest,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    h=sha(data)
    key=ROOT+h+'.json'
    try:
        out[0].put_object(Bucket=out[1],Key=key,Body=data,IfNoneMatch='*',Metadata={'sha256':h})
    except Exception as exc:
        if getattr(exc,'response',{}).get('ResponseMetadata',{}).get('HTTPStatusCode')!=412:
            raise
    check(json.loads(get(connect(output=True),key,h))==manifest)
    print('P1_INDEX_ACCEPTED',h,len(data),flush=True)


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        print('P1_INDEX_ERROR',error(exc),flush=True)
        raise RuntimeError('Index preparation stopped') from None
