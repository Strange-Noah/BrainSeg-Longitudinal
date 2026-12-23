"""Review candidate. Control-plane inspect() is stdlib-only. Only the isolated GPU calls recover()."""
import hashlib,io,json,math,re,tarfile
from pathlib import Path

def check(x):
    if not x:raise ValueError('restore integrity')

def sha(b):return hashlib.sha256(b).hexdigest()

def inspect(body,receipt,pin,source,image,role):
    check(role in ('cpu','gpu') and re.fullmatch('[0-9a-f]{64}',pin) and re.fullmatch('[0-9a-f]{40}',source))
    check(receipt['plan']==pin and sha(body)==receipt['sha256'])
    files={}
    with tarfile.open(fileobj=io.BytesIO(body),mode='r:') as tar:
        for m in tar:
            if m.isdir() and m.name=='result':continue
            check(m.isfile() and re.fullmatch('result/[A-Za-z0-9_][A-Za-z0-9_.-]+',m.name)
                  and m.name[7:] not in files and m.size<900_000_000)
            files[m.name[7:]]=tar.extractfile(m).read()
    check(json.loads(files.pop('hash.json'))=={k:sha(v) for k,v in files.items()})
    env=json.loads(files['environment.json'])
    check(env['source']==source and env['image']==image and env['synthetic'] is False
          and env['code']['common/config.json']=='8b769084635fd4b6f1899546d1395cf1dec6d30c25080a02988e0f0fe1fb5e6d')
    r=json.loads(files['native.json'])
    check(r['identity'] is True and r['geometry'] is True and r['weights']==dict(HRNet=True,ResEncM=True,Long=True))
    check(r['replay']==[2248,8139,12207] and r['selection_sha']=='d62563af0aedc2e5be138e2f5c3a9001b5cc7184b1c21ca082b5d15411211a2c')
    check(r['A']==r['B']==8 and (env['device']=='CPU')==(role=='cpu'))
    out={k:r[k] for k in ('scope_s','weight_s','bank_s','rss_mib','A_missing_history','B_samples')}
    out['transfer']={k:r['transfer'][k] for k in ('objects','seconds','bytes')}
    if role=='cpu':
        check(r['common']==8 and r['scope_recovered'] is True and r['candidates']==1029)
        out['crops_per_view']=r['crops_per_view']
        out['times']={}
        for name in ('load','preprocess','decode','match','crop_hr','crop_3d','maps'):
            a=r['timings'][name]
            check(len(a)==4 and all(0<x<86400 for x in a))
            lo,mid,hi=sorted(a[1:])
            out['times'][name]=[a[0],mid,.1*mid+.9*hi]
        if 'hgb_fit_subset' in r:
            d=r['hgb_fit_subset']
            out['hgb']={k:d[k] for k in ('n','fit','predict')}
        return out,{}
    check(r['encoder_unchanged'] is True and r['recovery'] is True)
    p=json.loads(files['native_proof.json'])
    check(p['cursor']==2 and p['sha256']==sha(files['native_probe.pt'])==r['continuation']['state_sha256'])
    check(len(p['expected'])==7 and all(math.isfinite(v) for v in p['expected']))
    rows=list(map(json.loads,files['gpu.jsonl'].splitlines()))
    out['timing']={}
    for arm in ('A0','A1','A2','HRNet:I0','HRNet:I2','ResEncM:I0','ResEncM:I2'):
        rr=[row for row in rows if row['arm']==arm]
        for train in (True,False):
            group=[x for x in rr if x.get('train') is train and 'step' in x][-35:]
            check([x['step'] for x in group]==list(range(35)))
            hot=group[5:]
            check(all(x['valid'] is True and x['warmup'] is False and 0<x['seconds']<2700 for x in hot))
            out['timing'][arm+('/train' if train else '/infer')]={
                'seconds':[x['seconds'] for x in hot],'load':[x['load_seconds'] for x in hot],
                'peak':max(x['peak_bytes'] for x in hot),'wall':hot[-1]['wall_seconds'],
                'mb':hot[-1]['mb'],'oom':sum(x.get('error')=='OOM' for x in rr)}
        if arm.startswith('A'):
            times=[x['sliding_seconds'] for x in rr if 'sliding_seconds' in x]
            check(times and 0<times[-1]<2700)
            out[arm+'/slide']=times[-1]
        if arm.endswith(':I2'):
            cache=[x['cache_forward_only'] for x in rr if 'cache_forward_only' in x][-1]
            check(cache['exact'] is True)
            out[arm+'/cache']=[cache['timing'][k]['seconds'] for k in ('shared','I2_forward')]
    return out,{k:files[k] for k in ('native_proof.json','native_probe.pt')}

def recover(body,receipt,pin,source,image,work):
    # No controller credentials, no dataset mounts or original outputs. Run in a clean reviewed GPU package.
    out,files=inspect(body,receipt,pin,source,image,'gpu')
    from bench.continuation import probe
    root=Path(work)
    root.mkdir(exist_ok=False)
    for k,data in files.items():
        with (root/k).open('xb') as f:f.write(data)
    result=probe(root)
    check(result['cursor']==2 and result['rng_exact'] and result['loss_abs']<=1e-5 and result['output_max_abs']<=1e-5)
    return dict(result,archive=receipt['sha256'],plan=pin)

if __name__=='__main__':
    import sys
    cfg=json.loads(Path('runtime.json').read_bytes())
    check(cfg['role']=='gpu' and cfg['phase']=='P0' and cfg['input']=='native')
    recover(Path('state.tar').read_bytes(),json.loads(Path('receipt.json').read_bytes()),
            sys.argv[1],cfg['source'],cfg['image'],'empty-recovery')
