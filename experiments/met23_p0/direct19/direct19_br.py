"""Sealed response-only BR. No MRI grants, no model search, no credentials."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import io, json, mmap, time, traceback
import torch
from p11 import fold19, heads19 as h, b
from p1 import production as p
from p1.production import check, log, encode

def run():
    z=p.lease=json.loads(Path('lease.json').read_bytes())
    p.completed={}
    spec=json.loads(Path('manifest16.json').read_bytes())
    check(z['role']=='br19' and z['formal'] and not torch.cuda.is_available())
    check(z['base_code']==spec['source'])
    for name,d in spec['files'].items():
        check(p.sha(name)==d)
    for name,d in z['extensions'].items():
        check(p.sha(name)==d)
    p.specification=dict(source=z['source'])
    torch.manual_seed(b.SEED)
    torch.set_num_threads(2)
    data=h.restore_pool(p.source,z['pool'])
    groups,visits,x,y,patients,bindings=data
    def download(i):
        key='response-'+str(i)
        path=Path(key)
        path.write_bytes(p.source(key))
        check(p.sha(key)==z['inputs'][key]['sha'])
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(download,range(140)))
    def read(name):
        if name=='final':return p.source('response-final')
        with open(name,'rb') as f:return mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
    crop=fold19.attach(read,z['manifest'],z['response'],z['parent'],z['pool'],visits,bindings)
    fetch=h.batch_reader(bindings,crop,None,'cpu')
    refs=json.loads(p.source('reference'))
    check(refs['table']==z['table'] and z['folds']==[1,2,3,4])
    for fold in z['folds']:
        if not run_fold(z,fold,refs['records'],groups,visits,x,y,patients,fetch):
            log('br19_pause',fold)
            return
    raw=encode(dict(plan=z['plan'],folds=z['folds'],records={k:v['sha'] for k,v in p.completed.items()}))
    log('br19_complete',p.save('final',raw))
    check(p.restore('final')==raw)

def run_fold(z,fold,refs,groups,visits,x,y,patients,fetch):
    identity=z['identities'][str(fold)]
    torch.manual_seed(b.SEED)
    check(0<=fold<5)
    fit=b.Fit(x,y,patients,groups,fold)
    model=h.Fold('BR',fit,x,y,identity,'cpu')
    start=z['cursor']
    check(start in range(0,2001,250))
    if start:
        model.restore(p.source('resume'),z['inputs']['resume']['sha'],start)
    def saved(key,raw):
        check(p.save(key,raw)==h.sha(raw))
        return p.restore(key)
    stats=[]
    for step in range(start+250,2001,250):
        if time.time()+max(480,1.7*max([v['elapsed'] for v in stats] or [0]))>=z['deadline']:
            break
        ref=refs[f'B0-{fold}-{step}']
        check((ref['fold'],ref['cursor'],ref['arm'],ref['seed'])==(fold,step,'B0',b.SEED))
        expected=h.sha(h.canonical([fit.draw(j) for j in range(step)]))
        check(expected==ref['stream'] and ref['mean']==fit.mean.tolist() and ref['sd']==fit.sd.tolist())
        t=time.time()
        name,digest,stream=model.segment(fetch,saved)
        check(stream==expected and name==f'BR-{fold}-{step}')
        stats.append(dict(cursor=step,stream=stream,sha=digest,elapsed=round(time.time()-t,3)))
        log('br19_saved',fold,step,stats[-1]['elapsed'])
    end=len(model.seq)
    scored=False
    if end==2000 and (start==2000 or time.time()+600<z['deadline']):
        parts=model.score(fetch,patients,groups)
        pred=fold19.fold_predictions(groups,fold,visits,parts)
        raw=encode(dict(fold=fold,cursor=end,identity=identity,arm='BR',
            capacities=model.model.capacities(),scores=[{v.exam:v.score.tolist() for v in part} for part in pred]))
        check(saved('scores-BR-'+str(fold),raw)==raw)
        scored=True
    check(stats or scored)
    result=encode(dict(plan=z['plan'],fold=fold,start=start,cursor=end,identity=identity,
                       scored=scored,segments=stats,records={k:v['sha'] for k,v in p.completed.items()}))
    check(saved('fold-'+str(fold),result)==result)
    log('br19_done',fold,end,int(scored))
    return scored

if __name__=='__main__':
    try:run()
    except Exception as e:
        log('br19_stop',type(e).__name__,','.join(Path(v.filename).name+'@'+str(v.lineno) for v in traceback.extract_tb(e.__traceback__)[-5:]))
        raise SystemExit(1) from None
