"""Read-only D11 acceptance of train-only artifacts, no model loading or new grants."""
import io,json,math,os,re,itertools
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from . import p1_dispatch as c
from .p1_long import provider
from .p1_dispatch import check,get,read,sha,dump,ls,INDEX,ROOT,PRIOR,SOURCE,BUNDLE,OLD
CONTROL='8a54f896ec05f051d007e9227c60beef50e328fd'
PINS={'a':'c2f3f0e0dc6a2293bb50168507803da0417addc426494e12bc3c4034f1782a5e',
      'b':'5a17f98bd406bf351022c1f8c87fb9435a22ba32b2cf29dca705c9ef5d73acbd'}
MODES=('I-minus','I0','I2')
LIMITS=('1','2','4')

def targets(readback,idx):
    plan=json.loads(readback('final'))
    check(plan['arms']==['A0','A1','A2'] and (plan['steps'],plan['batch'],plan['seed'])==(7500,2,20261223))
    rows=plan['cases']
    check([r[0] for r in rows]==idx['train'] and len(rows)==606 and len({r[1] for r in rows})==168)
    def one(i):
        e,p,n=rows[i]
        check(plan['history'][e]==idx['history'][e])
        with np.load(io.BytesIO(readback('case-'+str(i))),allow_pickle=False) as z:
            check(str(z['exam'])==e and len(z['diam'])==n)
            check(np.array_equal(np.unique(z['ids']),np.arange(1,n+1)))
            check(len(z['ids'])==len(z['idx']) and np.allclose(z['affine'],idx['grid'][e]['aff'],atol=1e-4,rtol=0))
            check(np.allclose(np.linalg.norm((z['affine']@z['grid'])[:3,:3],axis=0),[.6,.5,.5]))
            v=z['repairs'] if 'repairs' in z.files else np.empty((0,4))
            check((i<26 or 'repairs' in z.files) and v.shape[1]==4 and np.isfinite(v).all())
            check(all(1<=a<=n and b>0 and d>=0 and j>=0 for a,b,d,j in v))
            return n,int((z['diam']<3).sum()),int(len(v)>0),len(v),int((v[:,3]>0).sum()),float(v[:,2].max(initial=0))
    with ThreadPoolExecutor(8) as t:stats=list(t.map(one,range(606)))
    print('P1_TARGETS',606,168,sum(x is not None for x in plan['history'].values()),
          *(sum(col) for col in list(zip(*stats))[:5]),round(max(v[-1] for v in stats),6),flush=True)

def calibrated(cal):
    seq=sorted(((float(r['score']),i,r['hits']) for i,v in enumerate(cal) for r in v['rows']),key=lambda t:-t[0])
    best={k:(0,0,0,2.) for k in LIMITS};n=m=0;seen=set()
    for score,group in itertools.groupby(seq,key=lambda r:r[0]):
        check(0<=score<=1)
        for _,i,hits in group:
            n+=1
            if len(hits)==1:
                j=int(next(iter(hits)))
                if (i,j) not in seen:
                    seen.add((i,j));m+=int(cal[i]['diam'][j-1]<3)
        fp=n-len(seen)
        for k in LIMITS:
            if fp<=int(k)*len(cal):best[k]=max(best[k],(m,len(seen),-fp,score))
    return {k:v[-1] for k,v in best.items()}

def scores(readback,idx):
    results=json.loads(readback('final'))
    check(set(results)==set(MODES))
    common=None
    for mode in MODES:
        folds=[json.loads(readback(mode+'-'+str(i)+'-oof')) for i in range(5)]
        patients=[{v['pid'] for v in f['test']} for f in folds]
        check(len(set.union(*patients))==sum(map(len,patients))==42)
        exams=set();count=0;pool=[]
        tables={k:defaultdict(Counter) for k in LIMITS}
        for i,f in enumerate(folds):
            check({(v['pid'],v['exam']) for v in f['cal']}=={(v['pid'],v['exam']) for v in folds[(i+1)%5]['test']})
            check(f['thresholds']==calibrated(f['cal']))
            for v in f['test']:
                check(v['exam'] not in exams)
                exams.add(v['exam']);count+=len(v['rows'])
                check(all(math.isfinite(r['score']) and 0<=r['score']<=1 for r in v['rows']))
                pool.append(sha(dump([i,v['pid'],v['exam'],v['diam'],[(r['id'],r['hits'],r['label']) for r in v['rows']]])))
                for k in LIMITS:
                    cts=tables[k][v['pid']];seen=set()
                    for r in v['rows']:
                        if r['score']<f['thresholds'][k]:continue
                        cts['n']+=1
                        if len(r['hits'])==1:seen.add(int(next(iter(r['hits']))))
                        elif len(r['hits'])>1:cts['merged']+=1
                    for j,d in enumerate(v['diam'],1):
                        for name in ('all','micro' if d<3 else 'large'):
                            cts[name]+=1;cts[name+'_tp']+=int(j in seen)
        check(exams==set(idx['test']) and len(exams)==140 and count==12207)
        if common is None:common=sorted(pool)
        check(common==sorted(pool))
        for k in LIMITS:
            v=results[mode][k];cts=tables[k].values()
            check(sum(x['n'] for x in cts)==v['n'] and sum(x['merged'] for x in cts)==v['merged'])
            for key,n in [('all',1606),('micro',489),('large',1117)]:
                check(sum(x[key] for x in cts)==n==v['total'][key])
                check(sum(x[key+'_tp'] for x in cts)==v['matched'].get(key,0))
                vals=[x[key+'_tp']/x[key] for x in cts if x[key]]
                check(len(vals)==v['macro'][key]['n'] and math.isclose(sum(vals)/len(vals),v['macro'][key]['mean'],abs_tol=1e-12))
            check(v['tp']==v['matched'].get('all',0) and math.isclose(v['fp_scan'],(v['n']-v['tp'])/140))
            print('P1_SCORE',mode,k,int(v['tp']),int(v['matched'].get('micro',0)),int(v['n']-v['tp']),
                  int(v['merged']),round(float(v['macro']['micro']['mean']),7),flush=True)
    print('P1_OOF_VERIFIED',15,42,140,12207,1606,489,flush=True)

def main():
    from kaggle.api.kaggle_api_extended import KaggleApi
    e=os.environ
    check(e['MODE']=='collect' and e['GITHUB_REPOSITORY']=='Strange-Noah/BrainSeg-Longitudinal'
          and e['GITHUB_REF']=='refs/heads/main' and e['GITHUB_ACTOR']=='Strange-Noah'
          and e['GITHUB_EVENT_NAME']=='workflow_dispatch' and e['APPROVED_GPU_BUDGET_SECONDS']=='0'
          and e['FORMAL_TRAINING_AUTHORIZED']=='false' and e['FREE_RESOURCE_AUTHORIZED']=='false')
    role={'21600':'a','14400':'b'}[e['GPU_SESSION_SECONDS']]
    pin=PINS[role];parent,count,h=PRIOR[role]
    out=c.connect(output=True)
    base='private-bench/met23-p1-d11/'+pin+'/'
    orig='private-bench/met23-p1-d10/'+parent+'/'
    plan=json.loads(get(out,base+'plan',pin))
    check(plan['code']==CONTROL and plan['source']==SOURCE and plan['parent']==parent and
          plan['index']==INDEX and plan['bundle']==BUNDLE and plan['role']==role)
    idx=json.loads(get(out,ROOT+INDEX+'.json',INDEX))
    keys=ls(out,base)
    attempt=sum(k.startswith('claim-') for k in keys)
    check(json.loads(read(out,base+'claim-'+str(attempt),2048))['plan']==pin)
    api=KaggleApi();api.authenticate()
    slug='mathewzhou/met23-p1-'+role+'-'+pin[:10]+'-r'+str(attempt)+'-batch'
    check(provider(api,slug,role=='b')=='COMPLETE')
    names={'case-'+str(i) for i in range(140 if role=='b' else 606)}|{'weights','final'}
    if role=='b':
        names.update(m+'-'+str(i)+'-'+k for m in MODES for i in range(5) for k in ['oof']+[str(s) for s in range(250,2001,250)])
    old=c.audit(out,orig,parent,names,ls(out,orig),OLD)
    check(len(old)==count+1 and sha(dump(old))==h)
    allowed=names|{'case-'+str(i)+'-part-'+str(j) for i in range(127,140) for j in range(64)}
    cur=c.audit(out,base,pin,allowed,keys)
    check(not set(cur)&set(old) and set(cur)|set(old)>=names and cur['final']['sha'] in api.kernels_logs(slug+'/1'))
    done={**old,**cur}
    print('P1_VERIFIED',len(done),sha(dump(done)),flush=True)
    def readback(name):
        rec=done[name]
        return get(out,(orig if name in old else base)+rec['object'],rec['sha'],950000000)
    (targets if role=='a' else scores)(readback,idx)
    print('P1_ACCEPTED',role,done['final']['sha'],flush=True)

if __name__=='__main__':main()
