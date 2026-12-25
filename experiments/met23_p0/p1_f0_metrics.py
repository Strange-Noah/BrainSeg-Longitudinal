"""D12 paired analysis. No fitting. Only numerical aggregates may leave private storage."""
import numpy as np
from collections import defaultdict,Counter
from itertools import groupby
from math import isfinite
MODELS=('Long','A0','A1','A2','A2no')
PAIRS=[(m,'Long') for m in MODELS[1:]]+[('A1','A0'),('A2','A1'),('A2','A2no'),('A2no','A1')]
BINS=['lt2','2-3','3-5','5-10','ge10']
def check(v):
    if not v:raise ValueError('F0 pairing')
def mean(v):
    return float(np.mean(v)) if len(v) else None
def cutoff(rows,limit):
    if limit=='all':return 0.
    n=0
    for score,g in groupby(sorted(rows,reverse=True)):
        count=sum(1 for _ in g)
        if n+count>limit:return float(np.nextafter(float(score),np.inf))
        n+=count
    return 0.

def match(rec,method,arm,minimum):
    obj=rec[method][arm]
    rows=[r for r in obj['rows'] if r[1]>=minimum]
    hit=Counter();merges=0;affected=set();best={};point=set()
    inter=pred=0
    for j,peak,n,hits,at,*_ in rows:
        check(0<=peak<=1 and n>0 and sum(v for _,v in hits)<=n)
        pred+=n
        if at:point.add(at)
        for k,count in hits:
            check(1<=k<=len(rec['sizes']) and 0<count<=rec['sizes'][k-1])
            hit[k]+=1;inter+=count
        if len(hits)>1:
            merges+=1;affected.update(k for k,_ in hits)
        if len(hits)!=1:continue
        k,count=hits[0]
        best[k]=max((count,-j,n,peak),best.get(k,(0,0,0,0)))
    truth=sum(rec['sizes'])
    check(inter<=min(truth,pred))
    scan=dict(n=len(rows),tp=len(best),fp=len(rows)-len(best),merge=merges,affected=len(affected),lost=len(obj['lost']),
              network=obj['network'],pred=pred,truth=truth,intersection=inter,mm=rec['mm3'],
              dice=2*inter/(truth+pred) if truth+pred else None)
    lesion=[]
    for i,n in enumerate(rec['sizes'],1):
        c,neg_j,v,s=best.get(i,(0,0,0,0))
        lesion.append((int(c>0),2*c/(n+v),int(i in affected),int(hit[i]>1),int(not hit[i]),
                     int(c>0 and hit[i]==1),int(c*2>=n),int(c>0 and c*10<n),int(i in point),int(s>=.3),
                     int(c and s<.3),int(c==0 and hit[i]>0)))
    return scan,lesion

def analyze(records,full=True):
    n=len(records)
    people=sorted({v['pid'] for v in records})
    m=len(people)
    check(n>0 and len({v['exam'] for v in records})==n)
    sp=np.array([people.index(v['pid']) for v in records])
    lp=[];lv=[];sub=defaultdict(list)
    for j,rec in enumerate(records):
        check(len(rec['diam'])==len(rec['sizes']))
        for i,d in enumerate(rec['diam'],1):
            check(abs(np.cbrt(6*rec['sizes'][i-1]*rec['mm3']/np.pi)-d)<1.e-5)
            groups=['all',BINS[np.searchsorted([2,3,5,10],d,side='right')],'lt3' if d<3 else 'ge3',
                    'first' if rec['first'] else 'later','near' if i in rec['near'] else 'far',
                    '1-4' if len(rec['sizes'])<5 else '5-9' if len(rec['sizes'])<10 else '10+']
            for g in groups:sub[g].append(len(lp))
            lp.append(sp[j]);lv.append(j)
    lp=np.array(lp);lv=np.array(lv)
    if full:
        check((n,m,len(lp),len(sub['lt3']))==(140,42,1606,489))
        check([len(sub[k]) for k in BINS]==[181,308,461,405,251])
        check(sum(len(v['models']['Long']['rows']) for v in records)==2248)
    rng=np.random.default_rng(20261223)
    boot=np.array([np.bincount(v,minlength=m) for v in rng.integers(m,size=(2000,m))],float)
    def sums(v,who):
        return np.bincount(who,weights=v,minlength=m)
    def ratio(v,w):
        denom=boot@w
        return np.divide(boot@v,denom,out=np.full(len(boot),np.nan),where=denom>0)
    def bounds(d):
        x=d[np.isfinite(d)]
        return np.quantile(x,[.025,.975]).tolist() if len(x) else None
    out=dict(scans=n,patients=m,total=len(lp),first=sum(v['first'] for v in records),groups={},settings={})
    for g,q in sub.items():
        out['groups'][g]=[len(q),len(set(lp[q])),len(set(lv[q]))]
    for setting in ('all','32','16','64','mask05'):
        mask=setting=='mask05'
        method='masks' if mask else 'models'
        models=MODELS[:-1] if mask else MODELS
        block=dict(arms={},paired={})
        out['settings'][setting]=block
        vectors={};samples={}
        for a in models:
            peaks=[r[1] for v in records for r in v[method][a]['rows']]
            th=cutoff(peaks,'all' if setting=='all' or mask else n*int(setting))
            scans=[];lesions=[]
            for rec in records:
                scan,lesion=match(rec,method,a,th)
                scans.append(scan);lesions.extend(lesion)
            x=np.array(lesions).reshape((-1,12))
            vectors[a]=x
            y={k:np.array([s[k] for s in scans]) for k in scans[0] if k!='dice'}
            check(x[:,0].sum()==y['tp'].sum() and x[:,2].sum()==y['affected'].sum())
            dice=np.array([v['dice'] if v['dice'] is not None else np.nan for v in scans])
            ok=np.isfinite(dice)
            dd=sums(ok,sp)
            ds=sums(np.nan_to_num(dice),sp)
            gsum={k:int(y[k].sum()) for k in ['n','tp','fp','merge','affected','network','lost']}
            gsum.update(threshold=th,fp_scan=gsum['fp']/n,merge_fraction=gsum['merge']/gsum['n'] if gsum['n'] else None,
                       pred_mm3=float(y['pred']@y['mm']),true_mm3=float(y['truth']@y['mm']),
                       empty=int((~ok).sum()),scan_dice=mean(dice[ok]),patient_scan_dice=mean(ds[dd>0]/dd[dd>0]),
                       global_dice=float(2*(y['intersection']@y['mm'])/((y['truth']+y['pred'])@y['mm'])) if (y['truth']+y['pred']).sum() else None,
                       peaks=np.quantile([r for r in peaks if r>=th],[.1,.5,.9]).tolist() if gsum['n'] else [],
                       strata={})
            block['arms'][a]=gsum
            samples[a]=dict(fp_scan=ratio(sums(y['fp'],sp),sums(np.ones(n),sp)),
                            merge_scan=ratio(sums(y['merge'],sp),sums(np.ones(n),sp)),scan_dice=ratio(ds,dd))
            stats=None
            if setting=='all':
                stats=np.array([v for rec in records for v in rec[method][a]['stats']],dtype=float)
                check(len(stats)==len(x))
            for g,q in sub.items():
                b=x[q];who=lp[q];counts=sums(np.ones(len(q)),who);valid=counts>0
                hits=sums(b[:,0],who);dice_sum=sums(b[:,1],who)
                details=dict(zip(('tp','dice_sum','affected','fragment','miss','unique','half','graze','point','strong','weak','merge_only'),
                           [float(v) if k==1 else int(v) for k,v in enumerate(b.sum(axis=0))]))
                details.update(recall=float(b[:,0].mean()),dice_zero=float(b[:,1].mean()),dice_hit=mean(b[b[:,0]>0,1]),
                               macro_recall=mean(hits[valid]/counts[valid]),macro_dice=mean(dice_sum[valid]/counts[valid]))
                if stats is not None:
                    details['response']=[mean(z[np.isfinite(z)]) for z in stats[q].T]
                gsum['strata'][g]=details
                samples[a][g]=(ratio(hits,counts),ratio(dice_sum,counts))
        for a,b in PAIRS:
            if a not in models or b not in models:continue
            l,r=vectors[a],vectors[b]
            pair={k:bounds(samples[a][k]-samples[b][k]) for k in ('fp_scan','merge_scan','scan_dice')}
            block['paired'][a+'-'+b]=pair
            for g,q in sub.items():
                d=l[q]-r[q]
                h,u=samples[a][g];j,v=samples[b][g]
                pair[g]=dict(gain=int((d[:,0]>0).sum()),loss=int((d[:,0]<0).sum()),
                        recall=float(d[:,0].mean()),dice=float(d[:,1].mean()),recall_ci=bounds(h-j),dice_ci=bounds(u-v))
    return out
