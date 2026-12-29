"""D19 private sealed-response reader and paired fold runner. No dispatch or credentials."""
from collections import defaultdict
from dataclasses import replace
import json
import numpy as np
from . import b, heads19 as h, response19 as r
check=b.require


def attach(response_read, manifest_sha, plan, parent, pool, visits, bindings):
    """Verify every crop once before starting any label-dependent sampling."""
    data=response_read('final')
    check(h.sha(data)==manifest_sha,'response final')
    spec=json.loads(data)
    check(spec['version']==r.VERSION and spec['plan']==plan and spec['parent']==parent
          and spec['pool']==pool,'parent')
    check(len(visits)==len(spec['rows'])==140 and len(bindings)==12207,'scope')
    check(set(spec['records'])=={'response-'+str(i) for i in range(140)},'extent')
    by_exam=defaultdict(list)
    for k in bindings:by_exam[k[0]].append(k)
    lookup={}
    for i,v in enumerate(visits):
        key='response-'+str(i)
        keys=by_exam[v.exam]
        obj=response_read(key)
        check(v.exam not in lookup and len(obj)==spec['rows'][i]['bytes'] and
              spec['rows'][i]['n']==len(v.score)==len(keys),'visit')
        lookup[v.exam]=r.VisitResponses(obj,spec['records'][key],v.exam,keys)
    check(set(lookup)==set(by_exam),'row extent')
    return lambda binding:lookup[binding[0]](binding)


def fold_predictions(groups,fold,visits,parts):
    """Split global row ordinals without confusing zero-candidate visits or patient order."""
    check(len(parts)==2,'cal/test')
    result=[]
    for (ids,scores),role in zip(parts,b.roles(groups,fold)[1:],strict=True):
        check(len(ids)==len(scores),'scores')
        predictions=[]
        offset=0
        cursor=0
        for v in visits:
            n=len(v.score)
            if v.pid in role:
                check(list(ids[cursor:cursor+n])==list(range(offset,offset+n)),'index drift')
                predictions.append(replace(v,score=np.asarray(scores[cursor:cursor+n],dtype=float)))
                cursor+=n
            offset+=n
        check(cursor==len(ids) and {v.pid for v in predictions}==role,'coverage')
        result.append(predictions)
    return result


def segment(arm,fold,identity,data,device,fetch,prior,reference,write_readback):
    """One 250-update segment. Verify B0's paired sample stream before updating."""
    groups,visits,x,y,patients,_=data
    check(arm in h.ARMS and len(visits)==140 and len(x)==len(y)==len(patients)==12207,'extent')
    fit=b.Fit(x,y,patients,groups,fold)
    model=h.Fold(arm,fit,x,y,identity,device)
    cursor=0
    if prior is not None:
        raw,digest,cursor=prior
        check(cursor in range(250,2000,250),'prior')
        model.restore(raw,digest,cursor)
    end=cursor+250
    expected=h.sha(h.canonical([fit.draw(i) for i in range(end)]))
    check(expected==reference,'B0 stream')
    key,digest,stream=model.segment(fetch,write_readback)
    check(stream==expected and key==f'{arm}-{fold}-{end}','paired stream')
    result=dict(arm=arm,fold=fold,cursor=end,sha=digest,stream=stream,identity=identity)
    if end==2000:
        scores=model.score(fetch,patients,groups)
        preds=fold_predictions(groups,fold,visits,scores)
        out=dict(result,capacities=model.model.capacities(),
                 scores=[{v.exam:v.score.tolist() for v in part} for part in preds])
        payload=h.canonical(out)
        check(write_readback(f'scores-{arm}-{fold}',payload)==payload,'scoring roundtrip')
        result['scores_sha']=h.sha(payload)
    return result
