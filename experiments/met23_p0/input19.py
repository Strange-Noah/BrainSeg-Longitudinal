"""Private lease materialization only. No notebook or session operations."""
import os,json,time,tempfile,contextlib,io,traceback
from pathlib import Path
from . import auto19 as a
from .p1_dispatch import dump,sha,get,ls,check,connect
ROOT='private-bench/met23-p1-direct19/'
GPU='906bc78367270f68c488ada1721e8b4e1b92bb3e1d399d321a4ff4ca7bd89620'
CPU='a982e1befb73b000f51a5b366df44424252c2b89e3f3ecf294047e76f9b80e83'
REV='b4acda57c525b624c913250469d3b03e1df32bd2'
REF='07a646c0364c6fd8d0ab4fe6e0bd10432869b0c367e68e8a9d52c5f29d59232e'
def emit(api,p,pin,pkg):
    check(pkg['plan']==pin and pkg['source']==p['science'] and pkg['seconds']==p['seconds'])
    check(len(pkg['outputs'])==(217 if pin==GPU else 41))
    stem=a.stem(p,pin)
    ds='mathewzhou/'+stem+'-inputs'
    check(not any(v.ref==ds for v in api.dataset_list(mine=True,search=stem)))
    check(len(pkg['inputs'])==(505 if pin==GPU else 283))
    raw=dump(pkg)
    print('D19_INPUT_HASH',pin,sha(raw),len(raw),flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        (d/'lease.json').write_bytes(raw)
        (d/'dataset-metadata.json').write_bytes(dump(dict(id=ds,title=stem.replace('-',' ')+' inputs',licenses=[dict(name='other')],isPrivate=True)))
        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            result=api.dataset_create_new(tmp,public=False,quiet=True,convert_to_csv=False)
        if str(result.status).lower()!='ok':
            print('D19_INPUT_PENDING',pin,flush=True)
    for i in range(40):
        entries=[d for d in api.dataset_list(mine=True,search=stem) if d.ref==ds]
        if entries:
            item,=entries
            check(item.is_private and item.current_version_number==1)
            try:got=a.lease(api,ds)
            except Exception:pass
            else:
                check(got==raw and sha(got)==sha(raw))
                print('D19_INPUT',pin,int(item.id),sha(raw),len(raw),len(pkg['inputs']),len(pkg['outputs']),pkg['expires'],flush=True)
                return
        time.sleep(5)
    raise RuntimeError('input pending')
def run():
    e=os.environ
    check(e['GITHUB_EVENT_NAME']=='workflow_dispatch' and e['GITHUB_REF']=='refs/heads/main' and e['GITHUB_ACTOR']=='Strange-Noah')
    check(e['GITHUB_REPOSITORY']==e['NOVO_REPOSITORY']=='Strange-Noah/BrainSeg-Longitudinal')
    check(e['NOVO_APPROVED_WORKSTREAM_REF']=='origin/model/longitudinal-tracking')
    check(e['ENTRYPOINT']=='experiments.met23_p0.input19' and e['MODE']=='prepare')
    check(not e['DATASET'] and not e['KERNEL'] and e['FREE_RESOURCE_AUTHORIZED']==e['FORMAL_TRAINING_AUTHORIZED']=='false')
    check(int(e['APPROVED_GPU_BUDGET_SECONDS'])==0 and e['GITHUB_RUN_ATTEMPT']=='1')
    check(int(time.time())<1798556749)
    from kaggle.api.kaggle_api_extended import KaggleApi
    api=KaggleApi()
    api.authenticate()
    src=connect()
    out=connect(output=True)
    # Atomically consume the single publication for both plans before any upload.
    # save() uses If-None-Match "*" and reads the exact receipt back.
    marker=ROOT+'publication/'+sha(dump([GPU,CPU]))
    for pin in (GPU,CPU):
        check(not ls(out,ROOT+pin+'/'))
        p=json.loads(get(src,ROOT+pin+'/plan',pin))
        ds='mathewzhou/'+a.stem(p,pin)+'-inputs'
        check(not any(v.ref==ds for v in api.dataset_list(mine=True,search=a.stem(p,pin))))
    a.save(out,marker,dump(dict(plans=[GPU,CPU],source=e['NOVO_SOURCE_SHA'],run=e['GITHUB_RUN_ID'])))
    failed=False
    for pin in (GPU,CPU):
        try:materialize(api,src,out,pin)
        except Exception as exc:
            print('D19_INPUT_STOP',pin,type(exc).__name__,[v.lineno for v in traceback.extract_tb(exc.__traceback__) if v.filename==__file__],flush=True)
            failed=True
    check(not failed)

def materialize(api,src,out,pin):
    root=ROOT+pin+'/'
    p=json.loads(get(src,root+'plan',pin))
    check(p['code']==REV and p['index']==a.INDEX and p['task']==a.TASK)
    check(not ls(out,root))
    if pin==GPU:
        check(not p['training'] and p['indices']==list(range(32,140)) and p['arms']==['S0','S1'])
        check(p['bundle']==a.s.PACKAGE and p['seconds']==19320 and p['reserve']==3600)
        def issue(_,pair,base,label,z):
            check(base==root)
            emit(api,p,pin,z)
        a.s.launch(api,src,out,root,pin,1,a.stem(p,pin),{},p['seconds'],arms=p['arms'],indices=p['indices'],publish=issue)
    else:
        check(p['folds']==[1,2,3,4] and p['reference']==REF and p['seconds']==21600)
        check(p['science']==REV and p['bundle']==a.r.PACKAGE and p['parent']==a.r.PARENT and p['pool']==a.POOL)
        z=a.make_br(src,out,dict(p,fold=1,resume=None),pin)
        for key in ('fold','resume'):z.pop(key)
        z['inputs']={k:v for k,v in z['inputs'].items() if not k.startswith('B0-')}
        def sign(pair,k,put=False):
            args=dict(Bucket=pair[1],Key=k)
            if put:args['IfNoneMatch']='*'
            return pair[0].generate_presigned_url('put_object' if put else 'get_object',Params=args,ExpiresIn=50400)
        key=ROOT+'references/'+REF
        ref=get(src,key,REF)
        z['inputs']['reference']=dict(sha=REF,size=len(ref),url=sign(src,key))
        keys={'final'}|{f'BR-{i}-{k}' for i in p['folds'] for k in range(250,2001,250)}|{s+str(i) for s in ('fold-','scores-BR-') for i in p['folds']}
        z['outputs']={k:dict(get=sign(out,root+k),put=sign(out,root+k,True),proof=sign(out,root+k+'.json'),receipt=sign(out,root+k+'.json',True)) for k in keys}
        z['session']=dict(get=sign(out,root+'session'),put=sign(out,root+'session',True))
        emit(api,p,pin,z)
if __name__=='__main__':
    try:run()
    except Exception as exc:
        print('D19_INPUT_STOP',type(exc).__name__,[v.lineno for v in traceback.extract_tb(exc.__traceback__) if v.filename==__file__],flush=True)
        raise SystemExit(1) from None
