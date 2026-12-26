"""D16, fixed manual execution: read-only audit of the issued plan and paired R2 receipts."""
import os,json,re,traceback
from .d16_long import check,connect,ls,get,read,dump,sha,verify,CODE,PACKAGE,INDEX,TARGET,ARMS,IMAGE,REQUIRED

PRODUCER='570c3918c812c10cbe05b03dee8bf24a081e3059'
PLAN='872d05cefc569c62c6d55ba2bf601a4da378e8f7cecb1826ec63d99b79f4031d'
GRANT='c12b92e48fb80339030bf2d5cb4f9ee0dce7b49c1dd391d26bd6065f8e7f28d0'

def guard(e):
    check(e['GITHUB_ACTOR']=='Strange-Noah' and e['GITHUB_REF']=='refs/heads/main')
    check(e['GITHUB_EVENT_NAME']=='workflow_dispatch')
    check(e['GITHUB_REPOSITORY']==e['NOVO_REPOSITORY']=='Strange-Noah/BrainSeg-Longitudinal')
    check(e['NOVO_APPROVED_WORKSTREAM_REF']=='origin/model/longitudinal-tracking')
    check(re.fullmatch('[a-f0-9]{40}',e['NOVO_SOURCE_SHA']))
    check(e['ENTRYPOINT']=='experiments.met23_p0.d16_readback')
    check(e['MODE']=='collect' and not e['KERNEL'] and not e['DATASET'])
    check(e['FORMAL_TRAINING_AUTHORIZED']=='false' and e['FREE_RESOURCE_AUTHORIZED']=='false')
    check(int(e['APPROVED_GPU_BUDGET_SECONDS'])==0)

def classify(done):
    check('native' in done)
    steps=[]
    for k in done:
        if k in ('native','final'):continue
        name=done[k]['object']
        i=int(k.split('-')[-1])
        check(0<i<=7500 and k[:2] in ARMS and (name==k if not i%250 else name==k[:2]+'-pause-1'))
        peer=('S1' if k.startswith('S0') else 'S0')+k[2:]
        check(peer in done and done[k]['stream']==done[peer]['stream'])
        if k.startswith('S0'):steps.append(i)
    if not steps:
        check(set(done)=={'native'})
        return 'NATIVE_ONLY',0
    last=max(steps)
    check(sorted(steps)==list(range(250,last+1,250))+([last] if last%250 else []))
    if 'final' in done:
        check(last==7500 and set(done)==REQUIRED)
        return 'COMPLETE',last
    if last%250:
        check(last<7500)
        return 'PAUSE_PAIR',last
    return 'PAIR_ONLY',last

def run():
    guard(os.environ)
    out=connect(output=True)
    base='private-bench/met23-p1-d16/'+PLAN+'/'
    expected=dict(role='d16',source=CODE,code=PRODUCER,parent=TARGET,reserve=10800,bundle=PACKAGE,
                  index=INDEX,arms=list(ARMS),steps=7500,batch=2,task='met23-p0-20261223T193006-031c45',
                  phase='P1.1',formal=True,seconds=32400,image=IMAGE['gpu'])
    check(get(out,base+'plan',PLAN)==dump(expected))
    claim=json.loads(read(out,base+'claim-1',2048))
    check(claim['plan']==PLAN and claim['code']==PRODUCER and claim['grant']==GRANT)
    check(str(claim['run'])=='52011756685' and claim['seconds']==32400 and claim['expires']==1798367777)
    print('D16_EDITOR_PLAN',PLAN,flush=True)
    keys=ls(out,base)
    check({k for k in keys if k.startswith('claim-')}=={'claim-1'})
    if 'native.json' not in keys:
        print('D16_EDITOR_PENDING',flush=True)
        return
    done=verify(out,base,PLAN,keys)
    kind,k=classify(done)
    expected_keys={'plan','claim-1'}
    for spec in done.values():
        name=spec['object']
        expected_keys.update((name,name+'.json'))
        if name not in ('native','final'):
            obj=json.loads(get(out,base+name,spec['sha'],20000))
            expected_keys.update(name+'.block'+str(i) for i in range(len(obj['parts'])))
    if keys!=expected_keys or keys!=ls(out,base):
        print('D16_EDITOR_PARTIAL',k,flush=True)
        return
    if k:
        tag=('-' if not k%250 else '-pause-1-')+str(k)
        print('D16_EDITOR_PAIR',k,done['S0'+tag]['sha'],done['S1'+tag]['sha'],done['S0'+tag]['stream'],flush=True)
    print('D16_EDITOR_'+kind,PLAN,k,len(done),sha(dump(done)),flush=True)

if __name__=='__main__':
    try:run()
    except Exception as exc:
        print('D16_AUDIT_STOP',type(exc).__name__,[f.lineno for f in traceback.extract_tb(exc.__traceback__) if f.filename==__file__])
        raise RuntimeError('D16 readback stopped') from None
