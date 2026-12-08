"""Bounded execution of a frozen, prereviewed A1 wave manifest."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import os
import re
import tempfile
import time

from runner import (GrantedStore, WorkerFailure, canonical, infer_cuda, persist,
                    run_task, task_identity, validate)


def preflight(plan,directory):
    if plan['cap_seconds']>(3600 if plan.get('campaign')=='prompt-utilization' else 5400) or len(plan['waves'])>5 or not plan['waves']:
        raise ValueError('Session exceeds the planning envelope')
    reserved=plan['reserve_seconds']
    seen=set()
    for wave in plan['waves']:
        if not 1<=len(wave)<=2:
            raise ValueError('At most two physical GPUs')
        reserved+=max(t['expected_seconds'] for t in wave)
        for task in wave:
            validate(task,directory)
            unit=task_identity(task)
            if unit in seen:
                raise ValueError('Duplicate task')
            seen.add(unit)
    if reserved>plan['cap_seconds']:
        raise ValueError('Schedule has insufficient time for conservative per-unit bounds')
    return seen


def execute(plan,directory,store,backend=None,dry=False,*,runtime_root=None,event=None):
    start=time.monotonic()
    preflight(plan,directory)
    if backend is None and runtime_root is None:
        raise ValueError('Real worker needs an explicit runtime root')
    result={}
    for wave in plan['waves']:
        if time.monotonic()-start+max(t['expected_seconds'] for t in wave)+plan['reserve_seconds']>plan['cap_seconds']:
            break
        def run(entry):
            gpu,task=entry
            timeout=max(1,int(plan['cap_seconds']-(time.monotonic()-start)-plan['reserve_seconds']))
            unit=task_identity(task)
            def emit(stage, detail):
                if event:
                    event(f'{unit}/{stage}',{'task':unit,'condition':task['condition'],'gpu_index':gpu,**detail})
            def infer(*args):
                if backend is not None:
                    return backend(*args,gpu,timeout)
                return infer_cuda(*args,gpu,timeout,runtime_root=runtime_root,event=emit)
            emit('task-admitted',{'forward_sha256':task.get('forward_sha256')})
            try:
                status=run_task(task,directory,store,infer,dry=dry)
                emit('result-committed',{'status':status})
            except Exception as error:
                detail=error.diagnostic if isinstance(error,WorkerFailure) else {'exception':type(error).__name__}
                emit('failed',detail)
                raise
            return unit,status
        with ThreadPoolExecutor(max_workers=len(wave)) as pool:
            result.update(pool.map(run,enumerate(wave)))
    return result


def receipted_session(plan,directory,runtime_root,store,*,source,devices,evidence=None):
    execution_id=plan['execution_id']
    if not re.fullmatch(r'[a-z0-9-]{8,80}',execution_id):
        raise ValueError('Invalid execution identity')
    started=time.time()
    event_root=f'prompt-control/{execution_id}'
    def event(name,data):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            path=root/'event.json'
            path.write_bytes(canonical({'execution_id':execution_id,'source':source,'unix_time':time.time(),**data}))
            persist(store,f'{event_root}/{name}.json',path,root)
    event('gpu-ready',{'devices':devices,**(evidence or {})})
    try:
        result=execute(plan,directory,store,runtime_root=runtime_root,event=event)
    except Exception as error:
        event('terminal',{'status':'failed','category':type(error).__name__,
                          'wall_seconds':time.time()-started})
        raise
    event('terminal',{'status':'complete' if len(result)==sum(map(len,plan['waves'])) else 'budget_stop',
                      'units':result,'wall_seconds':time.time()-started})
    return result


if __name__=='__main__':
    from runner import hash_file
    p=argparse.ArgumentParser()
    p.add_argument('plan',type=Path)
    p.add_argument('runtime_root',type=Path)
    a=p.parse_args()
    plan=json.loads(a.plan.read_bytes())
    approved=os.environ.get('METSEG_A1_APPROVED_PLAN_SHA256')
    if not approved or approved!=hash_file(a.plan):
        raise SystemExit('Trusted dispatcher must pin the exact authorized package')
    import torch
    names=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if len(names)!=2 or any('T4' not in n for n in names):
        raise SystemExit('Expected two Tesla T4 CUDA devices')
    result=receipted_session(plan,a.plan.parent,a.runtime_root,GrantedStore(plan['grants']),
                             source=plan['source'],devices=names,evidence={'plan':approved})
    print(json.dumps(result,sort_keys=True))
