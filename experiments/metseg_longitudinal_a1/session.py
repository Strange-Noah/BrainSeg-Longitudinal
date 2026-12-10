"""Bounded execution of a frozen, prereviewed A1 wave manifest."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import argparse
import json
import os
import re
import tempfile
import time

from runner import (GrantedStore, WorkerFailure, canonical, infer_cuda, persist,
                    run_task, task_identity, validate)


def preflight(plan,directory,*,require_full_budget=True):
    upper=3600 if plan.get('campaign')=='prompt-utilization' else 5400
    if not 0<plan['cap_seconds']<=upper or not 1<=len(plan['waves'])<=5:
        raise ValueError('Session exceeds the planning envelope')
    reserved=plan['reserve_seconds']
    if reserved<0:
        raise ValueError('Invalid session closure reserve')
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
    if require_full_budget and reserved>plan['cap_seconds']:
        raise ValueError('Schedule has insufficient time for conservative per-unit bounds')
    return seen


def execute(plan,directory,store,backend=None,dry=False,*,runtime_root=None,event=None,
            execution=None,deadline=None,device='cuda'):
    deadline=deadline if deadline is not None else time.monotonic()+plan['cap_seconds']
    preflight(plan,directory,require_full_budget=False)
    if backend is None and runtime_root is None:
        raise ValueError('Real worker needs an explicit runtime root')
    reserve=plan['reserve_seconds']
    result={task_identity(t):'pending' for wave in plan['waves'] for t in wave}

    def run(gpu,task):
        unit=task_identity(task)
        def emit(stage, detail):
            if event:
                event(f'{unit}/{stage}',{'task':unit,'condition':task['condition'],'gpu_index':gpu,**detail})

        def infer(*args):
            remaining=int(deadline-time.monotonic()-reserve)
            if remaining<=0:
                raise TimeoutError('No budget remains for inference')
            if backend is not None:
                return backend(*args,gpu,remaining)
            return infer_cuda(*args,gpu,remaining,runtime_root=runtime_root,event=emit,device=device)

        emit('task-admitted',{'forward_sha256':task.get('forward_sha256'),'state':'running'})
        try:
            status=run_task(task,directory,store,infer,dry=dry,execution=execution)
        except Exception as error:
            detail=error.diagnostic if isinstance(error,WorkerFailure) else {'exception':type(error).__name__}
            emit('failed',{'state':'failed',**detail})
            if isinstance(store,GrantedStore):
                from requests import RequestException
                if isinstance(error,RequestException):
                    raise
            return 'failed'
        emit('result-committed',{'status':status,'state':status})
        return status

    for wave in plan['waves']:
        eligible=[task for task in wave if task['expected_seconds']+reserve<=deadline-time.monotonic()]
        if not eligible:
            continue
        with ThreadPoolExecutor(max_workers=len(eligible)) as pool:
            futures={pool.submit(run,gpu,task):task_identity(task) for gpu,task in enumerate(eligible)}
            shared_failure=None
            for future in as_completed(futures):
                unit=futures[future]
                try:
                    result[unit]=future.result()
                except Exception as error:
                    result[unit]='failed'
                    shared_failure=error
            if shared_failure is not None:
                # A receipt transport failure compromises the shared persistence boundary.
                break
    return result


def receipted_session(plan,directory,runtime_root,store,*,source,devices,evidence=None,
                      deadline=None,attempt_id=None,started=None,device='cuda',probe=None):
    execution_id=plan['execution_id']
    if not re.fullmatch(r'[a-z0-9-]{8,80}',execution_id):
        raise ValueError('Invalid execution identity')
    started=started if started is not None else time.monotonic()
    execution=dict(execution_id=execution_id,source=source,attempt_id=attempt_id)
    event_root=f'prompt-control/{execution_id}'
    def event(name,data):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            path=root/'event.json'
            path.write_bytes(canonical({**execution,'unix_time':time.time(),**data}))
            persist(store,f'{event_root}/{name}.json',path,root)
        if probe and name.endswith('/first-forward'):
            probe('FIRST_FORWARD',{'condition':data['condition'],'gpu_index':data['gpu_index']})
    event('gpu-ready',{'devices':devices,**(evidence or {})})
    try:
        result=execute(plan,directory,store,runtime_root=runtime_root,event=event,
                       execution=execution,deadline=deadline,device=device,dry=device=='cpu')
    except Exception as error:
        event('terminal',{'status':'failed','category':type(error).__name__,
                          'wall_seconds':time.monotonic()-started})
        raise
    complete=all(state in ('committed','reused') for state in result.values())
    status='complete' if complete else 'partial_failure' if 'failed' in result.values() else 'budget_stop'
    event('terminal',{'status':status,'units':result,'wall_seconds':time.monotonic()-started})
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
