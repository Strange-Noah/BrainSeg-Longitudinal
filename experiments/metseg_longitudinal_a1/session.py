"""Bounded execution of a frozen, prereviewed A1 wave manifest."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import os
import subprocess
import time

from runner import GrantedStore, infer_cuda, run_task, task_identity, validate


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


def execute(plan,directory,store,backend,dry=False):
    start=time.monotonic()
    preflight(plan,directory)
    result={}
    for wave in plan['waves']:
        if time.monotonic()-start+max(t['expected_seconds'] for t in wave)+plan['reserve_seconds']>plan['cap_seconds']:
            break
        def run(entry):
            gpu,task=entry
            timeout=max(1,int(plan['cap_seconds']-(time.monotonic()-start)-plan['reserve_seconds']))
            status=run_task(task,directory,store,lambda *a:backend(*a,gpu,timeout),dry=dry)
            return task_identity(task),status
        with ThreadPoolExecutor(max_workers=len(wave)) as pool:
            result.update(pool.map(run,enumerate(wave)))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('plan',type=Path)
    a=p.parse_args()
    plan=json.loads(a.plan.read_bytes())
    approved=os.environ.get('METSEG_A1_APPROVED_PLAN_SHA256')
    from runner import hash_file
    if not approved or approved!=hash_file(a.plan):
        raise SystemExit('Trusted dispatcher must pin the exact authorized package')
    from runner import canonical, persist
    import tempfile
    import torch
    names=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if len(names)!=2 or any('T4' not in n for n in names):
        raise SystemExit('Expected two Tesla T4 CUDA devices')
    store=GrantedStore(plan['grants'])
    import re
    execution_id=plan['execution_id']
    if not re.fullmatch(r'[a-z0-9-]{8,80}',execution_id):
        raise SystemExit('Invalid execution identity')
    event_root=f"prompt-control/{execution_id}"
    def event(name,data):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            path=root/'event.json'
            path.write_bytes(canonical(data))
            persist(store,f'{event_root}/{name}.json',path,root)
    event('gpu-ready',{'plan':approved,'devices':names})
    try:
        results=execute(plan,a.plan.parent,store,infer_cuda)
        event('terminal',{'plan':approved,'status':'complete' if len(results)==sum(map(len,plan['waves'])) else 'budget_stop',
                          'units':results})
    except (ValueError,RuntimeError,TimeoutError,subprocess.TimeoutExpired) as error:
        event('terminal',{'plan':approved,'status':'failed','category':type(error).__name__})
        raise
    print(json.dumps(results,sort_keys=True))
