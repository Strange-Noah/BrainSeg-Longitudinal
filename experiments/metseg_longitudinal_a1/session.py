"""Bounded execution of a frozen, prereviewed A1 wave manifest."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import os
import time

from runner import GrantedStore, infer_cuda, run_task, task_identity, validate


def preflight(plan,directory):
    if plan['cap_seconds']>5400 or len(plan['waves'])>5 or not plan['waves']:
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
    print(json.dumps(execute(plan,a.plan.parent,GrantedStore(plan['grants']),infer_cuda),sort_keys=True))
