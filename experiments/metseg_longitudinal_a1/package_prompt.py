"""Build the exact Prompt session plan from admitted R2 inputs materialized by the dispatcher."""
import argparse
import json
from pathlib import Path

from freeze import freeze
from runner import REFINEMENT, canonical, hash_file
from session import preflight


def package(frozen, root, execution_id, *, recovery=False, conditions=None, cap=3600):
    pair=frozen['pair_contract']
    compiled=freeze(pair,root)
    if frozen.get('experiment')=='prompt-refinement':
        tasks={t['condition']:t for t in compiled['tasks']}
        if compiled['unavailable'] or set(tasks)!=set(REFINEMENT):
            raise ValueError('The refinement plan must contain exactly the three new diagnostic arms')
        if any(t['forward_sha256']!=frozen['forward_sha256'][k] for k,t in tasks.items()):
            raise ValueError('Refinement forward identity differs from the freeze')
        if set(frozen['existing_controls'])!={'P0','P1','P2'}:
            raise ValueError('Only the three accepted archived controls can be reused')
        selected=set(REFINEMENT if conditions is None else conditions)
        if not selected or not selected<=set(REFINEMENT):
            raise ValueError('Invalid frozen refinement recovery subset')
        waves=[[tasks[key] for key in wave if key in selected] for wave in (('P3','P4'),('P5',))]
        plan=dict(campaign='prompt-utilization',cap_seconds=cap,reserve_seconds=600,
                  execution_id=execution_id,external_controls=frozen['existing_controls'],
                  waves=[wave for wave in waves if wave])
        preflight(plan,root,require_full_budget=False)
        return plan
    if compiled['unavailable']:
        raise ValueError('The frozen Prompt subset requires P0/P1/P2')
    tasks={task['condition']:task for task in compiled['tasks']}
    if set(tasks)!={'P0','P1','P2'}:
        raise ValueError('Unexpected Prompt conditions')
    for key,task in tasks.items():
        if task['forward_sha256']!=frozen['forward_sha256'][key]:
            raise ValueError('Materialized inputs do not match the frozen forward')
    p0=tasks['P0']
    admission=p0['cache_admission']
    if recovery:
        if admission['sha256']!=frozen['P0_cache']['sha256']:
            raise ValueError('Recovery requires the independently verified prior P0 object')
    else:
        cached=(root/admission['path']).resolve()
        if not cached.is_relative_to(root.resolve()) or hash_file(cached)!=admission['sha256']:
            raise ValueError('Expected the independently verified P0 cache')
    p0['expected_seconds']=180
    plan={'campaign':'prompt-utilization','cap_seconds':3600,'reserve_seconds':600,
          'execution_id':execution_id,'waves':[[tasks['P1'],tasks['P2']]]}
    if recovery:
        plan['external_p0']=admission
    else:
        plan['waves'].insert(0,[p0])
    preflight(plan,root)
    return plan


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('freeze',type=Path)
    parser.add_argument('root',type=Path)
    parser.add_argument('execution_id')
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    args.output.write_bytes(canonical(package(json.loads(args.freeze.read_bytes()),args.root,args.execution_id)))
