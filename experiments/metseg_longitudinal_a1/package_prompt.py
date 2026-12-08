"""Build the exact Prompt session plan from admitted R2 inputs materialized by the dispatcher."""
import argparse
import json
from pathlib import Path

from freeze import freeze
from runner import canonical, hash_file
from session import preflight


def package(frozen, root, execution_id):
    pair=frozen['pair_contract']
    compiled=freeze(pair,root)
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
    cached=(root/admission['path']).resolve()
    if not cached.is_relative_to(root.resolve()) or hash_file(cached)!=admission['sha256']:
        raise ValueError('Expected the independently verified P0 cache')
    p0['expected_seconds']=180
    plan={'campaign':'prompt-utilization','cap_seconds':3600,'reserve_seconds':600,
          'execution_id':execution_id,'waves':[[p0],[tasks['P1'],tasks['P2']]]}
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
