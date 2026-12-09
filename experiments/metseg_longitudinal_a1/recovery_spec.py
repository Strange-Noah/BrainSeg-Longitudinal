"""Provide exact object keys for the existing private short-grant publisher."""
import argparse
import json
from pathlib import Path

from runner import canonical, digest, intent_key, result_keys, task_identity
from worker_launch import STAGES


def spec(frozen, plan, readiness_prefix):
    execution=plan['execution_id']
    waves=plan['waves']
    refined=frozen.get('experiment')=='prompt-refinement'
    conditions=[['P3','P4'],['P5']] if refined else [['P1','P2']]
    selected={task['condition'] for wave in waves for task in wave}
    expected=[[key for key in wave if key in selected] for wave in conditions]
    if [[task['condition'] for task in wave] for wave in waves]!=[wave for wave in expected if wave]:
        raise ValueError('Unexpected Prompt wave assignment')
    if refined and not frozen.get('shared_prefix'):
        raise ValueError('Refinement must name the original shared runtime')
    shared=frozen['shared_prefix'] if refined else readiness_prefix
    control=f'prompt-control/{execution}'
    sources={}
    for key in ('T1','T1c','T2','FLAIR','history_T1c','epoch04','epoch06'):
        sources[frozen['pair_contract']['input_paths'][key]]=frozen['input_objects'][key]
    for key in (k for wave in conditions for k in wave):
        sources[f'{key}.nii.gz']={'key':f'{readiness_prefix}/diagnostic-oracle/{key}.nii.gz',
                                 'sha256':frozen['input_objects'][key]['sha256']}
    sources['runtime.tar.gz']=frozen['source_bundle']
    sources['runtime_manifest.json']={'key':f'{shared}/private/runtime_manifest.json',
                                      'sha256':frozen['runtime_manifest_sha256']}
    intake=frozen['pair_contract']['input_paths']['intake']
    sources[intake]={'key':f'{readiness_prefix}/private/{intake}',
                            'sha256':waves[0][0]['intake_sha256']}
    results={}
    grant_keys=[f'{control}/{phase}.json' for phase in ('session-claim','gpu-ready','terminal')]
    for task in (task for wave in waves for task in wave):
        condition=task['condition']
        if task['forward_sha256']!=frozen['forward_sha256'][condition]:
            raise ValueError('A recovery task changes the frozen model input')
        results[condition]=list(result_keys(task))
        grant_keys.extend((*results[condition],intent_key(results[condition][0])))
        for phase in ('task-admitted',*STAGES,'result-committed','failed'):
            grant_keys.append(f'{control}/{task_identity(task)}/{phase}.json')
    return {'execution_id':execution,'cap_seconds':plan['cap_seconds'],
            'recovery_plan_sha256':digest(canonical(plan)),'input_objects':sources,
            'output_keys':grant_keys,'result_keys':results,**({'conditions':list(results)} if refined else {})}


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('freeze',type=Path)
    p.add_argument('plan',type=Path)
    p.add_argument('readiness_prefix')
    p.add_argument('output',type=Path)
    args=p.parse_args()
    raw=args.freeze.read_bytes()
    result=spec(json.loads(raw),json.loads(args.plan.read_bytes()),args.readiness_prefix)
    result['input_objects']['EXECUTION_FREEZE.json']={
        'key':f'{args.readiness_prefix}/private/EXECUTION_FREEZE.json','sha256':digest(raw)}
    args.output.write_bytes(canonical(result))
