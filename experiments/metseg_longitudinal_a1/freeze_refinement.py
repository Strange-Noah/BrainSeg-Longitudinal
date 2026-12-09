"""Freeze P3–P5 while binding P0–P2 to existing audited results."""
import argparse
import json
from pathlib import Path

from freeze import freeze
from package_prompt import package
from recovery_spec import spec
from runner import REFINEMENT, SOURCE_LABELS, canonical, digest, hash_file


def build(original, accepted, root, execution_id, shared_prefix, refinement_prefix):
    geometry=json.loads((root/'REFINEMENT_GEOMETRY_PRIVATE.json').read_bytes())
    frozen=dict(original,experiment='prompt-refinement',shared_prefix=shared_prefix)
    pair=dict(original['pair_contract'])
    pair['conditions']=list(REFINEMENT)
    pair['cache_admissions']={}
    pair['input_paths']={k:v for k,v in pair['input_paths'].items() if k not in ('P1','P2')}
    pair['input_paths'].update({k:f'{k}.nii.gz' for k in REFINEMENT})
    intake=json.loads((root/'INTAKE.json').read_bytes())
    intake['priors']={}
    for arm in REFINEMENT:
        sha=hash_file(root/f'{arm}.nii.gz')
        if sha!=geometry[arm]['sha256']:
            raise ValueError('Refinement mask differs from the geometry receipt')
        intake['priors'][arm]={'sha256':sha,'source':SOURCE_LABELS[arm]}
    (root/'INTAKE_REFINEMENT.json').write_bytes(canonical(intake))
    pair['input_paths']['intake']='INTAKE_REFINEMENT.json'
    frozen['pair_contract']=pair
    freeze_rows=freeze(pair,root)
    frozen['forward_sha256']={row['condition']:row['forward_sha256'] for row in freeze_rows['tasks']}
    frozen['input_objects']={**{k:v for k,v in original['input_objects'].items() if k not in ('P1','P2')},
                             **{k:{'sha256':geometry[k]['sha256']} for k in REFINEMENT}}
    controls=accepted['receipts']
    if accepted['events']['terminal']['status']!='complete' or set(controls)!={'P0','P1','P2'}:
        raise ValueError('Expected the original verified P01 three-arm control set')
    frozen['existing_controls']={}
    for key,receipt in controls.items():
        if not receipt['independent_readback'] or receipt['forward_identity']!=original['forward_sha256'][key]:
            raise ValueError('Frozen control provenance mismatch')
        frozen['existing_controls'][key]={k:receipt[k] for k in ('sha256','forward_identity','object')}
    if set(frozen['forward_sha256'].values()) & set(original['forward_sha256'].values()):
        raise ValueError('New arm unexpectedly duplicates a frozen model input')
    plan=package(frozen,root,execution_id,recovery=True)
    launch=spec(frozen,plan,refinement_prefix)
    raw=canonical(frozen)
    launch['input_objects']['EXECUTION_FREEZE.json']={
        'key':f'{refinement_prefix}/private/EXECUTION_FREEZE.json','sha256':digest(raw)}
    (root/'EXECUTION_FREEZE.json').write_bytes(raw)
    (root/'PLAN.json').write_bytes(canonical(plan))
    (root/'STAGING_SPEC.json').write_bytes(canonical(launch))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('original',type=Path)
    p.add_argument('accepted',type=Path)
    p.add_argument('root',type=Path)
    p.add_argument('execution_id')
    p.add_argument('shared_prefix')
    p.add_argument('refinement_prefix')
    a=p.parse_args()
    build(json.loads(a.original.read_bytes()),json.loads(a.accepted.read_bytes()),
          a.root,a.execution_id,a.shared_prefix,a.refinement_prefix)
