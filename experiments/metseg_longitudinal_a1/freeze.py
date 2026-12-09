"""Bind admitted condition subsets to exact tasks and optional cache provenance."""
from pathlib import Path
import argparse
import json
from runner import REFINEMENT, ReviewNotAdmitted, CONDITIONS, SOURCE_LABELS, ZERO, ORACLE, LINKED, WORKER_ENUM, EXTENDED_ENUM, forward_identity, canonical, hash_file, digest, result_keys, validate


def freeze(pair,root):
    from runner import MODALITIES
    if pair['partition'] not in ('train','validation_replay'):
        raise ValueError('Only the approved development/replay partitions are eligible')
    root=root.resolve()
    entries={}
    for key,path in pair['input_paths'].items():
        path=(root/path).resolve()
        entries[key]={'path':str(path.relative_to(root)),'sha256':hash_file(path)}
    common={k:pair[k] for k in ('pair','patient','visit','previous','visit_order','previous_order',
                                'source_identity','dataset_manifest','split_sha256')}
    original=(root/entries['worker']['path']).read_text()
    before,after=WORKER_ENUM,EXTENDED_ENUM
    if original.count(before)!=1:
        raise ValueError('Unsupported worker source')
    common.update(checkpoint_identity=digest(canonical([entries[k]['sha256'] for k in ('epoch04','epoch06')])),
        intake_sha256=entries['intake']['sha256'],runtime_manifest_sha256=entries['runtime_manifest']['sha256'],
        preprocessed_worker_sha256=digest(original.replace(before,after).encode()),
        preprocessing={'precision':'fp32','run_config':entries['run_config']['sha256'],
                       'member':'v3','epochs':[4,6],'tta':4,'reference':'T1c'})
    for key in (*MODALITIES,'history_T1c','worker','run_config','epoch04','epoch06','runtime_manifest'):
        if entries[key]['sha256']!=pair['expected_sha256'][key]:
            raise ValueError(f'Preapproved identity differs: {key}')
    base_files={k:v for k,v in entries.items() if k not in CONDITIONS}
    tasks=[]; unavailable={}
    requested=pair.get('conditions',tuple(c for c in CONDITIONS if c not in REFINEMENT))
    if len(set(requested))!=len(requested) or set(requested)-set(CONDITIONS):
        raise ValueError('Invalid requested conditions')
    for c in requested:
        files={k:v for k,v in base_files.items() if k!='review' or c in LINKED}
        missing=[k for k in ([c] if c not in ZERO else [])+(['review'] if c in LINKED else []) if k not in entries]
        if missing:
            unavailable[c]='Missing required condition material'
            continue
        if c not in ZERO:
            files['prior']=entries[c]
        task=dict(**common,files=files,condition=c,history=SOURCE_LABELS[c],oracle=c in ORACLE,
                  review_sha256=entries['review']['sha256'] if c in LINKED else None,
                  expected_seconds=pair['estimated_seconds'])
        try:
            resolved=validate(task,root)
        except ReviewNotAdmitted:
            unavailable[c]='Linked Oracle review is incomplete or not admitted'
            continue
        task['forward_sha256']=forward_identity(task,resolved)
        admitted=pair.get('cache_admissions',{}).get(c)
        if admitted:
            if admitted['forward_sha256']!=task['forward_sha256']:
                raise ValueError('Cache admission is for a different model input')
            task['cache_admission']=admitted
        task['result_object'],task['recovery_object']=result_keys(task)
        tasks.append(task)
    return {'tasks':tasks,'unavailable':unavailable}


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('pair',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    a.output.write_bytes(canonical(freeze(json.loads(a.pair.read_bytes()),a.pair.resolve().parent)))
