"""Bind a reviewed pair and local materialized inputs to five exact task identities."""
from pathlib import Path
import argparse
import json
from runner import CONDITIONS, SOURCE_LABELS, canonical, hash_file, digest, result_keys, validate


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
    before='{"prediction", "reviewed_prior_gt"}'
    after='{"prediction", "reviewed_prior_gt", "diagnostic_location", "diagnostic_target"}'
    if original.count(before)!=1:
        raise ValueError('Unsupported worker source')
    common.update(checkpoint_identity=digest(canonical([entries[k]['sha256'] for k in ('epoch04','epoch06')])),
        review_sha256=entries['review']['sha256'],runtime_manifest_sha256=entries['runtime_manifest']['sha256'],
        preprocessed_worker_sha256=digest(original.replace(before,after).encode()),
        preprocessing={'precision':'fp32','run_config':entries['run_config']['sha256'],
                       'member':'v3','epochs':[4,6],'tta':4,'reference':'T1c'})
    for key in (*MODALITIES,'history_T1c','worker','run_config','epoch04','epoch06'):
        if entries[key]['sha256']!=pair['expected_sha256'][key]:
            raise ValueError(f'Preapproved identity differs: {key}')
    base_files={k:v for k,v in entries.items() if k not in CONDITIONS}
    tasks=[]
    for c in CONDITIONS:
        files=dict(base_files)
        if c!='A0':
            files['prior']=entries[c]
        task=dict(**common,files=files,condition=c,history=SOURCE_LABELS[c],oracle=c in ('A3','A4'),
                  expected_seconds=pair['estimated_seconds'])
        validate(task,root)
        task['result_object'],task['recovery_object']=result_keys(task)
        tasks.append(task)
    return tasks


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('pair',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    a.output.write_bytes(canonical(freeze(json.loads(a.pair.read_bytes()),a.pair.resolve().parent)))
