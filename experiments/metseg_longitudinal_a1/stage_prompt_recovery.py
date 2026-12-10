"""Build the private Kaggle package with existing short-object authorization."""
import argparse
import base64
import json
import os
from pathlib import Path
import time

from runner import canonical, digest, hash_file

CONTROL=('runner.py','worker_launch.py','session.py','freeze.py','package_prompt.py')


def make_package(spec,source,root,notebook,read_grant,write_grant,expires,*,diagnostic=None,mode='gpu'):
    if expires-time.time()<spec['cap_seconds']+300:
        raise ValueError('Object authorization does not cover the execution and closure')
    if mode not in ('cpu','gpu') or (mode=='cpu' and not diagnostic):
        raise ValueError('CPU publication requires the independent diagnostic startup cell')
    dataset=f'{notebook}-input'
    source_files={name:base64.b64encode(Path(__file__).with_name(name).read_bytes()).decode() for name in CONTROL}
    kernel=root/'kernel'
    inputs=root/'dataset'
    kernel.mkdir(parents=True,exist_ok=False,mode=0o700)
    inputs.mkdir(mode=0o700)
    envelope=dict(execution_id=spec['execution_id'],source=source,expires=expires,
                  cap_seconds=spec['cap_seconds'],recovery_plan_sha256=spec['recovery_plan_sha256'],
                  inputs={k:read_grant(v) for k,v in spec['input_objects'].items()},
                  output_grants={k:write_grant(k) for k in spec['output_keys']},
                  result_keys=spec['result_keys'],source_files=source_files,
                  **({'conditions':spec['conditions']} if 'conditions' in spec else {}))
    raw=canonical(envelope)
    (inputs/'prompt-task.json').write_bytes(raw)
    (inputs/'prompt-task.json').chmod(0o600)
    (inputs/'dataset-metadata.json').write_bytes(canonical({'id':dataset,'title':'MetSeg P01 Recovery Inputs',
                                                           'licenses':[{'name':'unknown'}]}))
    entry=kernel/'prompt.ipynb'
    bootstrap=Path(__file__).with_name('prompt_bootstrap.py').read_text()
    code=f'ENVELOPE_HASH={digest(raw)!r}\nBOOT_MODE={mode!r}\n'+bootstrap
    cells=[]
    if diagnostic:
        probe=Path(__file__).with_name('prompt_start_probe.py').read_text()
        header=(f'PROBE_SLOTS={diagnostic!r}\nPROBE_MODE={mode!r}\n'
                f'PROBE_EXECUTION={spec["execution_id"]!r}\n')
        cells.append(header+probe)
    cells.append(code)
    for body in cells:
        compile(body,entry.name,'exec')
    entry.write_bytes(canonical({'cells':[{'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],
                                         'source':body.splitlines(keepends=True)} for body in cells],
        'metadata':{'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}},
        'nbformat':4,'nbformat_minor':4}))
    metadata=kernel/'kernel-metadata.json'
    metadata.write_bytes(canonical({'id':notebook,'title':notebook.split('/')[-1],'code_file':entry.name,
                    'language':'python','kernel_type':'notebook','is_private':True,'enable_gpu':mode=='gpu',
                    'enable_tpu':False,'enable_internet':True,'dataset_sources':[dataset]}))
    plan=kernel/'plan.json'
    plan.write_bytes(canonical({'attempt':'recovery','campaign':'prompt-utilization','cap_seconds':spec['cap_seconds'],
                   'expires':expires,
                   'execution_id':spec['execution_id'],'envelope_sha256':digest(raw)}))
    return {'execution_id':spec['execution_id'],'notebook':notebook,'dataset':dataset,
            'envelope_sha256':digest(raw),'entry_sha256':hash_file(entry),'metadata_sha256':hash_file(metadata),
            'plan_sha256':hash_file(plan),'expires':expires,'source':source}


def main():
    import boto3
    p=argparse.ArgumentParser()
    p.add_argument('spec',type=Path)
    p.add_argument('source')
    p.add_argument('notebook')
    p.add_argument('root',type=Path)
    args=p.parse_args()
    spec=json.loads(args.spec.read_bytes())
    bucket=os.environ['R2_OUTPUT_BUCKET']
    prefix=os.environ['METSEG_PROMPT_AUTHORIZED_PREFIX']
    cloud=boto3.client('s3',endpoint_url=os.environ['R2_ENDPOINT_URL'],
                       region_name=os.environ.get('R2_REGION','auto'))
    lease=14400

    def read(item):
        params={'Bucket':bucket,'Key':item['key']}
        head=cloud.head_object(**params)
        size=head['ContentLength']
        if item.get('size',size)!=size or head['Metadata'].get('sha256',item['sha256'])!=item['sha256']:
            raise ValueError('Read grant target differs from freeze')
        return dict(sha256=item['sha256'],size=size,
                    get=cloud.generate_presigned_url('get_object',Params=params,ExpiresIn=lease))

    def write(key):
        params={'Bucket':bucket,'Key':f'{prefix}/{key}'}
        return dict(get=cloud.generate_presigned_url('get_object',Params=params,ExpiresIn=lease),
                    put=cloud.generate_presigned_url('put_object',Params={**params,'IfNoneMatch':'*'},ExpiresIn=lease))

    result=make_package(spec,args.source,args.root,args.notebook,read,write,int(time.time())+lease)
    (args.root/'staged.json').write_bytes(canonical(result))


if __name__=='__main__':
    main()
