"""Trusted launcher, invoked with an owner-authorized immutable lease on the control plane."""
import argparse
import json
from pathlib import Path
import subprocess
import time

from runner import canonical, hash_file


def dispatch(lease, folder, claim, submit=subprocess.check_output):
    plan=folder/'plan.json'
    meta_path=folder/'kernel-metadata.json'
    meta=json.loads(meta_path.read_bytes())
    entry=(folder/meta['code_file']).resolve()
    if not entry.is_relative_to(folder.resolve()):
        raise ValueError('Entry must be inside the launch package')
    cap=lease['authorized_wall_seconds']
    spec=json.loads(plan.read_bytes())
    recovery=spec.get('attempt')=='recovery'
    if recovery and (spec.get('execution_id')!=lease.get('execution_id')
                     or not spec['execution_id'] or spec['execution_id']==lease.get('previous_execution_id')
                     or lease.get('previous_gpu_released') is not True):
        raise ValueError('Recovery requires a new execution and prior Interactive release evidence')
    if recovery and (spec.get('expires')!=lease.get('expires')
                     or not isinstance(spec.get('expires'),int)
                     or spec['expires']-time.time()<cap+300):
        raise ValueError('Object authorization does not cover the execution and closure')
    if (lease['authorized'] is not True or not 0<cap<=3600 or not 2*cap<=lease['device_seconds']<=7200
        or spec.get('campaign')!='prompt-utilization' or spec['cap_seconds']!=cap
        or hash_file(plan)!=lease['plan_sha256'] or hash_file(meta_path)!=lease['metadata_sha256']
        or meta['id']!=lease['notebook'] or meta['is_private'] is not True or meta['enable_gpu'] is not True
        or hash_file(entry)!=lease['entry_sha256']):
        raise ValueError('Exact package, private notebook and one-session budget required')
    claim('prompt-utilization/submit.claim',canonical({'notebook':meta['id'],'plan':lease['plan_sha256']}))
    # The immutable claim precedes the provider call. Ambiguous acknowledgment is reconciled
    # by checking the receipt and provider state, never by sending a second push.
    return submit(['kaggle','kernels','push','-p',str(folder),'-t',str(cap),'--accelerator','NvidiaTeslaT4'])


def cloud_claim(prefix):
    import boto3
    import os
    endpoint=os.environ['R2_ENDPOINT_URL']
    bucket=os.environ['R2_OUTPUT_BUCKET']
    region=os.environ.get('R2_REGION','auto')
    s=boto3.client('s3',endpoint_url=endpoint,region_name=region)
    def claim(key,payload):
        s.put_object(Bucket=bucket,Key=f'{prefix}/{key}',Body=payload,IfNoneMatch='*')
        with s.get_object(Bucket=bucket,Key=f'{prefix}/{key}')['Body'] as response:
            if response.read()!=payload:
                raise RuntimeError('Launch claim readback mismatch')
    return claim


if __name__=='__main__':
    import os
    p=argparse.ArgumentParser()
    p.add_argument('lease',type=Path)
    p.add_argument('folder',type=Path)
    args=p.parse_args()
    if hash_file(args.lease)!=os.environ.get('METSEG_PROMPT_OWNER_LEASE_SHA256'):
        raise SystemExit('Trusted executor has no exact authorization')
    lease=json.loads(args.lease.read_bytes())
    dispatch(lease,args.folder,cloud_claim(os.environ['METSEG_PROMPT_AUTHORIZED_PREFIX']))
