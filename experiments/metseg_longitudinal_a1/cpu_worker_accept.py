"""Run the genuine frozen worker on compact, nonpatient MRI with both real checkpoints."""
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

import nibabel as nib
import numpy as np
from scipy import ndimage

from runner import (digest, EXTENDED_ENUM, hash_file, infer_cuda, MODALITIES,
                    SOURCE_LABELS, validate_result, WorkerFailure, WORKER_ENUM)


def synthetic_inputs(root, condition):
    affine=np.diag([.9375,.9375,1.,1.])
    x,y,z=np.indices((48,48,7))
    tissue=(x-24)**2+(y-24)**2+((z-3)*3)**2<18**2
    lesion=(x-26)**2+(y-23)**2+(z-3)**2<5
    if condition=='P2':
        lesion=(x-26)**2+2*(y-23)**2+(z-3)**2<14
    prior=lesion
    if condition=='P3':
        prior=ndimage.binary_erosion(lesion)
    elif condition=='P4':
        prior=ndimage.binary_dilation(lesion)
    elif condition=='P5':
        prior=ndimage.shift(lesion,(2,0,0),order=0)
    inputs=root/'inputs'
    inputs.mkdir(exist_ok=True)
    files={}
    for i,name in enumerate((*MODALITIES,'history_T1c','prior')):
        path=inputs/f'{condition}-{name}.nii.gz'
        values=prior.astype('uint8') if name=='prior' else np.where(
            tissue,80 + i + x*.7 + y*.3 + z + (10+i)*lesion,0).astype('float32')
        image=nib.Nifti1Image(values,affine)
        image.header.set_xyzt_units('mm')
        nib.save(image,path)
        files[name]=path
    return files


def main(root,output,conditions=('P1','P2')):
    runtime=(root/'runtime').resolve()
    manifest=root/'runtime_manifest.json'
    for row in json.loads(manifest.read_bytes()):
        path=(root/row['path']).resolve()
        if not path.is_relative_to(runtime) or hash_file(path)!=row['sha256']:
            raise ValueError('CPU runtime content mismatch')
    worker=runtime/'tools/met_seg/kit/member_worker.py'
    cfg=runtime/'runs/v3_combined_070mm/run_config.json'
    weights={k:root/'inputs'/f'{k}.pth' for k in ('epoch04','epoch06')}
    expected=json.loads((root/'EXECUTION_FREEZE.json').read_bytes())['model']
    for key,path in {**weights,'run_config':cfg}.items():
        if hash_file(path)!=expected[key]:
            raise ValueError('CPU checkpoint identity mismatch')
    evidence={}
    for condition in conditions:
        files={**synthetic_inputs(root,condition),**weights,'worker':worker,'run_config':cfg,
               'runtime_manifest':manifest}
        task={'patient':'cpu-fixture','visit':'fixture-0002','previous':'fixture-0001',
              'preprocessed_worker_sha256':digest(worker.read_text().replace(WORKER_ENUM,EXTENDED_ENUM).encode()),
              'history':SOURCE_LABELS[condition],'condition':condition}
        stages=[]
        def event(name,detail):
            stages.append({'stage':name,**detail})
        start=time.monotonic()
        with tempfile.TemporaryDirectory(dir=root) as temp:
            out=Path(temp)/'native-logits.npz'
            try:
                infer_cuda(task,files,out,Path(temp),0,180,runtime_root=runtime,event=event,device='cpu')
            except WorkerFailure as exc:
                raise RuntimeError(json.dumps(exc.diagnostic)) from exc
            validate_result(out,files['T1c'])
            with np.load(out,allow_pickle=False) as z:
                assert z['device'].item()=='cpu' and z['precision'].item()=='fp32'
                evidence[condition]=dict(stages=stages,wall_seconds=time.monotonic()-start,
                    shape=z['shape'].tolist(),affine=z['affine'].tolist(),support_n=int(z['pos'].size),
                    logit_min=float(z['logit'].min()),logit_max=float(z['logit'].max()),
                    sha256=hash_file(out))
    output.write_text(json.dumps(evidence,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--condition',action='append',choices=('P1','P2','P3','P4','P5'))
    args=p.parse_args()
    main(args.root.resolve(),args.output,args.condition or ('P1','P2'))
