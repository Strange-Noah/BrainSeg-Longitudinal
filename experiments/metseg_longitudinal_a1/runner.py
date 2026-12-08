"""One frozen A1 task at a time, with verified input and restartable persistence."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

CONDITIONS = ('A0','A1','A2','A3','A4')
SOURCE_LABELS = {'A0':'zero','A1':'prediction','A2':'reviewed_prior_gt',
                 'A3':'diagnostic_location','A4':'diagnostic_target'}
MODALITIES = ('T1','T1c','T2','FLAIR')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def hash_file(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':')).encode()


def binary_geometry(mask, image):
    import nibabel as nib
    import numpy as np
    a,b=nib.load(mask),nib.load(image)
    if a.shape != b.shape or not np.allclose(a.affine,b.affine,atol=1e-5,rtol=0):
        raise ValueError('History mask must already occupy the native current T1c grid')
    if not np.isin(np.asarray(a.dataobj),(0,1)).all():
        raise ValueError('Prior must be binary')


def task_identity(task):
    files=task['files']
    for value in files.values():
        if not re.fullmatch('[a-f0-9]{64}',value['sha256']):
            raise ValueError('Invalid input hash')
    identity={k:task[k] for k in ('pair','patient','visit','previous','condition','history',
                                'checkpoint_identity','source_identity','preprocessing','review_sha256',
                                'dataset_manifest','split_sha256','preprocessed_worker_sha256','runtime_manifest_sha256')}
    identity['files']={k:v['sha256'] for k,v in files.items()}
    return digest(canonical(identity))


def result_keys(task):
    namespace='diagnostic-oracle' if task['condition'] in ('A3','A4') else 'observational'
    prefix=f"a1/{namespace}/{task_identity(task)}"
    return prefix+'/native-logits.npz',prefix+'/receipt.json'


def validate(task, directory):
    cond=task['condition']
    if cond not in CONDITIONS or task['history']!=SOURCE_LABELS[cond]:
        raise ValueError('Condition/history mismatch')
    if task['oracle']!=(cond in ('A3','A4')) or task['previous_order']>=task['visit_order']:
        raise ValueError('Diagnostic flag or chronology mismatch')
    required=set(MODALITIES)|{'history_T1c','epoch04','epoch06','run_config','worker','review','runtime_manifest'}
    if cond!='A0':
        required.add('prior')
    if set(task['files'])!=required:
        raise ValueError('Unexpected or missing input')
    resolved={}
    for name,obj in task['files'].items():
        path=(directory/obj['path']).resolve()
        if not path.is_relative_to(directory.resolve()) or hash_file(path)!=obj['sha256']:
            raise ValueError(f'Input identity mismatch: {name}')
        resolved[name]=path
    if task['runtime_manifest_sha256']!=task['files']['runtime_manifest']['sha256']:
        raise ValueError('Runtime manifest identity mismatch')
    for entry in json.loads(resolved['runtime_manifest'].read_bytes()):
        runtime_path=(directory/entry['path']).resolve()
        if not runtime_path.is_relative_to(directory.resolve()) or hash_file(runtime_path)!=entry['sha256']:
            raise ValueError('Materialized runtime does not match its frozen manifest')
    if task['review_sha256']!=task['files']['review']['sha256']:
        raise ValueError('Reader receipt identity mismatch')
    review=json.loads(resolved['review'].read_bytes())
    if (review['pair'],review['patient'],review['previous'],review['visit'])!=(
            task['pair'],task['patient'],task['previous'],task['visit']):
        raise ValueError('Reader receipt belongs to a different pair')
    if review.get('state')!='approved' or len(set(review.get('reader_ids',[])))!=2:
        raise ValueError('Two independent reader records are required')
    if cond!='A0' and review.get('approved_priors',{}).get(cond)!=task['files']['prior']['sha256']:
        raise ValueError('Prior hash not bound to adjudication and preparation receipt')
    if task['oracle'] and (not review.get('accepted_links') or not review.get('adjudicator')):
        raise ValueError('Oracle requires adjudicated stable identities')
    if cond!='A0':
        binary_geometry(resolved['prior'],resolved['T1c'])
    return resolved


def validate_result(path, reference):
    import nibabel as nib
    import numpy as np
    ref=nib.load(reference)
    with np.load(path,allow_pickle=False) as d:
        values,positions=d['logit'],d['pos']
        if (tuple(d['shape'])!=ref.shape or not np.allclose(d['affine'],ref.affine,rtol=0,atol=1e-5)
            or not len(positions) or positions.ndim!=1 or values.shape!=positions.shape
            or not np.issubdtype(positions.dtype,np.integer) or positions[0]<0
            or positions[-1]>=np.prod(ref.shape) or (positions[1:]<=positions[:-1]).any()
            or not np.isfinite(values).all()):
            raise ValueError('Invalid probability support, logits or native geometry')


class DirectoryStore:
    """Local dry-run store. Production uses task-specific presigned object grants."""
    def __init__(self, root):
        self.root=Path(root)

    def get(self,key,path):
        import shutil
        obj=self.root/key
        if not obj.exists():
            return False
        shutil.copyfile(obj,path)
        return True

    def put(self,key,path):
        import shutil
        obj=self.root/key
        obj.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=obj.parent) as pending:
            with Path(path).open('rb') as stream:
                shutil.copyfileobj(stream,pending)
            pending.flush()
            try:
                os.link(pending.name,obj)
            except FileExistsError:
                pass


class GrantedStore:
    def __init__(self,grants):
        self.grants=grants

    def get(self,key,path):
        import requests
        with requests.get(self.grants[key]['get'],stream=True,timeout=(15,90)) as response:
            if response.status_code==404:
                return False
            response.raise_for_status()
            with Path(path).open('wb') as stream:
                for block in response.iter_content(2**20):
                    stream.write(block)
        return True

    def put(self,key,path):
        import requests
        with Path(path).open('rb') as stream:
            response=requests.put(self.grants[key]['put'],data=stream,
                                  headers={'If-None-Match':'*'},timeout=(15,180))
            if response.status_code!=412:
                response.raise_for_status()


def persist(store,key,output,work):
    store.put(key,output)
    recovered=work/'readback'
    if not store.get(key,recovered) or hash_file(recovered)!=hash_file(output):
        raise ValueError('Independent object readback did not match')


def run_task(task,directory,store,infer,dry=False):
    directory=Path(directory)
    files=validate(task,directory)
    key,receipt_key=result_keys(task)
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        output=tmp/'result.npz'
        receipt=tmp/'receipt.json'
        already=store.get(receipt_key,receipt)
        if already:
            record=json.loads(receipt.read_bytes())
            if (record['identity']!=task_identity(task) or record['object']!=key or record['dry_run']!=dry
                or not store.get(key,output) or hash_file(output)!=record['sha256']):
                raise ValueError('Recovery identity mismatch')
        else:
            # Recompute if a previous upload has no independent verification receipt.
            infer(task,files,output,tmp)
            validate_result(output,files['T1c'])
            persist(store,key,output,tmp)
        validate_result(output,files['T1c'])
        if not already:
            receipt.write_bytes(canonical(dict(identity=task_identity(task),object=key,
                               sha256=hash_file(output),dry_run=dry)))
            persist(store,receipt_key,receipt,tmp)
        return 'reused' if already else 'committed'


def infer_cuda(task,files,output,temp,gpu,timeout):
    # Reuse the frozen Phase I worker loader and inference. Only provenance enum is extended.
    import shutil
    worker=files['worker']
    original=worker.read_text()
    needle='{"prediction", "reviewed_prior_gt"}'
    if original.count(needle)!=1:
        raise ValueError('Frozen worker provenance hook differs')
    derived=original.replace(needle,'{"prediction", "reviewed_prior_gt", "diagnostic_location", "diagnostic_target"}')
    if digest(derived.encode())!=task['preprocessed_worker_sha256']:
        raise ValueError('Derived worker identity mismatch')
    run=temp/'runs'/'v3_combined_070mm'
    run.mkdir(parents=True)
    shutil.copyfile(files['run_config'],run/'run_config.json')
    for num in ('04','06'):
        epoch=run/f'epoch_{num}'
        epoch.mkdir()
        (epoch/'checkpoint.pth').symlink_to(files[f'epoch{num}'])
    job=dict(patient_id=task['patient'],exam_id=task['visit'],previous_exam_id=task['previous'],
             previous_patient_id=task['patient'],paths={k:str(files[k]) for k in MODALITIES},
             previous_t1c=str(files['history_T1c']),runs=str(run.parent),precision='fp32',probe=False)
    if task['condition']!='A0':
        job.update(previous_mask=str(files['prior']),previous_mask_source=task['history'])
    job_path=temp/'job.json'
    job_path.write_bytes(canonical(job))
    env=dict(os.environ,METSEG_DEVICE='cuda',METSEG_GPU_INDEX=str(gpu))
    env['PYTHONPATH']=str(worker.parents[2]) + os.pathsep + env.get('PYTHONPATH','')
    with tempfile.NamedTemporaryFile(dir=worker.parent,suffix='.py',mode='w') as adapter:
        adapter.write(derived)
        adapter.flush()
        result=subprocess.run([sys.executable,'-B',adapter.name,str(job_path),'v3',str(output)],
                       cwd=worker.parent.parent,env=env,timeout=timeout,capture_output=True)
        if result.returncode:
            raise RuntimeError('Frozen axial worker failed')

