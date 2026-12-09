"""One frozen A1 task at a time, with verified input and restartable persistence."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

from worker_launch import MARKER, STAGES, instrument, sanitized_failure

CONDITIONS = ('A0','A1','A2','A3','A4','P0','P1','P2','P3','P4','P5')
ZERO = {'A0','P0'}
LINKED = {'A3','A4'}
REFINEMENT = ('P3','P4','P5')
ORACLE = LINKED | {'P1','P2',*REFINEMENT}
WORKER_ENUM = '{"prediction", "reviewed_prior_gt"}'
EXTENDED_ENUM = '{"prediction", "reviewed_prior_gt", "diagnostic_location", "diagnostic_target", "prompt_sphere", "prompt_target"}'
SOURCE_LABELS = {'A0':'zero','A1':'prediction','A2':'reviewed_prior_gt',
                 'A3':'diagnostic_location','A4':'diagnostic_target',
                 'P0':'zero','P1':'prompt_sphere',
                 **dict.fromkeys(('P2',*REFINEMENT),'prompt_target')}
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
                                'checkpoint_identity','source_identity','preprocessing','review_sha256','intake_sha256',
                                'dataset_manifest','split_sha256','preprocessed_worker_sha256','runtime_manifest_sha256')}
    identity['cache_admission']=task.get('cache_admission')
    identity['files']={k:v['sha256'] for k,v in files.items()}
    return digest(canonical(identity))


def forward_identity(task, resolved):
    import nibabel as nib
    import numpy as np
    prior='zero'
    if 'prior' in resolved:
        data=np.asarray(nib.load(resolved['prior']).dataobj,dtype=np.uint8)
        if data.any():
            prior=digest(canonical(list(data.shape))+np.ascontiguousarray(data).tobytes())
    files={k:task['files'][k]['sha256'] for k in (*MODALITIES,'history_T1c','run_config','epoch04','epoch06')}
    return digest(canonical({'inputs':files,'prior':prior,'runtime':task['runtime_manifest_sha256'],
                             'worker_semantics':task['files']['worker']['sha256'],
                             'preprocessing':task['preprocessing'],'visit':task['visit']}))


def result_keys(task):
    namespace='diagnostic-oracle' if task['condition'] in ORACLE else 'observational'
    prefix=f"a1/{namespace}/{task_identity(task)}"
    return prefix+'/native-logits.npz',prefix+'/receipt.json'


class ReviewNotAdmitted(ValueError):
    pass


def validate(task, directory):
    cond=task['condition']
    if cond not in CONDITIONS or task['history']!=SOURCE_LABELS[cond]:
        raise ValueError('Condition/history mismatch')
    if task['oracle']!=(cond in ORACLE) or task['previous_order']>=task['visit_order']:
        raise ValueError('Diagnostic flag or chronology mismatch')
    required=set(MODALITIES)|{'history_T1c','epoch04','epoch06','run_config','worker','intake','runtime_manifest'}
    if cond in LINKED:
        required.add('review')
    if cond not in ZERO:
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
    intake=json.loads(resolved['intake'].read_bytes())
    ids=('pair','patient','previous','visit','previous_order','visit_order','dataset_manifest','split_sha256')
    if (task['intake_sha256']!=task['files']['intake']['sha256']
        or intake.get('partition') not in ('train','validation_replay')
        or any(intake.get(k)!=task[k] for k in ids)
        or intake.get('history_patient')!=task['patient']):
        raise ValueError('Patient, chronology or source intake mismatch')
    for key in (*MODALITIES,'history_T1c','epoch04','epoch06','run_config','worker','runtime_manifest'):
        if intake['inputs'].get(key)!=task['files'][key]['sha256']:
            raise ValueError('Input was not admitted')
    if cond in LINKED:
        if task['review_sha256']!=task['files']['review']['sha256']:
            raise ReviewNotAdmitted('Reader receipt identity mismatch')
        review=json.loads(resolved['review'].read_bytes())
        links=review.get('accepted_links',[])
        if (any(review.get(k)!=task[k] for k in ('pair','patient','previous','visit'))
            or review.get('state')!='approved' or len(set(review.get('reader_ids',[])))!=2
            or not review.get('adjudicator') or not links
            or any(not isinstance(link,list) or len(link)!=2 or any(type(v) is not int or v<1 for v in link) for link in links)
            or any(len({link[i] for link in links})!=len(links) for i in (0,1))
            or review.get('approved_priors',{}).get(cond)!=task['files']['prior']['sha256']):
            raise ReviewNotAdmitted('Linked Oracle requires dual-reader, adjudicated one-to-one identities')
    elif task['review_sha256'] is not None:
        raise ValueError('Independent arm must use intake, not adjudication')
    if cond not in ZERO:
        prior=intake.get('priors',{}).get(cond,{})
        if prior.get('sha256')!=task['files']['prior']['sha256'] or prior.get('source')!=SOURCE_LABELS[cond]:
            raise ValueError('Prior origin or bytes not admitted')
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
    def __init__(self,grants,deadline=None):
        self.grants=grants
        self.deadline=deadline

    def timeout(self, seconds):
        if self.deadline is None:
            return seconds
        remaining=self.deadline-time.monotonic()
        if remaining<=0:
            raise TimeoutError('Execution deadline reached')
        return min(seconds,remaining)

    def get(self,key,path):
        import requests
        with requests.get(self.grants[key]['get'],stream=True,timeout=(self.timeout(15),self.timeout(30))) as response:
            if response.status_code==404:
                return False
            response.raise_for_status()
            with Path(path).open('wb') as stream:
                for block in response.iter_content(2**20):
                    self.timeout(1)
                    stream.write(block)
        return True

    def put(self,key,path):
        import requests
        with Path(path).open('rb') as stream:
            content=DeadlineUpload(stream,self)
            response=requests.put(self.grants[key]['put'],data=content,
                                  headers={'If-None-Match':'*'},timeout=(self.timeout(15),self.timeout(90)))
            if response.status_code!=412:
                response.raise_for_status()


class DeadlineUpload:
    def __init__(self,stream,store):
        self.stream=stream
        self.store=store

    def __len__(self):
        return os.fstat(self.stream.fileno()).st_size

    def read(self,size=-1):
        self.store.timeout(1)
        return self.stream.read(size)


def persist(store,key,output,work):
    store.put(key,output)
    recovered=work/'readback'
    if not store.get(key,recovered) or hash_file(recovered)!=hash_file(output):
        raise ValueError('Independent object readback did not match')


def intent_key(output_key):
    return output_key.rsplit('/',1)[0]+'/result-intent.json'


def run_task(task,directory,store,infer,dry=False,*,execution=None,recover_only=False):
    directory=Path(directory)
    files=validate(task,directory)
    key,receipt_key=result_keys(task)
    forward=forward_identity(task,files)
    if task.get('forward_sha256',forward)!=forward:
        raise ValueError('Forward identity mismatch')
    admission=task.get('cache_admission')
    identity=dict(identity=task_identity(task),object=key,forward_identity=forward,dry_run=dry,
                  cache_origin=admission,actual_forward=not dry and admission is None)
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        output=tmp/'result.npz'
        receipt=tmp/'receipt.json'
        committed=store.get(receipt_key,receipt)
        has_output=store.get(key,output)
        if committed or has_output:
            if not committed and (execution is None or not store.get(intent_key(key),receipt)):
                raise ValueError('Orphan output requires verified execution provenance')
            record=json.loads(receipt.read_bytes())
            fields=('identity','forward_identity','object','dry_run') if committed else tuple(identity)
            if (any(record.get(field)!=identity[field] for field in fields)
                    or not has_output or hash_file(output)!=record.get('sha256')):
                raise ValueError('Recovery identity or output content mismatch')
            if not committed and any(record.get(field)!=execution[field] for field in ('execution_id','source')):
                raise ValueError('Orphan output provenance mismatch')
            validate_result(output,files['T1c'])
            if not committed:
                persist(store,receipt_key,receipt,tmp)
            return 'reused'

        if recover_only:
            raise FileNotFoundError('No existing output to recover')
        if admission:
            path=(directory/admission['path']).resolve()
            if (not path.is_relative_to(directory.resolve()) or admission['forward_sha256']!=forward
                    or hash_file(path)!=admission['sha256'] or not admission.get('origin_receipt_sha256')
                    or not admission.get('origin_object')):
                raise ValueError('Legacy cache lacks an exact admitted identity')
            output=path
        else:
            infer(task,files,output,tmp)
        validate_result(output,files['T1c'])
        record=dict(identity,sha256=hash_file(output),**(execution or {}))
        receipt.write_bytes(canonical(record))
        if execution is not None:
            persist(store,intent_key(key),receipt,tmp)
        persist(store,key,output,tmp)
        persist(store,receipt_key,receipt,tmp)
        return 'committed'


class WorkerFailure(RuntimeError):
    def __init__(self, diagnostic):
        super().__init__('Frozen axial worker failed')
        self.diagnostic=diagnostic


def check_runtime(runtime_root, files):
    if not runtime_root.is_absolute() or runtime_root.resolve()!=runtime_root:
        raise ValueError('Require the explicit materialized runtime root')
    expected={'worker':runtime_root/'tools/met_seg/kit/member_worker.py',
              'run_config':runtime_root/'runs/v3_combined_070mm/run_config.json'}
    entries=json.loads(files['runtime_manifest'].read_bytes())
    admitted={(files['runtime_manifest'].parent/row['path']).resolve():row['sha256'] for row in entries}
    for name,path in expected.items():
        if path!=files[name] or admitted.get(path)!=hash_file(path):
            raise ValueError('Worker or run config is outside the content-verified runtime layout')
    for relative in ('research/evaluate.py','research/geometry.py','cloud/manifest.py'):
        path=runtime_root/relative
        if admitted.get(path)!=hash_file(path):
            raise ValueError('Missing frozen project dependency')


def infer_cuda(task,files,output,temp,gpu,timeout,*,runtime_root,event=None,device='cuda'):
    # Reuse the frozen Phase I worker loader and inference. Only provenance enum is extended.
    import shutil
    check_runtime(runtime_root,files)
    worker=files['worker']
    original=worker.read_text()
    needle=WORKER_ENUM
    if original.count(needle)!=1:
        raise ValueError('Frozen worker provenance hook differs')
    derived=original.replace(needle,EXTENDED_ENUM)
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
    if task['condition'] not in ZERO:
        import nibabel as nib
        import numpy as np
        prior_present=np.asarray(nib.load(files['prior']).dataobj).any()
    else:
        prior_present=False
    if prior_present:
        job.update(previous_mask=str(files['prior']),previous_mask_source=task['history'])
    job_path=temp/'job.json'
    job_path.write_bytes(canonical(job))
    if device not in ('cpu','cuda'):
        raise ValueError('Unknown device mode')
    derived=instrument(derived)
    env=dict(os.environ,METSEG_DEVICE=device,METSEG_GPU_INDEX=str(gpu),
             PYTHONPATH=str(runtime_root),METSEG_RUNTIME_ROOT=str(runtime_root),
             OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2')
    stage='runtime-ready'
    def emit(name, detail):
        if event:
            event(name,detail)
    emit(stage,{'worker_sha256':digest(derived.encode())})
    deadline=time.monotonic()+timeout
    stdout=temp/'worker.stdout'
    stderr=temp/'worker.stderr'
    with tempfile.NamedTemporaryFile(dir=worker.parent,prefix='_metseg_worker_',suffix='.py',mode='w') as adapter:
        adapter.write(derived)
        adapter.flush()
        with stdout.open('wb') as out, stderr.open('wb') as err, stdout.open('r') as progress:
            child=subprocess.Popen([sys.executable,'-B',adapter.name,str(job_path),'v3',str(output)],
                                    cwd=runtime_root,env=env,stdout=out,stderr=err)
            def drain():
                nonlocal stage
                for line in progress:
                    if line.startswith(MARKER):
                        row=json.loads(line.removeprefix(MARKER))
                        name=row.pop('stage')
                        if name not in STAGES or STAGES.index(name)!=STAGES.index(stage)+1:
                            raise ValueError('Worker produced out-of-sequence stage evidence')
                        stage=name
                        emit(name,row)
            try:
                while child.poll() is None and time.monotonic()<deadline:
                    drain()
                    time.sleep(.2)
                timed_out=child.poll() is None
            finally:
                if child.poll() is None:
                    child.kill()
                child.wait()
            drain()
    if timed_out or child.returncode or stage!='inference-complete':
        detail=sanitized_failure(stderr.read_text(errors='replace'),child.returncode,stage)
        detail['timeout']=timed_out
        raise WorkerFailure(detail)
