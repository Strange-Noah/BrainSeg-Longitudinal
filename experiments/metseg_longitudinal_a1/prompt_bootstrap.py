import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import os
import subprocess
import sys
import tarfile
import time

started=time.time()
work=Path('/tmp/metseg-prompt')
work.mkdir(mode=0o700)
input_file,=Path('/kaggle/input').rglob('prompt-task.json')
def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
if sha(input_file)!=ENVELOPE_HASH:
    raise RuntimeError('Mounted envelope does not match admitted SHA-256')
envelope=json.loads(input_file.read_bytes())
cap=envelope['cap_seconds']
if not 0<cap<=3600:
    raise RuntimeError('Invalid session budget')
if envelope['expires']-started < cap+300:
    raise RuntimeError('Input object leases do not cover the session')
src=work/'control'
src.mkdir()
for name,encoded in envelope['source_files'].items():
    (src/name).write_bytes(base64.b64decode(encoded))
sys.path.insert(0,str(src))
from package_prompt import package
from runner import GrantedStore, canonical, digest, persist, result_keys
from session import receipted_session

store=GrantedStore(envelope['output_grants'])
session_key=f"prompt-control/{envelope['execution_id']}"
def startup_event(name, detail):
    root=work/'bootstrap-events'/name
    root.mkdir(parents=True,exist_ok=True)
    path=root/'event.json'
    path.write_bytes(canonical(dict(execution_id=envelope['execution_id'],source=envelope['source'],
                                   unix_time=time.time(),**detail)))
    persist(store,f'{session_key}/{name}.json',path,root)

# A new process gets a distinct claim even if Batch and Interactive race.
startup_event('session-claim',{'launch_nonce':os.urandom(16).hex()})
try:
    missing=[]
    import importlib.util
    for mod,dep in [('nibabel','nibabel'),('scipy','scipy'),('sklearn','scikit-learn')]:
        if importlib.util.find_spec(mod) is None:
            missing.append(dep)
    if missing:
        subprocess.run([sys.executable,'-m','pip','install','-q',*missing],check=True,timeout=120)
    import torch
    names=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if len(names)!=2 or any('T4' not in name for name in names):
        raise RuntimeError('Expected two CUDA T4s')
    print('CUDA allocation verified:',names,flush=True)
    import requests
    def fetch(item):
        name,obj=item
        dst=work/name
        dst.parent.mkdir(parents=True,exist_ok=True)
        for attempt in range(2):
            try:
                with requests.get(obj['get'],stream=True,timeout=(10,60)) as reply:
                    if reply.status_code!=200:
                        raise RuntimeError(f"object returned {reply.status_code}")
                    with dst.open('wb') as out:
                        for chunk in reply.iter_content(2**20):
                            out.write(chunk)
                if dst.stat().st_size==obj['size'] and sha(dst)==obj['sha256']:
                    return
                raise RuntimeError('object content failed identity check')
            except (requests.RequestException,RuntimeError):
                if attempt:
                    raise RuntimeError(f'Frozen object failed admission: {name}') from None
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch,envelope['inputs'].items()))
    with tarfile.open(work/'runtime.tar.gz') as archive:
        archive.extractall(work/'runtime',filter='data')
    freeze=json.loads((work/'EXECUTION_FREEZE.json').read_bytes())
    plan=package(freeze,work,envelope['execution_id'],recovery=True)
    if digest(canonical(plan))!=envelope['recovery_plan_sha256']:
        raise RuntimeError('GPU recovery plan is different from the CPU-admitted plan')
    if {t['condition']:list(result_keys(t)) for wave in plan['waves'] for t in wave}!=envelope['result_keys']:
        raise RuntimeError('Frozen result namespace differs')
    plan['cap_seconds']=min(envelope['cap_seconds'],int(cap-(time.time()-started)))

except Exception as exc:
    startup_event('terminal',{'status':'failed','category':type(exc).__name__,'last_stage':'bootstrap',
                              'wall_seconds':time.time()-started})
    raise RuntimeError(f'Prompt bootstrap stopped: {type(exc).__name__}') from None

try:
    receipted_session(plan,work,(work/'runtime').resolve(),store,
        source=envelope['source'],devices=names,
        evidence={'wall_budget_left':plan['cap_seconds'],'envelope_sha256':ENVELOPE_HASH,
                  'setup_seconds':time.time()-started})
except Exception as exc:
    raise RuntimeError(f'Receipted Prompt execution stopped: {type(exc).__name__}') from None
print('Prompt session terminal receipt persisted',flush=True)
