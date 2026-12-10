import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
from pathlib import Path
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import time
import traceback
import uuid


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def failure(stage,error,attempt,execution):
    frames=[{'file':Path(row.filename).name,'line':row.lineno,'function':row.name}
            for row in traceback.extract_tb(error.__traceback__)[-12:]
            if re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*\.py',Path(row.filename).name)]
    return dict(state='failed',last_stage=stage,category=type(error).__name__,
                traceback=frames,attempt_id=attempt,execution_id=execution)


def boot(expected_hash,input_root=Path('/kaggle/input'),log_root=Path('/kaggle/working'),*,probe=None,mode='gpu'):
    started=time.monotonic()
    attempt=uuid.uuid4().hex
    execution=None
    stage='workspace'
    store=None
    claimed=False

    def mark(name):
        nonlocal stage
        stage=name
        print('METSEG_BOOTSTRAP '+json.dumps(dict(stage=name,attempt_id=attempt,execution_id=execution)),flush=True)

    def event(name,data):
        path=work/f'{name}.json'
        path.write_bytes(canonical(dict(execution_id=execution,attempt_id=attempt,
                                       source=envelope['source'],unix_time=time.time(),**data)))
        persist(store,f'prompt-control/{execution}/{name}.json',path,work)

    try:
        mark('workspace')
        work=Path(tempfile.mkdtemp(prefix='metseg-prompt-')).resolve()
        mark('input-discovery')
        inputs=list(input_root.rglob('prompt-task.json'))
        if len(inputs)!=1:
            raise ValueError('Expected one private task manifest')
        if probe:
            probe('MOUNT_VERIFIED',{'manifest_count':len(inputs)})
        mark('envelope-verification')
        if sha(inputs[0])!=expected_hash:
            raise ValueError('Task manifest content mismatch')
        envelope=json.loads(inputs[0].read_bytes())
        execution=envelope['execution_id']
        if not re.fullmatch(r'[a-z0-9-]{8,80}',execution):
            raise ValueError('Invalid execution identity')
        if probe:
            probe('ENVELOPE_VERIFIED',{'sha256':expected_hash})
        mark('lease-verification')
        cap=envelope['cap_seconds']
        if not 0<cap<=3600:
            raise ValueError('Invalid session budget')
        if envelope['expires']-time.time()<cap+300:
            raise TimeoutError('Object grants expire before the session can close')
        deadline=started+cap

        def remaining(limit):
            seconds=deadline-time.monotonic()
            if seconds<=0:
                raise TimeoutError('Execution deadline reached')
            return min(seconds,limit)

        mark('control-import')
        src=work/'control'
        src.mkdir()
        names={'runner.py','worker_launch.py','session.py','freeze.py','package_prompt.py'}
        if set(envelope['source_files'])!=names:
            raise ValueError('Control package layout mismatch')
        for name,encoded in envelope['source_files'].items():
            (src/name).write_bytes(base64.b64decode(encoded,validate=True))
            sys.modules.pop(Path(name).stem,None)
        sys.path.insert(0,str(src))
        from package_prompt import package
        from runner import GrantedStore, canonical, digest, persist, result_keys
        from session import receipted_session
        store=GrantedStore(envelope['output_grants'],deadline=deadline)

        mark('execution-claim')
        event('session-claim',{'launch_nonce':os.urandom(16).hex()})
        claimed=True

        mark('dependencies')
        missing=[dep for mod,dep in [('nibabel','nibabel'),('scipy','scipy'),('sklearn','scikit-learn')]
                 if importlib.util.find_spec(mod) is None]
        if missing:
            subprocess.run([sys.executable,'-m','pip','install','-q',*missing],
                           check=True,timeout=remaining(120),stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        mark('asset-download')
        import requests

        def fetch(item):
            name,obj=item
            target=(work/name).resolve()
            if not target.is_relative_to(work):
                raise ValueError('Invalid object destination')
            target.parent.mkdir(parents=True,exist_ok=True)
            partial=target.with_name(target.name+'.partial')
            for retry in range(2):
                try:
                    with requests.get(obj['get'],stream=True,timeout=(remaining(10),remaining(30))) as reply:
                        if reply.status_code!=200:
                            raise RuntimeError('Object download rejected')
                        with partial.open('wb') as out:
                            for chunk in reply.iter_content(2**20):
                                remaining(1)
                                out.write(chunk)
                    if partial.stat().st_size==obj['size'] and sha(partial)==obj['sha256']:
                        partial.replace(target)
                        return
                    raise ValueError('Object content identity mismatch')
                except (requests.RequestException,RuntimeError,ValueError):
                    if retry:
                        raise RuntimeError('Frozen object download or checksum failed') from None

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(fetch,envelope['inputs'].items()))
        mark('runtime-extract')
        with tarfile.open(work/'runtime.tar.gz') as archive:
            archive.extractall(work/'runtime',filter='data')
        mark('plan-rebuild-and-preflight')
        freeze=json.loads((work/'EXECUTION_FREEZE.json').read_bytes())
        plan=package(freeze,work,execution,recovery=True,conditions=envelope.get('conditions'),cap=cap)
        if digest(canonical(plan))!=envelope['recovery_plan_sha256']:
            raise ValueError('Materialized plan differs from admitted plan')
        if {t['condition']:list(result_keys(t)) for wave in plan['waves'] for t in wave}!=envelope['result_keys']:
            raise ValueError('Admitted result namespace mismatch')
        if probe:
            probe('RUNTIME_READY',{'assets':len(envelope['inputs']),
                                   'plan_sha256':envelope['recovery_plan_sha256']})
        mark('device-verification')
        import torch
        devices=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        if mode=='cpu':
            if devices or not probe:
                raise RuntimeError('Cloud CPU acceptance requires a CPU session with the diagnostic cell')
            probe('CPU_ACCEPTED',{'plan_sha256':envelope['recovery_plan_sha256'],
                                  'forwards':{t['condition']:t['forward_sha256']
                                              for wave in plan['waves'] for t in wave},
                                  'gpu_devices':0,'inference':False})
        else:
            if len(devices)!=2 or any('T4' not in name for name in devices):
                raise RuntimeError('Expected two CUDA T4s')
            if probe:
                probe('CUDA_READY',{'devices':devices})
            print('CUDA allocation verified:',devices,flush=True)
            mark('worker-and-result-commit')
            receipted_session(plan,work,(work/'runtime').resolve(),store,source=envelope['source'],devices=devices,
                              evidence={'envelope_sha256':expected_hash,'setup_seconds':time.monotonic()-started},
                              deadline=deadline,attempt_id=attempt,started=started,probe=probe)
        mark('terminal')
    except Exception as error:
        detail=failure(stage,error,attempt,execution)
        detail['wall_seconds']=time.monotonic()-started
        print('METSEG_BOOTSTRAP_FAILURE '+json.dumps(detail),flush=True)
        if probe:
            try:
                probe('FAILURE',detail)
            except Exception as error:
                print('METSEG_DIAGNOSTIC_TRANSPORT '+type(error).__name__,flush=True)
        if log_root.is_dir():
            try:
                (log_root/f'metseg-failure-{attempt}.json').write_text(json.dumps(detail))
            except OSError:
                pass
        if claimed and stage!='worker-and-result-commit':
            try:
                event('terminal',{'status':'failed',**{k:v for k,v in detail.items()
                                                       if k not in ('execution_id','attempt_id')}})
            except Exception as persistence_error:
                print('METSEG_TERMINAL_PERSISTENCE '+type(persistence_error).__name__,flush=True)
        raise RuntimeError(f'Prompt failed during {stage} ({type(error).__name__})') from None


if 'ENVELOPE_HASH' in globals():
    mode=globals().get('BOOT_MODE','gpu')
    if mode=='gpu' and 'PROBE_SLOTS' not in globals():
        boot(ENVELOPE_HASH)
    else:
        boot(ENVELOPE_HASH,probe=globals().get('prompt_probe'),mode=mode)
