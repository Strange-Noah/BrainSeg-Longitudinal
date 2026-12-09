"""Fault injection through the exact Notebook cell and short-grant control package."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from runner import canonical, digest
from stage_prompt_recovery import make_package


class Response:
    def __init__(self, status, content=b''):
        self.status_code=status
        self.content=content

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def iter_content(self, size):
        for index in range(0,len(self.content),size):
            yield self.content[index:index+size]

    def raise_for_status(self):
        if self.status_code>=400:
            raise RuntimeError('Fixture HTTP failure')


class PackagedBootstrapTest(unittest.TestCase):
    execution='refinement-test-attempt'
    control='prompt-control/'+execution
    notebook='owner/private-refinement'

    def payload(self,root,*,execution=None,inputs=None):
        execution=execution or self.execution
        control=f'prompt-control/{execution}'
        inputs=inputs if inputs is not None else {'runtime.tar.gz':b'fixture archive'}
        objects={name:dict(key=name,sha256=digest(raw)) for name,raw in inputs.items()}
        spec=dict(execution_id=execution,cap_seconds=3600,recovery_plan_sha256='0'*64,
                  input_objects=objects,
                  output_keys=[f'{control}/{key}.json' for key in ('session-claim','terminal')],
                  result_keys={})
        make_package(spec,'fixed-source',root,self.notebook,
                     lambda item:dict(size=len(inputs[item['key']]),sha256=item['sha256'],get=item['key']),
                     lambda key:dict(get=key,put=key),int(time.time())+7200)
        return inputs

    def run_cell(self,root,objects,*,corrupt=None,download=None,store=None):
        path=root/'dataset'/'prompt-task.json'
        if corrupt:
            envelope=json.loads(path.read_bytes())
            corrupt(envelope)
            path.write_bytes(canonical(envelope))
        notebook=json.loads((root/'kernel'/'prompt.ipynb').read_bytes())
        code=''.join(notebook['cells'][0]['source'])
        # Substitute the mount paths only. All bootstrap and control code is production code.
        _,body=code.split('\n',1)
        code=f'ENVELOPE_HASH={digest(path.read_bytes())!r}\n'+body
        code=code.replace('    boot(ENVELOPE_HASH)',f'    boot(ENVELOPE_HASH,Path({str(root / "dataset")!r}),Path({str(root)!r}))')
        archived={} if store is None else store

        def get(key,**_):
            if key in objects:
                return Response(200,objects[key] if download is None else download)
            return Response(200,archived[key]) if key in archived else Response(404)

        def put(key,data,**_):
            if key in archived:
                return Response(412)
            archived[key]=data.read()
            return Response(200)

        torch=SimpleNamespace(cuda=SimpleNamespace(device_count=lambda:2,get_device_name=lambda _:'Tesla T4 fixture'))
        log=io.StringIO()
        paths=list(sys.path)
        names=('torch','runner','worker_launch','session','freeze','package_prompt')
        original={name:sys.modules.get(name) for name in names}
        find_spec=__import__('importlib.util',fromlist=['find_spec']).find_spec
        try:
            with (contextlib.redirect_stdout(log),patch('requests.get',get),patch('requests.put',put),
                  patch('importlib.util.find_spec',side_effect=lambda name:
                        True if name=='sklearn' else find_spec(name))):
                sys.modules['torch']=torch
                with self.assertRaises(RuntimeError):
                    exec(compile(code,'prompt.ipynb','exec'),{})
        finally:
            sys.path[:]=paths
            for name,mod in original.items():
                if mod is None:
                    sys.modules.pop(name,None)
                else:
                    sys.modules[name]=mod
        diagnosis=next(json.loads(line.split(' ',1)[1]) for line in log.getvalue().splitlines()
                       if line.startswith('METSEG_BOOTSTRAP_FAILURE '))
        return diagnosis,archived

    def test_expired_and_import_failure_report_without_false_r2_terminal(self):
        import base64
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            path=root/'expired'
            objects=self.payload(path)
            old,archive=self.run_cell(path,objects,corrupt=lambda e:e.update(expires=0))
            self.assertEqual(old['last_stage'],'lease-verification')
            self.assertEqual(archive,{})
            path=root/'import'
            objects=self.payload(path)
            broken=lambda envelope:envelope['source_files'].update(
                runner=base64.b64encode(b'raise ImportError("private secret")').decode())
            error,archive=self.run_cell(path,objects,corrupt=broken)
            self.assertEqual(error['last_stage'],'control-import')
            self.assertEqual(archive,{})
            self.assertNotIn('private secret',json.dumps(error))

    def test_download_failure_duplicate_and_new_execution(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'first'
            objects=self.payload(path)
            first,archive=self.run_cell(path,objects,download=b'incomplete')
            self.assertEqual(first['last_stage'],'asset-download')
            terminal=f'{self.control}/terminal.json'
            self.assertEqual(json.loads(archive[terminal])['status'],'failed')
            second,archive=self.run_cell(path,objects,store=archive)
            self.assertEqual(second['last_stage'],'execution-claim')
            self.assertNotEqual(first['attempt_id'],second['attempt_id'])
            self.assertEqual(json.loads(archive[terminal])['attempt_id'],first['attempt_id'])
            path=Path(temp)/'recovery'
            new_id='refinement-recovery'
            objects=self.payload(path,execution=new_id)
            third,archive=self.run_cell(path,objects,store=archive)
            self.assertEqual(third['last_stage'],'runtime-extract')
            self.assertEqual(json.loads(archive[f'prompt-control/{new_id}/terminal.json'])['execution_id'],new_id)

    def test_invalid_frozen_payload_reports_plan_stage(self):
        with tempfile.TemporaryDirectory() as temp:
            buffer=io.BytesIO()
            with tarfile.open(fileobj=buffer,mode='w'):
                pass
            path=Path(temp)/'plan'
            objects=self.payload(path,inputs={'runtime.tar.gz':buffer.getvalue(),
                                              'EXECUTION_FREEZE.json':b'{}'})
            failure,archive=self.run_cell(path,objects)
            self.assertEqual(failure['last_stage'],'plan-rebuild-and-preflight')
            self.assertEqual(json.loads(archive[f'{self.control}/terminal.json'])['category'],'KeyError')
