"""Run the actual Notebook bootstrap against verified assets and a local object store."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

from package_prompt import package
from recovery_spec import spec
from runner import hash_file
from stage_prompt_recovery import make_package


class Stream:
    def __init__(self,path,status):
        self.path=path
        self.status_code=status

    def __enter__(self):
        return self

    def __exit__(self,*_):
        return False

    def iter_content(self,size):
        with self.path.open('rb') as stream:
            while data:=stream.read(size):
                yield data

    def raise_for_status(self):
        if self.status_code>=400:
            raise RuntimeError('Local transport failure')


def run(root):
    frozen=json.loads((root/'EXECUTION_FREEZE.json').read_bytes())
    execution='cpu-packaged-refinement'
    cap=700
    plan=package(frozen,root,execution,recovery=True,cap=cap)
    specification=spec(frozen,plan,'fixture-refinement')
    specification['input_objects']['EXECUTION_FREEZE.json']={'key':'fixture-freeze'}
    objects={info['key']:root/name for name,info in specification['input_objects'].items()}
    with tempfile.TemporaryDirectory() as folder:
        folder=Path(folder)
        staged=folder/'package'
        archive=folder/'store'
        def input_grant(item):
            path=objects[item['key']]
            actual=hash_file(path)
            if 'sha256' in item and item['sha256']!=actual:
                raise ValueError('Fixture assets must match the frozen benchmark')
            return dict(size=path.stat().st_size,sha256=actual,get=item['key'])

        proof=make_package(specification,'cpu-verification',staged,'fixture/private',
                           input_grant,lambda key:dict(get=key,put=key),int(time.time())+7200)
        entry=json.loads((staged/'kernel'/'prompt.ipynb').read_bytes())
        code=''.join(entry['cells'][0]['source'])
        code=code.replace('    boot(ENVELOPE_HASH)',
                          f'    boot(ENVELOPE_HASH,Path({str(staged / "dataset")!r}),Path({str(folder)!r}))')

        def get(key,**_):
            path=objects.get(key,archive/key)
            return Stream(path,200 if path.is_file() else 404)

        def put(key,data,**_):
            path=archive/key
            path.parent.mkdir(parents=True,exist_ok=True)
            try:
                with path.open('xb') as output:
                    while chunk:=data.read(2**20):
                        output.write(chunk)
            except FileExistsError:
                return Stream(path,412)
            return Stream(path,200)

        fake_cuda=SimpleNamespace(device_count=lambda:2,get_device_name=lambda _:'T4 fixture, no GPU')
        log=io.StringIO()
        with (patch('requests.get',get),patch('requests.put',put),
              patch.dict(sys.modules,{'torch':SimpleNamespace(cuda=fake_cuda)}),
              contextlib.redirect_stdout(log)):
            exec(compile(code,'prompt.ipynb','exec'),{})
        record=json.loads((archive/f'prompt-control/{execution}/terminal.json').read_bytes())
        if record['status']!='budget_stop' or len(record['units'])!=3 or set(record['units'].values())!={'pending'}:
            raise RuntimeError('CPU budget-stop outcome did not match the frozen wave plan')
        return {'execution':execution,'entries':len(objects),'envelope_sha256':proof['envelope_sha256'],
                'stages':[json.loads(line.split(' ',1)[1])['stage'] for line in log.getvalue().splitlines()
                          if line.startswith('METSEG_BOOTSTRAP ')],
                'fixture_terminal':record['status'],'pending':len(record['units']),'gpu_forward':False}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    args.output.write_text(json.dumps(run(args.root.resolve()),indent=2)+'\n')
