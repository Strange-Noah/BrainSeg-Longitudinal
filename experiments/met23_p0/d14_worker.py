"""Private CPU test worker. The launcher prepends EXPECTED, PLAN and device()."""
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
import time
import traceback

import requests


def check(ok):
    if not ok:
        raise ValueError("test contract")


def sha(x):
    return hashlib.sha256(x).hexdigest()


def unpack(data, root, plan):
    check(sha(data) == plan['bundle'])
    seen = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as package:
        for f in package:
            check(f.isfile() and re.fullmatch(r'[a-zA-Z0-9_/-]+\.(py|json)', f.name))
            check(not f.name.startswith('/') and f.name not in seen and 0 <= f.size <= 2000000)
            dest = root / f.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            raw = package.extractfile(f).read()
            with dest.open('xb') as out:
                out.write(raw)
            seen[f.name] = sha(raw)
    meta = json.loads((root/'manifest.json').read_bytes())
    del seen['manifest.json']
    check(meta['files'] == seen and meta['science'] == plan['science'])
    check(meta['synthetic'] is True and meta['formal'] is False)
    check(len(seen) == plan['members'] and meta['tests'] == plan['tests'])


def run():
    start = time.time()
    found = [p for p in Path('/kaggle/input').rglob('lease.json') if sha(p.read_bytes()) == EXPECTED]
    check(len(found) == 1)
    lease = json.loads(found[0].read_bytes())
    check(set(lease) == {'plan', 'expires', 'get', 'put', 'confirm'} and lease['plan'] == PLAN)
    check(PLAN['mode'] == 'synthetic_cpu' and PLAN['formal'] is False and PLAN['seconds'] == 600)
    check(lease['expires'] >= start + PLAN['seconds'] + 120)
    device(False)
    r = requests.get(lease['get'], timeout=60, allow_redirects=False)
    check(r.status_code == 200)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        unpack(r.content, root, PLAN)
        env = {k: os.environ[k] for k in ('PATH', 'LD_LIBRARY_PATH', 'LANG') if k in os.environ}
        env.update(HOME=tmp, PYTHONNOUSERSITE='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                   OPENBLAS_NUM_THREADS='1', PYTHONHASHSEED='0')
        print('D14_CPU', PLAN['members'], PLAN['tests'], flush=True)
        child = subprocess.run([sys.executable, '-B', 'smoke.py'], cwd=tmp, env=env, timeout=330,
                               capture_output=True, text=True)
        if child.returncode:
            for line in child.stdout.splitlines():
                if re.fullmatch(r'D14_FAIL [a-zA-Z0-9_. -]{1,160}', line):
                    print(line, flush=True)
            raise RuntimeError('suite')
        record = json.loads((root/'passed.json').read_bytes())
        check(record['tests'] == PLAN['tests'] and record['suite'] == PLAN['suite'])
        check(record['outcome'] == 'PASS' and record['cuda'] == 0)
        payload = json.dumps(dict(plan=PLAN, result=record, lease=EXPECTED),
                             sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        check(len(payload) <= 64000)
        resp = requests.put(lease['put'], data=payload, timeout=50, headers={'If-None-Match': '*'},
                            allow_redirects=False)
        check(resp.status_code in (200, 201, 204))
        confirm = requests.get(lease['confirm'], timeout=45, allow_redirects=False)
        check(confirm.status_code == 200 and confirm.content == payload)
        print('D14_SAVED', sha(payload), len(payload), record['tests'], flush=True)


if __name__ == '__main__':
    try:
        run()
    except Exception as exc:
        print('D14_ERROR', type(exc).__name__, traceback.extract_tb(exc.__traceback__)[-1].lineno, flush=True)
        raise RuntimeError("Private test stopped") from None
