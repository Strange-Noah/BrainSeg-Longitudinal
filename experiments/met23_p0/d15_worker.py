"""Bounded fit-only private worker. The protected launcher prepends EXPECTED and PLAN."""
import base64
from concurrent.futures import ThreadPoolExecutor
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
import zlib
import requests

def check(ok):
    if not ok:raise ValueError('pilot contract')

def sha(v):return hashlib.sha256(v).hexdigest()

def encode(o):return json.dumps(o,sort_keys=True,separators=(',',':'),allow_nan=False).encode()

def obtain(url, digest, n, dest):
    for k in range(3):
        try:
            with requests.get(url,stream=True,allow_redirects=False,timeout=(20,90)) as r:
                check(r.status_code==200)
                h=hashlib.sha256()
                with dest.open('wb') as f:
                    for chunk in r.iter_content(1024*1024):
                        f.write(chunk)
                        h.update(chunk)
                        check(f.tell()<=n)
                check(h.hexdigest()==digest and dest.stat().st_size==n)
            return
        except Exception:
            if k==2:raise
            time.sleep(1+k)

def unpack(src, root):
    with tarfile.open(src,mode='r:') as t:
        names=set()
        for m in t:
            dest=root/m.name
            check(m.isfile() and dest.resolve().is_relative_to(root.resolve()) and m.name not in names)
            names.add(m.name)
            dest.parent.mkdir(exist_ok=True,parents=True)
            with dest.open('xb') as f:f.write(t.extractfile(m).read())
    return len(names)

def run():
    start=time.monotonic()
    found=[p for p in Path('/kaggle/input').rglob('lease.json') if sha(p.read_bytes())==EXPECTED]
    check(len(found)==1)
    d=json.loads(found[0].read_bytes())
    check(d['plan']==PLAN and PLAN['formal'] is False and PLAN['seconds']==1200)
    check(d['expires']>time.time()+PLAN['seconds']+120)
    count=int(subprocess.check_output([sys.executable,'-c','import torch; print(torch.cuda.device_count())'],text=True))
    check(count==2)
    single(os.environ,count,True)  # validate original mask, keep both assigned cards for independent children
    subprocess.run([sys.executable,'-c',"import torch; assert torch.cuda.device_count()==2 and all('T4' in torch.cuda.get_device_name(i) and torch.ones(1,device='cuda:'+str(i)).item()==1 for i in (0,1))"],check=True,timeout=60)
    print('D15_DEVICE T4 2',flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        obtain(d['get'],PLAN['bundle'],PLAN['bytes'],root/'pilot.tar')
        check(unpack(root/'pilot.tar',root)==PLAN['members'])
        x=d['selection']
        inv=dict(x,objects={k:dict(sha=v['sha'],size=v['size']) for k,v in x['objects'].items()})
        check(sha(encode(inv))==d['inventory'])
        inputs=root/'inputs'
        inputs.mkdir()
        def get_item(item):
            name,v=item
            check(re.fullmatch(r'[0-9a-f]{64}|long|resenc_m|scratch|maps',name))
            obtain(v['url'],v['sha'],v['size'],inputs/name)
        with ThreadPoolExecutor(5) as pool:list(pool.map(get_item,x['objects'].items()))
        (inputs/'selection.json').write_bytes(encode(inv))
        print('D15_INPUTS',len(x['objects']),round(time.monotonic()-start,2),flush=True)
        env={k:v for k,v in os.environ.items() if k in ('CUDA_VISIBLE_DEVICES','NVIDIA_VISIBLE_DEVICES','LD_LIBRARY_PATH','PATH','LANG','CUDA_HOME')}
        env.update(HOME=tmp,PYTHONNOUSERSITE='1',PYTHONPATH=str(root/'vendor'),KAILE_ROOT=str(root/'kaile'),
                   PYTHONHASHSEED='0',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        child=subprocess.Popen([sys.executable,'-B','-u','-m','p11.pilot','result'],cwd=tmp,env=env,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True)
        for line in child.stdout:
            if re.fullmatch(r'D15_(STEP|FAULT) [a-zA-Z0-9.,@ _+-]{1,240}',line.strip()):print(line.strip(),flush=True)
        check(child.wait()==0)
        result=json.loads((root/'result.json').read_bytes())
        payload=encode(dict(plan=PLAN,lease=EXPECTED,inventory=d['inventory'],result=result))
        check(len(payload)<63000)
        for attempt in range(3):
            try:
                resp=requests.put(d['put'],data=payload,headers={'If-None-Match':'*'},timeout=45,allow_redirects=False)
                check(resp.status_code in (200,201,204,412))
                confirm=requests.get(d['confirm'],timeout=40,allow_redirects=False)
                check(confirm.status_code==200 and confirm.content==payload)
                break
            except Exception:
                if attempt==2:raise
        print('D15_SAVED',sha(payload),len(payload),flush=True)
        # Only the de-identified instrument report, in the private version log.
        coded=base64.b64encode(zlib.compress(payload)).decode()
        for i in range(0,len(coded),380):print('D15_AGG',i,coded[i:i+380],flush=True)

if __name__=='__main__':
    try:run()
    except Exception as exc:
        print('D15_ERROR',type(exc).__name__,[f.lineno for f in traceback.extract_tb(exc.__traceback__) if f.filename==__file__],flush=True)
        raise RuntimeError('Private pilot stopped') from None
