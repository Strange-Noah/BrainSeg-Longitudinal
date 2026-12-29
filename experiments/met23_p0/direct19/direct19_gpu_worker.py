import time,hashlib,json,tarfile,subprocess,sys,tempfile,os,io,re
from pathlib import Path
import requests

def run_batch():
    start=time.time()
    valid=[p for p in Path('/kaggle/input').rglob('lease.json') if hashlib.sha256(p.read_bytes()).hexdigest()==EXPECTED]
    if len(valid)!=1:raise ValueError('mount')
    d=json.loads(valid[0].read_bytes())
    if (d['role']!='sphere19' or d['plan']!=PIN or d['formal'] is not False or d['attempt']!=1 or
            d['seconds']!=19320 or d['expires']<start+d['seconds']+120):raise ValueError('lease')
    if d['indices']!=list(range(32,140)) or len(d['outputs'])!=217:raise ValueError('extent')
    n=int(subprocess.check_output([sys.executable,'-c','import torch; print(torch.cuda.device_count())'],text=True))
    if n!=2:raise ValueError('S19 allocation')
    single(os.environ,n,True)
    probe="import torch; assert all('T4' in torch.cuda.get_device_name(i) and torch.ones(1,device='cuda:'+str(i)).item()==1 for i in range(2))"
    subprocess.run([sys.executable,'-c',probe],check=True,timeout=60)
    print('S19_DEVICE T4',n,flush=True)
    # One successful claim protects the two arms even if a queued batch races an editor.
    gate=d.pop('session')
    claim=json.dumps(dict(plan=PIN,lease=EXPECTED,devices=n,started=int(start)),sort_keys=True).encode()
    res=requests.put(gate['put'],data=claim,headers={'If-None-Match':'*'},timeout=45,allow_redirects=False)
    if res.status_code not in (200,201):raise ValueError('session claim')
    res=requests.get(gate['get'],timeout=45,allow_redirects=False)
    if res.status_code!=200 or res.content!=claim:raise ValueError('session check')
    env=os.environ.copy()
    with tempfile.TemporaryDirectory() as wd:
        root=Path(wd)
        r=requests.get(d.pop('bundle_url'),timeout=100,allow_redirects=False)
        if r.status_code!=200 or hashlib.sha256(r.content).hexdigest()!=d['bundle']:raise ValueError('bundle')
        with tarfile.open(fileobj=io.BytesIO(r.content),mode='r:') as t:
            for m in t:
                if not m.isfile() or not (root/m.name).resolve().is_relative_to(root):raise ValueError('member')
                t.extract(m,root,filter='data')
        d['deadline']=start+d['seconds']-130
        (root/'lease.json').write_text(json.dumps(d))
        env.update(PYTHONPATH=str(root/'vendor'),PYTHONNOUSERSITE='1',KAILE_ROOT=str(root/'kaile'),
                   UPSTREAM=str(root/'upstream'),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
        print('P1_ENTRY',d['role'],d['attempt'],flush=True)
        proc=subprocess.Popen([sys.executable,'-B','-u','-c',"from p11 import predict19 as j; j.sys.excepthook=j.diagnostic; j.ARMS="+repr(ARMS)+"; j.run()"],cwd=wd,env=env,
                stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True)
        for line in proc.stdout:
            if re.fullmatch(r'P1_(?:PROGRESS|STOP|IMPORT) [A-Za-z0-9@.,_ +-]{1,340}',line.strip()):
                print(line.strip(),flush=True)
        if proc.wait()!=0:raise RuntimeError('worker')
try:run_batch()
except Exception as exc:raise RuntimeError('Private execution stopped '+type(exc).__name__) from None
