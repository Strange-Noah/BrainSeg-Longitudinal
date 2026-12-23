"""Private batch. The approved archive contains a pinned runtime and its data manifest."""
import hashlib,json,os,subprocess,sys,tarfile,tempfile,time
from pathlib import Path
import requests

def require(cond):
    if not cond:raise RuntimeError('Invalid P0 batch')

def stage(root, inputs, end):
    from concurrent.futures import ThreadPoolExecutor
    import re
    root.mkdir()
    def fetch(pair):
        name, spec = pair
        require(re.fullmatch("[a-zA-Z0-9_-]+",name) and time.time()<end)
        h=hashlib.sha256()
        with requests.get(spec["url"],stream=True,timeout=75,allow_redirects=False) as r, (root/name).open("xb") as f:
            require(r.status_code==200 and int(r.headers["Content-Length"])==spec["size"])
            for b in r.iter_content(4*1024*1024):
                require(time.time()<end and f.tell()+len(b)<=spec["size"])
                f.write(b)
                h.update(b)
            require(f.tell()==spec["size"] and h.hexdigest()==spec["sha"])
        return spec["size"]
    t=time.monotonic()
    with ThreadPoolExecutor(6) as pool:
        total=sum(pool.map(fetch,inputs.items()))
    return dict(objects=len(inputs),bytes=total,seconds=time.monotonic()-t)


def run():
    start=time.time()
    print('MET23_PHASE mount',flush=True)
    files=[f for f in Path('/kaggle/input').rglob('p0.json') if hashlib.sha256(f.read_bytes()).hexdigest()==EXPECTED]
    require(len(files)==1)
    plan=json.loads(files[0].read_bytes())
    print('MET23_PHASE lease',flush=True)
    seconds=plan['seconds']
    require(0<seconds<=2700 and start+seconds+60<plan['expires'])
    print('MET23_PHASE device',flush=True)
    child=device(plan['gpu'])
    print('MET23_PHASE temporary_directory',flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        blob=root/'input.tar'
        print('MET23_PHASE read_bundle',flush=True)
        with requests.get(plan['url'],stream=True,timeout=90,allow_redirects=False) as res,blob.open('wb') as f:
            require(res.status_code==200)
            h=hashlib.sha256()
            for b in res.iter_content(8388608):
                f.write(b)
                h.update(b)
        require(h.hexdigest()==plan['sha'])
        print('MET23_PHASE extract',flush=True)
        with tarfile.open(blob) as t:
            for m in t:
                require(m.isfile() or m.isdir())
                path=(root/m.name).resolve()
                require(path.is_relative_to(root) and path!=blob)
                t.extract(m,root,filter='data')
        blob.unlink()
        end=start+seconds-90
        require(time.time()<end)
        out=root/'result'
        out.mkdir()
        print('MET23_PHASE native_inputs',flush=True)
        stat=stage(root/'inputs',plan['inputs'],end)
        (root/'transfer.json').write_text(json.dumps(stat))
        env=dict(child,P0_PLATFORM='kaggle',P0_ABSOLUTE_DEADLINE=str(end))
        print('MET23_PHASE entry',flush=True)
        proc=subprocess.run([sys.executable,'run_p0.py','gpu' if plan['gpu'] else 'cpu'],cwd=root,
            env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=end-time.time())
        # Never forward subprocess output or arbitrary exception text.
        marker=root/'phase.txt'
        if marker.is_file() and marker.stat().st_size<32:
            phase=marker.read_text()
            if phase in ('hash','native','preflight','prepare','bench-cpu','bench-gpu','verify','recover'):
                print('MET23_PHASE child_'+phase,flush=True)
        require(proc.returncode==0 and (out/'hash.json').is_file())
        print('MET23_PHASE archive',flush=True)
        archive=root/'output.tar'
        with tarfile.open(archive,'w') as t:t.add(out,arcname='result')
        print('MET23_PHASE put',flush=True)
        headers={'If-None-Match':'*'}
        with archive.open('rb') as f:
            digest=hashlib.file_digest(f,'sha256').hexdigest()
            f.seek(0)
            require(requests.put(plan['put'],data=f,headers=headers,timeout=55,allow_redirects=False).status_code in (200,201,204))
        require(requests.put(plan['receipt'],json={'sha256':digest,'plan':plan['plan']},headers=headers,timeout=20,allow_redirects=False).status_code in (200,201,204))
        print('P0 output',digest)
try:run()
except Exception:raise RuntimeError('Private P0 failure; inspect sealed job status') from None
