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
        if not plan['gpu']:blob.unlink()
        end=start+seconds-(300 if plan["gpu"] else 90)
        require(time.time()<end)
        out=root/'result'
        out.mkdir()
        print('MET23_PHASE native_inputs',flush=True)
        stat=stage(root/'inputs',plan['inputs'],end)
        (root/'transfer.json').write_text(json.dumps(stat))
        env=dict(child,P0_PLATFORM='kaggle',P0_ABSOLUTE_DEADLINE=str(end))
        print('MET23_PHASE entry',flush=True)
        if plan['formal']:
            require(not plan['gpu'])
            env.update(PYTHONPATH=str(root/'vendor'),PYTHONNOUSERSITE='1',OMP_NUM_THREADS='2',
                       OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1')
            cmd=[sys.executable,'formal_hgb.py']
        else:
            cmd=[sys.executable,'run_p0.py','gpu' if plan['gpu'] else 'cpu']
        proc=subprocess.run(cmd,cwd=root,
            env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=end-time.time())
        # Never forward subprocess output or arbitrary exception text.
        marker=root/'phase.txt'
        if marker.is_file() and marker.stat().st_size<32:
            phase=marker.read_text()
            if phase in ('hash','native','preflight','prepare','bench-cpu','bench-gpu','verify','recover'):
                print('MET23_PHASE child_'+phase,flush=True)
        if proc.returncode:
            import re
            for name in ('detail','location'):
                f=root/(name+'.txt')
                if not f.is_file() or f.is_symlink() or f.stat().st_size>24:continue
                v=f.read_text()
                if ((name=='detail' and v in ('split','environment','scope','partition','selection','tables',
                    'HRNet','ResEncM','Long','common','bank','probe','timing','recover','hgb'))
                    or (name=='location' and re.fullmatch(r'[0-6]\.[1-9][0-9]{0,3}\.(?:[0-9]|1[0-3])',v))):
                    print('MET23_NATIVE',name,v,flush=True)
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
        print('P1 output' if plan['formal'] else 'P0 output',digest,flush=True)
        if plan['gpu']:
            # Only a short GET of this immutable output and receipt. Empty working directory and fresh interpreter.
            with tempfile.TemporaryDirectory() as folder:
                fresh=Path(folder)
                with tarfile.open(blob) as t:
                    for m in t:
                        require(m.isfile() and (fresh/m.name).resolve().is_relative_to(fresh))
                        t.extract(m,fresh,filter='data')
                with requests.get(plan['proof_get'],timeout=15,allow_redirects=False) as r:
                    require(r.status_code==200 and len(r.content)<2048)
                    require(r.json()=={'sha256':digest,'plan':plan['plan']})
                    (fresh/'receipt.json').write_bytes(r.content)
                with requests.get(plan['restore'],stream=True,timeout=60,allow_redirects=False) as r:
                    require(r.status_code==200 and int(r.headers['Content-Length'])==archive.stat().st_size)
                    with (fresh/'state.tar').open('xb') as f:
                        for piece in r.iter_content(4194304):
                            require(f.tell()+len(piece)<=archive.stat().st_size)
                            f.write(piece)
                with (fresh/'state.tar').open('rb') as f:require(hashlib.file_digest(f,'sha256').hexdigest()==digest)
                sub=dict(child,KAILE_ROOT=str(fresh/'kaile'),UPSTREAM=str(fresh/'upstream'),
                         PYTHONPATH=str(fresh/'vendor'),PYTHONNOUSERSITE='1')
                subprocess.run([sys.executable,'-B','-m','bench.restore',plan['plan']],cwd=fresh,env=sub,
                    timeout=start+seconds-time.time()-15,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=True)
                print('MET23_REMOTE',digest,flush=True)
try:run()
except Exception:raise RuntimeError('Private P0 failure; inspect sealed job status') from None
