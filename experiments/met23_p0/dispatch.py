"""Dedicated private P0 dispatch. Executes no downloaded Python on the controller."""
import hashlib,json,os,re,subprocess,tempfile,time,zipfile
from pathlib import Path
from cloud.storage import connect

def require(cond):
    if not cond:raise ValueError("Invalid benchmark authorization or artifact")

def cli(*args):
    p=subprocess.run(["kaggle",*args],capture_output=True,text=True)
    if p.returncode:raise RuntimeError("Provider command failed")
    return p.stdout

def validate(env):
    ds=env['DATASET']
    gpu=ds=='mathewzhou/met23-p0-gpu-inputs'
    slug="met23-p0-"+("gpu" if gpu else "cpu")
    require(ds=="mathewzhou/"+slug+"-inputs" and env["KERNEL"]=="mathewzhou/"+slug+"-bench")
    require(env["MODE"] in ("validate","benchmark","collect"))
    require(env["FORMAL_TRAINING_AUTHORIZED"]=="false")
    sec=int(env["GPU_SESSION_SECONDS"])
    require(0<sec<=2700)
    if gpu and env['MODE']=='benchmark':
        require(env["FREE_RESOURCE_AUTHORIZED"]=="true" and sec<=int(env["APPROVED_GPU_BUDGET_SECONDS"])<=2700)
    return slug,gpu,sec

def retry_names(plan,slug,sec,pin):
    require(re.fullmatch('met23-p0-(cpu|gpu)',slug) and re.fullmatch('[0-9a-f]{64}',pin))
    require(type(sec) is int and 210 < sec <= 2700)
    # P0 retry after operator reconciliation. Use a new, reviewed plan digest.
    # Pinning is controlled by the protected environment, never CLI parameters.
    require(plan.get('attempt') in (2,3,4) and type(plan['attempt']) is int)
    require(plan.get('predecessor_terminal') == 'ERROR')
    require(type(plan.get('prior_seconds')) is int and 0 < plan['prior_seconds'] <= 2700-sec)
    # Each attempt gets its own pair. Do not publish a new version over another job.
    # Only approved fixed MET23 slugs may acquire this suffix.
    stem=slug+'-r'+str(plan['attempt'])+'-'+pin[:10]
    dataset='mathewzhou/'+stem+'-inputs'
    kernel_id='mathewzhou/'+stem+'-bench'
    return stem,dataset,kernel_id

def main():
    e=os.environ
    slug,gpu,sec=validate(e)
    if e['MODE']=='validate':
        print('P0 route validated; no submission')
        return
    pin=e['P0_PLAN_DIGEST']
    require(re.fullmatch('[0-9a-f]{64}',pin))
    src,bucket=connect()
    out,dest=connect(output=True)
    prefix="private-bench/"+slug+"/"+pin
    doc=src.get_object(Bucket=bucket,Key=prefix+"/plan.json")["Body"].read()
    require(hashlib.sha256(doc).hexdigest()==pin)
    plan=json.loads(doc)
    require(plan['role']==slug and plan['controller']==e['NOVO_SOURCE_SHA'])
    require(plan['p0_only'] is True and plan['seconds']==sec)
    key=prefix+"/result.tar"
    if e['MODE']=='collect':
        proof=json.loads(out.get_object(Bucket=dest,Key=key+'.receipt')['Body'].read())
        body=out.get_object(Bucket=dest,Key=key)['Body']
        h=hashlib.sha256()
        for part in body.iter_chunks(8388608):h.update(part)
        require(h.hexdigest()==proof['sha256'] and proof['plan']==pin)
        print('Independent result digest',h.hexdigest())
        return
    stem,dataset,kernel_id=retry_names(plan,slug,sec,pin)
    from kaggle.api.kaggle_api_extended import KaggleApi
    api=KaggleApi()
    api.authenticate()
    if gpu:
        q=api.quota_view().gpu_quota
        require(not q.is_pay_to_scale_enabled and (q.total_time_allowed-q.time_used-q.time_reserved).total_seconds()>=sec)
    def sign(client,method,b,k):
        p=dict(Bucket=b,Key=k)
        if method=='put_object':p['IfNoneMatch']='*'
        return client.generate_presigned_url(method,Params=p,ExpiresIn=14400)
    item=plan['bundle']
    require(re.fullmatch('[0-9a-f]{64}',item))
    input_key="private-bench/bundles/"+item+".tar"
    require(src.head_object(Bucket=bucket,Key=input_key)['Metadata']['sha256']==item)
    pkg=dict(plan=pin,expires=int(time.time())+14400,seconds=sec,gpu=gpu,sha=item,
             url=sign(src,'get_object',bucket,input_key),
             put=sign(out,'put_object',dest,key),receipt=sign(out,'put_object',dest,key+'.receipt'))
    for ds in api.dataset_list(mine=True,search=stem):
        require(ds.ref!=dataset)
    for kernel in api.kernels_list(mine=True,search=stem):
        require(kernel.ref!=kernel_id)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        data=root/'input'
        data.mkdir()
        body=json.dumps(pkg,sort_keys=True).encode()
        digest=hashlib.sha256(body).hexdigest()
        (data/'p0.json').write_bytes(body)
        (data/'dataset-metadata.json').write_text(json.dumps(dict(id=dataset,title=stem.replace('-',' ')+' inputs',licenses=[{'name':'other'}],isPrivate=True)))
        out.put_object(Bucket=dest,Key=prefix+'/claim.json',IfNoneMatch='*',Body=json.dumps(dict(grant_sha=digest,run=e['GITHUB_RUN_ID'])).encode())
        cli('datasets','create','-p',str(data),'-q','-t')
        for _ in range(36):
            try:
                api.dataset_download_files(dataset,path=tmp,force=True,quiet=True)
                with zipfile.ZipFile(next(root.glob('*.zip'))) as z:
                    require(z.read('p0.json')==body)
                break
            except Exception:time.sleep(10)
        else:raise RuntimeError("Private input readback failed")
        folder=root/'job'
        folder.mkdir()
        (folder/'main.py').write_text('EXPECTED='+repr(digest)+'\n'+Path(__file__).with_name('worker.py').read_text())
        (folder/'kernel-metadata.json').write_text(json.dumps(dict(id=kernel_id,title=stem.replace('-',' ')+' bench',code_file='main.py',
          language='python',kernel_type='script',is_private=True,enable_gpu=gpu,enable_internet=True,dataset_sources=[dataset],competition_sources=[],kernel_sources=[])))
        result=cli('kernels','push','-p',str(folder),'-t',str(sec),*(['--accelerator','NvidiaTeslaT4'] if gpu else []))
        match=re.search(r'version\s+(\d+)',result,re.I)
        require(match)
        print(json.dumps(dict(event='submitted',kernel=kernel_id,attempt=plan['attempt'],version=int(match[1]),grant=digest)))
if __name__=='__main__':
    try:main()
    except Exception as exc:raise RuntimeError('P0 dispatch failed: '+type(exc).__name__) from None
