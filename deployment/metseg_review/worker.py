"""Private precomputation with Kaile's pinned Stage-1 workers. No server, no automatic dispatch."""
import argparse, hashlib, json, os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
from scipy import ndimage
import SimpleITK as sitk
from pack import read, check, load_rows, validate, pack

PINS=json.loads(Path(__file__).with_name('pins.json').read_text())
MEMBERS={'v3':.2,'cor':.01,'sag':.01}
def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def git_blob(path):
    data=Path(path).read_bytes()
    return hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()

def preflight(ws,device):
    tools=ws/'tools/met_seg'
    for rel,sha in PINS['files'].items():
        check(git_blob(tools/rel)==sha,'Workspace source mismatch: '+rel)
    for run,sha in PINS['config'].items():
        check(git_blob(ws/'outputs/met_seg'/run/'run_config.json')==sha,'Run config mismatch')
    upstream=tools/'upstream'
    head=subprocess.check_output(['git','-C',str(upstream),'rev-parse','HEAD'],text=True).strip()
    check(head==PINS['upstream'],'Upstream mismatch')
    subprocess.run(['git','-C',str(upstream),'apply','--check','--reverse',str(tools/'hrnet2d_runtime.patch')],check=True)
    for name,sha in PINS['weights'].items():
        check(digest(ws/name)==sha,'Checkpoint mismatch')
    import torch, nibabel
    if device=='cuda':
        check(torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0]>=8 and torch.cuda.is_bf16_supported(),
              'The pinned CUDA worker requires native BF16. No automatic CPU fallback.')
    return {'device':device,'torch':str(torch.__version__),'nibabel':nibabel.__version__,'numpy':np.__version__,
            'cuda':torch.version.cuda,'pins':digest(Path(__file__).with_name('pins.json')),
            'runner':digest(Path(__file__))}

def fuse(outputs,shape,device):
    # Equivalent to the pinned adapter, including sparse floors, 26-connectivity and mean precision.
    total=np.zeros(int(np.prod(shape)),np.float64)
    for key,floor in MEMBERS.items():
        with np.load(outputs[key],allow_pickle=False) as a:
            check(tuple(a['shape'])==tuple(shape),'Worker grid mismatch')
            check(str(a['device']).split(':')[0]==device,'Unexpected inference device')
            pos,logit=a['pos'],a['logit']
            check(pos.dtype.kind in 'iu' and pos.ndim==1 and pos.shape==logit.shape and pos.size>0
                  and pos.min()>=0 and pos.max()<len(total) and np.all(np.diff(pos.astype(np.int64))>0)
                  and np.isfinite(logit).all(),'Invalid native-grid support')
            p=np.full(total.shape,floor/2,np.float32)
            with np.errstate(over='ignore'):
                p[pos]=1/(1+np.exp(-logit.astype(np.float64)))
            p[p<floor]=floor/2
            total+=p
    f=(total/3).astype(np.float32).reshape(shape);f[f<.2]=.1
    labels,n=ndimage.label(f>=.3,structure=np.ones((3,3,3),bool))
    keep=np.zeros(n+1,bool)
    if n:
        keep[1:]=np.asarray(ndimage.maximum(f,labels,np.arange(1,n+1)))>=.85
    return keep[labels].astype('uint8')

def prepare_job(rows,i,ws):
    row=rows[i]
    ref=read(row['t1c'])
    paths={m:row[m.lower()] for m in ('T1','T1c','T2','FLAIR')}
    for path in paths.values():
        read(path,ref)
    # Only the prior MRI is forwarded. This manifest must begin at baseline.
    previous=rows[i-1]['t1c'] if i else None
    job={'patient_id':'Demo','exam_id':f'Demo_{i:02d}','previous_exam_id':f'Demo_{i-1:02d}' if i else None,
         'paths':paths,'previous_t1c':previous,'runs':str(ws/'outputs/met_seg')}
    return ref,job

def run(rows,ws,cache,device,info):
    validate(rows)
    check(all('prediction' not in r for r in rows),'Use pack.py for an existing prediction')
    cache.mkdir(mode=0o700,parents=True,exist_ok=True)
    tools=ws/'tools/met_seg'
    env={**os.environ,'METSEG_DEVICE':device,'METSEG_GPU_INDEX':'0'}
    if device=='cpu':
        env['CUDA_VISIBLE_DEVICES']=''
    # Validate all current masks separately before compute. No GT enters an inference request.
    for r in rows:
        gt=read(r['gt'],read(r['t1c']))
        check(np.isin(sitk.GetArrayViewFromImage(gt),[0,1,2,3,4]).all(),'Invalid GT')
    for i,row in enumerate(rows):
        ref,job=prepare_job(rows,i,ws)
        identity=dict(info,visit=i,inputs={k:digest(p) for k,p in job['paths'].items()},
                      previous=digest(job['previous_t1c']) if i else None)
        key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
        folder=cache/key;folder.mkdir(exist_ok=True)
        lock=folder/'active.lock'
        with lock.open('x') as f:
            f.write(str(os.getpid()))
        try:
            outputs={}
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                task=Path(tmp)/'job.json';task.write_text(json.dumps(job))
                for member in MEMBERS:
                    target=folder/(member+'.npz');receipt=folder/(member+'.json')
                    if receipt.exists():
                        record=json.loads(receipt.read_text())
                        check(record['identity']==identity and record['member']==member and digest(target)==record['sha256'],
                              'Invalid cached member. Quarantine it before retrying.')
                    else:
                        print('Computing visit',i+1,member,flush=True)
                        dest=Path(tmp)/(member+'.npz')
                        subprocess.run([sys.executable,'-B',str(tools/'kit/member_worker.py'),str(task),member,str(dest)],
                                       cwd=tools,env=env,check=True)
                        with np.load(dest,allow_pickle=False) as npz:
                            check(str(npz['device']).split(':')[0]==device and tuple(npz['shape'])==ref.GetSize()
                                 and np.isfinite(npz['logit']).all(),'Invalid worker output')
                        os.replace(dest,target)
                        tag=Path(tmp)/'receipt.json'
                        tag.write_text(json.dumps(dict(identity=identity,member=member,sha256=digest(target))))
                        os.replace(tag,receipt)
                    outputs[member]=target
                binary=fuse(outputs,ref.GetSize(),device)
                image=sitk.GetImageFromArray(np.ascontiguousarray(binary.transpose(2,1,0)))
                image.CopyInformation(ref)
                pred=folder/'et.nii.gz'
                candidate=Path(tmp)/'et.nii.gz'
                sitk.WriteImage(image,str(candidate))
                read(candidate,ref)
                os.replace(candidate,pred)
                row['prediction']=str(pred)
        finally:
            lock.unlink()
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workspace',type=Path,required=True)
    p.add_argument('--device',choices=['cpu','cuda'],required=True)
    p.add_argument('--run',action='store_true',help='Run authorized inference, otherwise only check the environment')
    p.add_argument('--manifest');p.add_argument('--cache',type=Path);p.add_argument('--out',type=Path)
    a=p.parse_args();os.umask(0o077);ws=a.workspace.resolve()
    info=preflight(ws,a.device)
    print('Runtime checks passed',info,flush=True)
    if a.run:
        check(a.manifest and a.cache and a.out and not a.out.exists(),'Pass manifest, private cache and a new output file')
        rows=run(load_rows(a.manifest),ws,a.cache.resolve(),a.device,info)
        pack(rows,a.out)
        print('Study ready. Keep this file and cache private.')
