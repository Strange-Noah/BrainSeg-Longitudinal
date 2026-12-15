"""Create a private, local-only review file from two to eight prepared visits."""
from pathlib import Path
import gzip, json, os, struct, tempfile
import numpy as np
import SimpleITK as sitk

LIMIT=420*1024**2
def check(ok,message):
    if not ok:
        raise ValueError(message)

def read(path, ref=None):
    path=Path(path)
    check(str(path).lower().endswith(('.nii.gz','.nii')), 'NIfTI files required')
    with (gzip.open if str(path).lower().endswith('.gz') else open)(path,'rb') as fp:
        header=fp.read(348)
    check(len(header)==348 and header[344:348]==b'n+1\x00' and header[123]&7==2,
          'Only NIfTI-1 single-file images with millimetre units are supported')
    endian='<' if struct.unpack_from('<i',header)[0]==348 else '>'
    check(max(struct.unpack_from(endian+'hh',header,252))>0,'Missing spatial transform')
    im=sitk.ReadImage(str(path))
    check(im.GetDimension()==3 and im.GetNumberOfComponentsPerPixel()==1,'Expected a scalar 3D volume')
    size,spacing=im.GetSize(),im.GetSpacing()
    check(min(size)>1 and max(size)<=1024 and np.prod(size)<=50*1024**2,'Volume outside viewer bounds')
    check(min(spacing)>=.05 and max(spacing)<=20 and np.isfinite(spacing).all() and np.isfinite(im.GetOrigin()).all(),'Invalid geometry')
    matrix=np.array(im.GetDirection()).reshape(3,3)
    check(np.allclose(matrix.T@matrix,np.eye(3),atol=1e-5),'Non-orthogonal volume')
    if ref is not None:
        check(size==ref.GetSize() and all(np.allclose(a,b,atol=1e-5,rtol=0) for a,b in [
              (im.GetSpacing(),ref.GetSpacing()),(im.GetOrigin(),ref.GetOrigin()),
              (im.GetDirection(),ref.GetDirection())]), 'Grid mismatch within visit')
    check(np.isfinite(sitk.GetArrayViewFromImage(im)).all(),'Non-finite voxel')
    return im

def validate(rows):
    check(isinstance(rows,list) and 2<=len(rows)<=8,'Choose two to eight visits')
    check(all(isinstance(r,dict) and type(r.get('day')) is int and 0<=r['day']<=100000 for r in rows),'Invalid day')
    check(rows[0]['day']==0 and all(x['day']<y['day'] for x,y in zip(rows,rows[1:])),'Day order must start at 0 and increase')
    check(len({Path(r['t1c']).resolve() for r in rows})==len(rows),'Duplicate reference')
    check(len({'prediction' in r for r in rows})==1,'Supply a prediction for each visit or none')

def mask_array(im,gt):
    arr=sitk.GetArrayFromImage(sitk.DICOMOrient(im,'RAS'))
    check(np.isin(arr,[0,1,2,3,4] if gt else [0,1]).all(),'Unexpected mask labels')
    return (arr==(3 if gt else 1)).astype('uint8')

def pack(rows,out,*,registered=False):
    validate(rows)
    out=Path(out)
    check(not out.exists(),'Choose a new output path')
    meta=[];size=0
    with tempfile.TemporaryFile(dir=out.parent) as spool:
        for row in rows:
            ref=read(row['t1c'])
            img=sitk.DICOMOrient(ref,'RAS')
            if registered:
                # Caller attests registration QC separately. Matching headers alone do not prove alignment.
                if not meta:
                    baseline=img
                else:
                    check(img.GetSize()==baseline.GetSize() and all(np.allclose(a,b,atol=1e-5,rtol=0)
                          for a,b in [(img.GetSpacing(),baseline.GetSpacing()),(img.GetDirection(),baseline.GetDirection()),
                                      (img.GetOrigin(),baseline.GetOrigin())]),'Registered grid mismatch')
            check(np.allclose(np.reshape(img.GetDirection(),(3,3)),np.diag([-1,-1,1]),rtol=0,atol=1e-4),
                  'Oblique study. Use a validated shared display grid before export')
            x=sitk.GetArrayFromImage(img).astype(np.float32)
            vals=x[x!=0]
            check(vals.size>0,'Empty reference')
            lo,hi=np.percentile(vals,[1,99.8])
            check(hi>lo,'Insufficient MRI contrast')
            scaled=np.rint(np.clip((x-lo)/(hi-lo),0,1)*255).astype('uint8')
            scaled[x==0]=0
            pred='prediction' in row
            size+=scaled.size*(3 if pred else 2)
            check(size+65536<=LIMIT,'Review file exceeds browser limits')
            meta.append(dict(day=row['day'],dims=img.GetSize(),spacing=img.GetSpacing(),prediction=pred))
            spool.write(scaled.tobytes())
            spool.write(mask_array(read(row['gt'],ref),True).tobytes())
            if pred:
                spool.write(mask_array(read(row['prediction'],ref),False).tobytes())
        header=json.dumps(dict(format='metseg-review-1',registered=registered,visits=meta),separators=(',',':')).encode()
        spool.seek(0)
        import shutil
        with out.open('xb') as stream:
            try:
                with gzip.GzipFile(filename='',fileobj=stream,mode='wb',mtime=0,compresslevel=5) as gz:
                    gz.write(struct.pack('<I',len(header))+header)
                    shutil.copyfileobj(spool,gz)
            except BaseException:
                stream.close();out.unlink(missing_ok=True);raise
    return meta

def load_rows(path):
    rows=json.loads(Path(path).read_text())
    for row in rows:
        for key in ['t1','t1c','t2','flair','gt','prediction']:
            if key in row:
                row[key]=str((Path(path).resolve().parent/row[key]).resolve())
    return rows

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest');p.add_argument('out')
    p.add_argument('--registered',action='store_true',help='Only after independent shared-space registration QC')
    args=p.parse_args()
    os.umask(0o077)
    result=pack(load_rows(args.manifest),args.out,registered=args.registered)
    print('Packed',len(result),'visits. Keep the review file private.')
