"""CPU analysis of the accepted pilot. All component records are private."""
import argparse
import json
from pathlib import Path
import numpy as np
import nibabel as nib
from scipy import ndimage, signal
from scipy.spatial import cKDTree

from compare import probability
from evaluate_lcs import world, localization, match, classification, segmentation, volume_change
from rigid import warp
from synthmorph_cpu import field_data, pull_resample

STRUCTURE=np.ones((3,3,3),bool)


def groups(labels):
    output={}
    for i,roi in enumerate(ndimage.find_objects(labels),1):
        if roi is not None:
            output[i]=np.argwhere(labels[roi]==i)+[s.start for s in roi]
    return output


def locate(items, truth, ref):
    pts=[world(v,ref.affine) for v in items.values()]
    actual=[world(v,ref.affine) for v in truth.values()]
    out=localization([x.mean(0) for x in pts],actual,ref.affine,ref.shape)
    for row in out['radii'].values():
        row['matches']=[[list(items)[a],list(truth)[b],d] for a,b,d in row['matches']]
    out['gt_ids']=list(truth)
    out['candidate_ids']=list(items)
    return out


def dice_pair(a,b):
    low=np.minimum(a.min(0),b.min(0))
    high=np.maximum(a.max(0),b.max(0))
    shape=tuple(high-low+1)
    x=np.zeros(shape,bool)
    y=x.copy()
    x[tuple((a-low).T)]=True
    y[tuple((b-low).T)]=True
    return x,y


def load_visit(root,cache,i):
    ref=nib.load(root/f'visit{i}/T1c.nii.gz')
    seg=nib.load(root/f'visit{i}/gt.nii.gz')
    assert seg.shape==ref.shape and np.allclose(seg.affine,ref.affine)
    annotated=np.asarray(seg.dataobj)==3
    gt,_=ndimage.label(annotated,structure=STRUCTURE)
    p,valid=probability(cache,i,ref)
    labels,n=ndimage.label(valid&(p>=.30),structure=STRUCTURE)
    scores=ndimage.maximum(p,labels,np.arange(1,n+1)).tolist() if n else []
    return ref,gt,labels,scores


def oracle(reviewed,historical,current,strict,exact):
    parts=[]
    for k,a in historical.items():
        if k not in strict:
            parts.append(a)
            continue
        b=current[strict[k]]
        if exact:
            parts.append(b)
            continue
        lo=a.min(0); hi=b.min(0)
        x=np.zeros(a.max(0)-lo+1,bool); x[tuple((a-lo).T)]=True
        y=np.zeros(b.max(0)-hi+1,bool); y[tuple((b-hi).T)]=True
        corr=np.rint(signal.fftconvolve(y,x[::-1,::-1,::-1],mode='full'))
        delta=np.argwhere(corr==corr.max())-(np.array(x.shape)-1)+hi-lo
        index=np.argmin(np.linalg.norm(delta @ reviewed.affine[:3,:3].T,axis=1))
        parts.append(a+delta[index])
    return np.concatenate(parts) if parts else np.empty((0,3),int)


def run_target(root,cache,i):
    ref,g,c,scores=load_visit(root,cache,i)
    truth,bank=groups(g),groups(c)
    la=locate(bank,truth,ref)
    linked={a:b for a,b,_ in la['radii']['5']['matches']}
    overlap={}
    for j,coords in bank.items():
        overlap[j]=[int(x) for x in np.unique(g[tuple(coords.T)]) if x]
    label=[j in linked for j in bank]
    _,near=match([world(x,ref.affine).mean(0) for x in bank.values()],
                 [world(x,ref.affine).mean(0) for x in truth.values()],5)
    merge=[j for j,ids in overlap.items() if len(ids)>1]
    split=[t for t in truth if sum(t in ids for ids in overlap.values())>1]
    output=dict(slot=i,localization=la,labels=label,scores=scores,
                duplicate_candidates=[j for j,q in zip(bank,near.any(axis=1)) if q and j not in linked],
                overlap=overlap,merges=merge,splits=split,conditions={})
    if i not in (1,3,4):
        return output
    old,gt_old,c_old,score_old=load_visit(root,cache,i-1)
    assert old.shape==ref.shape and np.allclose(old.affine,ref.affine)
    old_parts=groups(gt_old)
    old_pred=c_old.copy()
    old_pred[~np.r_[False,np.asarray(score_old)>=.85][old_pred]]=0
    hist_groups=groups(old_pred)
    receipt=json.loads((root/f'comparison-pair{i}.json').read_text())
    strict={row['strict_history_id']:row['target_id'] for row in receipt['methods']['R0']['lesions']
            if row['strict_history_id'] is not None}
    output['strict_history']=strict
    output['registrations']={}
    seg={}
    for method,r in receipt['methods'].items():
        if method=='R2':
            f=field_data(root/f'R2-pair{i}'/'history-to-current.nii.gz',ref)
            moved=pull_resample(gt_old,old.affine,ref.affine,f,order=0)
            del f
        elif method=='R0':
            moved=gt_old
        else:
            moved=warp(gt_old,old.affine,ref.affine,ref.shape,np.asarray(r['forward']),order=0)
        instances=groups(moved)
        loc=locate(instances,truth,ref)
        loc['lost_history_ids']=sorted(set(old_parts)-set(instances))
        output['registrations'][method]=loc
        seg[method]=instances
    common=set.intersection(*[set(b for _,b,_ in output['registrations'][m]['radii']['5']['matches']) for m in seg])
    for method,inst in seg.items():
        loc=output['registrations'][method]
        loc['common_segmentation']={}
        for a,b,_ in loc['radii']['5']['matches']:
            if b in common:
                x,y=dice_pair(inst[a],truth[b])
                metric=segmentation(x,y,ref.affine)
                loc['common_segmentation'][b]=metric
                source=next((k for k,v in strict.items() if v==b),None)
                if source==a:
                    loc.setdefault('strict_volume_change',{})[b]=volume_change({'signed_volume_mm3':0.},metric)
    review=np.argwhere(gt_old>0)
    pred=np.argwhere(old_pred>0)
    candidate_world=[world(x,ref.affine) for x in bank.values()]
    def arm(points,radius=1):
        tree=cKDTree(world(points,ref.affine))
        supported=[bool(np.any(tree.query(vox)[0]<=radius)) for vox in candidate_world]
        take=(np.asarray(scores)>=np.where(supported,.75,.85))
        positive=np.asarray(label,bool)
        return dict(tp=int(sum(take&positive)),fp=int(sum(take&~positive)),
                    accepted_ids=[j for j,a in zip(bank,take) if a],
                    supported_ids=[j for j,a in zip(bank,supported) if a])
    output['conditions']={
        'zero':arm(np.empty((0,3))),
        'predicted':arm(pred),
        'reviewed':arm(review),
        'location_oracle':arm(oracle(ref,old_parts,truth,strict,False)),
        'mask_oracle':arm(oracle(ref,old_parts,truth,strict,True)),
        'predicted_tolerance_2mm':arm(pred,2),
    }
    output['perturbation']={}
    moving=old.get_fdata(dtype=np.float32)
    current=ref.get_fdata(dtype=np.float32)
    navigator=np.argwhere(moving[::8,::8,::8]>0)*8
    src_sample=moving[tuple(navigator.T)]
    for shift in (-5,-2,0,2,5):
        off=np.linalg.solve(ref.affine[:3,:3],[shift,0,0])
        shifted=np.floor(pred+off+.5).astype(int)
        inside=((shifted>=0)&(shifted<ref.shape)).all(1)
        shifted=shifted[inside]
        land=np.column_stack([navigator[:,d]+off[d] for d in range(3)])
        normalized=ndimage.map_coordinates(current,land.T,order=1,prefilter=False)
        # Intensity residual limited to samples inside both nonzero MRI supports.
        valid=normalized>0
        image_delta=(float(np.mean(np.abs(src_sample[valid]/np.median(src_sample[valid])-
                     normalized[valid]/np.median(normalized[valid])))) if valid.any() else None)
        inst={}
        for j,points in hist_groups.items():
            q=np.floor(points+off+.5).astype(int)
            keep=((q>=0)&(q<ref.shape)).all(1)
            if keep.any():inst[j]=q[keep]
        output['perturbation'][shift]=dict(mask_only=arm(shifted),joint_mri_mask=arm(shifted),
                                          localization=locate(inst,truth,ref),
                                          joint_mri_normalized_l1=image_delta,
                                          joint_mri_support=int(valid.sum()),
                                          mask_fov_voxels_lost=int(len(pred)-len(shifted)),
                                          mask_roundtrip_drift_mm=float(np.linalg.norm(
                                              ref.affine[:3,:3] @ (np.floor(off+.5)+np.floor(-off+.5)))),
                                          mri_mask_offset_mm=abs(shift),
                                          requested_shift_mm=shift,
                                          rendered_shift_mm=world(np.floor(off+.5),ref.affine)-ref.affine[:3,3])
    return output


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('root','cache','out'):p.add_argument(n,type=Path)
    p.add_argument('--visit',type=int,required=True,choices=range(5))
    a=p.parse_args()
    data=run_target(a.root,a.cache,a.visit)
    a.out.write_text(json.dumps(data,allow_nan=False,default=lambda x:x.tolist())+'\n')
    print('L/C/S visit complete',a.visit,flush=True)
