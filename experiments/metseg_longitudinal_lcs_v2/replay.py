"""CPU replay of frozen Validation predictions and accepted transforms."""
import argparse
import json
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage
from scipy.special import expit

from evaluator import assign, distances, localize, world
from metro import bank_model, point, prior_distance
from run_pilot import load_visit, groups, oracle, dice_pair
from rigid import warp
from synthmorph_cpu import field_data, pull_resample

STRUCT=np.ones((3,3,3),bool)
SETTINGS=((0,.75),(1,.65),(1,.75),(1,.85),(2,.75))
VOLUMES=(0,.25,.5,1,2,5,10,27)
FLOORS=(.20,.01,.01)


def xyz(coords,affine,shift,shape):
    # Inverse nearest-neighbor rounding defines which integer output voxel owns a source voxel.
    delta=np.linalg.solve(affine[:3,:3],shift)
    index=-np.floor(-delta+.5).astype(int)
    new=coords+index
    valid=((new>=0)&(new<shape)).all(1)
    return new[valid],affine[:3,:3]@index,int((~valid).sum())


def offset_vectors():
    directions=np.r_[np.eye(3),-np.eye(3)]
    random=np.random.default_rng(20261208).normal(size=(2,3))
    random/=np.linalg.norm(random,axis=1)[:,None]
    return [np.zeros(3)]+[direction*m for direction in np.r_[directions,random] for m in (1,2,3,5)]


def masks_metrics(bank,gt,accepted,aff,shape):
    dc,overlap,fixed,_=bank_model(bank,gt,aff)
    pairs=point(np.asarray(accepted),1,dc,overlap,fixed)
    b=list(bank); t=list(gt)
    out={}
    for i,j in pairs['distance']['pairs']:
        x,y=dice_pair(bank[b[i]],gt[t[j]])
        out[t[j]]=dict(candidate=b[i],**mask_metrics(x,y,aff))
    return out


def view_data(cache,visit,ref):
    for view,floor in zip(('v3','cor','sag'),FLOORS):
        with np.load(cache/f'{visit}-{view}.npz',allow_pickle=False) as f:
            assert tuple(f['shape'])==ref.shape and np.allclose(f['affine'],ref.affine,atol=1e-5)
            pos=f['pos']
            prob=expit(f['logit'].astype(np.float64)).astype(np.float32)
        yield view,floor,pos,prob


def make_bank(p,valid,low):
    label,n=ndimage.label(valid&(p>=low),structure=STRUCT)
    scores=np.array(ndimage.maximum(p,label,np.arange(1,n+1))) if n else np.empty(0)
    return groups(label),scores


def replay_views(cache,i,ref,gt,bank):
    shape=ref.shape
    raw=np.zeros(shape,np.float64)
    clipped=np.zeros(shape,np.float64)
    high=np.zeros(shape,np.float32)
    weighted=np.zeros(shape,np.float64)
    valid=np.zeros(shape,bool)
    union=valid.copy()
    output={}; banks={}
    def evaluate(name,values,support,low=.30):
        comp,scores=make_bank(values,support,low)
        dc,ov,fixed,_=bank_model(comp,gt,ref.affine)
        output[name]={str(t):point(scores,t,dc,ov,fixed) for t in (.65,.75,.85)}
        banks[name]=(comp,scores)
    features={key:{'views':{}} for key in bank}
    for ind,(name,floor,pos,probs) in enumerate(view_data(cache,i,ref)):
        p=np.zeros(shape,np.float32)
        support=np.zeros(shape,bool)
        p.flat[pos]=probs
        support.flat[pos]=True
        valid|=support
        raw+=p
        for k,v in bank.items():
            q=p[tuple(v.T)]; mask=support[tuple(v.T)]
            features[k]['views'][name]=dict(peak=float(q[mask].max()) if mask.any() else None,
                                          support=float(mask.mean()))
        np.maximum(p,high,out=high)
        union|=support&(p>=.30)
        evaluate(name,p,support)
        p[(p<floor)|~support]=floor/2
        clipped+=p
        weighted+=p*(.5 if ind==0 else .25)
    for name,p,low in [('mean_clipped',clipped/3,.30),('mean_raw',raw/3,.30),('maximum',high,.30),
                       ('axial_half',weighted,.30),('low_020',clipped/3,.20),('low_040',clipped/3,.40)]:
        evaluate(name,p.astype(np.float32),valid,low)
    # Distinct from voxel union: pool per-view objects, then greedily keep higher-scored centers.
    dedup={}; scores=[]; center=[]
    ranked=sorted(((float(score),name,k,v) for name in ('v3','cor','sag')
                   for (k,v),score in zip(banks[name][0].items(),banks[name][1])),
                  key=lambda row:(-row[0],row[1],row[2]))
    for score,name,k,v in ranked:
        pt=world(v,ref.affine).mean(0)
        if any(np.linalg.norm(pt-c)<=2 for c in center):continue
        dedup[f'{name}/{k}']=v; center.append(pt); scores.append(score)
    dc,ov,fixed,_=bank_model(dedup,gt,ref.affine)
    output['candidate_union_2mm']={str(t):point(np.asarray(scores),t,dc,ov,fixed) for t in (.65,.75,.85)}
    vol=abs(np.linalg.det(ref.affine[:3,:3]))
    standard,ss=banks['mean_clipped']
    dc,ov,fixed,_=bank_model(standard,gt,ref.affine)
    volumes=np.array([len(v)*vol for v in standard.values()])
    output['size_filter']={str(t):point(np.where(volumes>=t,ss,-1),.85,dc,ov,fixed) for t in VOLUMES}
    for k,v in bank.items():
        raw_values=(raw[tuple(v.T)]/3)
        x,y,z=[ref.affine[:3,j] for j in range(3)]
        face=(np.linalg.norm(np.cross(y,z)),np.linalg.norm(np.cross(x,z)),np.linalg.norm(np.cross(x,y)))
        box,_=dice_pair(v,v)
        area=sum(float(np.abs(np.diff(np.pad(box.astype(np.int8),1),axis=j)).sum())*a for j,a in enumerate(face))
        volume=len(v)*vol
        features[k].update(physical_volume_mm3=float(volume),surface_area_mm2=area,
            compactness=float(36*np.pi*volume**2/area**3),mean=float(raw_values.mean()),
            peak=float(raw_values.max()),p90=float(np.quantile(raw_values,.9)))
    return output,features


def compute(root,cache,i):
    started=time.monotonic()
    ref,g,c,s=load_visit(root,cache,i)
    bank,truth=groups(c),groups(g)
    score=np.asarray(s)
    dc,ov,fixed,catalog=bank_model(bank,truth,ref.affine)
    ordered={k:bank[k] for k in sorted(bank,key=lambda k:(-score[k-1],k))}
    report=dict(slot=i,catalog=catalog,scores=s,localization=localize(ordered,truth,ref.affine,ref.shape),
                ordinary={str(t):point(score,t,dc,ov,fixed) for t in sorted(set(s)|{.85})})
    report['views'],report['features']=replay_views(cache,i,ref,truth,bank)
    if i not in (1,3,4):
        report['seconds']=time.monotonic()-started
        return report
    old,old_gt,old_p,old_scores=load_visit(root,cache,i-1)
    assert old.shape==ref.shape and np.allclose(old.affine,ref.affine,atol=1e-5)
    old_p[~np.r_[False,np.asarray(old_scores)>=.85][old_p]]=0
    reviewed,predicted=groups(old_gt),groups(old_p)
    prior={'reviewed':np.argwhere(old_gt>0),'predicted':np.argwhere(old_p>0)}
    receipt=json.loads((root/f'comparison-pair{i}.json').read_text())
    strict={a['strict_history_id']:a['target_id'] for a in receipt['methods']['R0']['lesions'] if a['strict_history_id'] is not None}
    report['strict']=strict
    report['registration']={}
    for name,item in receipt['methods'].items():
        if name=='R2':
            forward=field_data(root/f'R2-pair{i}/current-to-history.nii.gz',old)
            pull=field_data(root/f'R2-pair{i}/history-to-current.nii.gz',ref)
            def remap(image):
                return pull_resample(image,old.affine,ref.affine,pull,order=0)
            def mapped(center):
                delta=[ndimage.map_coordinates(forward[...,j],center[:,None],order=1,prefilter=False)[0] for j in range(3)]
                return world(center,old.affine)+delta
        else:
            matrix=np.asarray(item['forward'])
            def remap(image):
                return warp(image,old.affine,ref.affine,ref.shape,matrix,order=0)
            def mapped(center):
                return world(world(center,old.affine),matrix)
        results={}
        for mode,data,source in [('reviewed',old_gt,reviewed),('predicted',old_p,predicted)]:
            instances=groups(remap(data))
            loc=localize(instances,truth,ref.affine,ref.shape)
            rows=[]
            scale=abs(np.linalg.det(ref.affine[:3,:3]))
            for k,v in source.items():
                q=instances.get(k)
                center=mapped(v.mean(0))
                render=world(q,ref.affine).mean(0) if q is not None else None
                row=dict(id=k,physical_center=center.tolist(),rendered_center=render.tolist() if render is not None else None,
                         center_gap=float(np.linalg.norm(center-render)) if render is not None else None,
                         input_mm3=len(v)*scale,rendered_mm3=len(q)*scale if q is not None else 0.,
                         lost=q is None)
                if q is not None:
                    x,_=dice_pair(q,q)
                    row['rendered_components']=ndimage.label(x,structure=STRUCT)[1]
                if mode=='reviewed' and k in strict:
                    row['strict_target']=strict[k]
                    row['strict_center_error']=float(np.linalg.norm(center-world(truth[strict[k]],ref.affine).mean(0)))
                rows.append(row)
            results[mode]=dict(localization=loc,instances=rows)
        report['registration'][name]=results
        if name=='R2':
            del pull,forward
    d={mode:prior_distance(bank,q,ref.affine) for mode,q in prior.items()}
    def bpoint(dist,r=1,h=.75):
        return point(score-np.where(dist<=r,h,.85),0,dc,ov,fixed)
    report['metro']={}
    for mode,distance in d.items():
        # Sweep a continuous rank score with fixed maximum probability bonus.
        continuous=score+.10*np.exp(-distance/2)
        report['metro'][mode]=dict(
            discrete={f'{r}mm_{p}':bpoint(distance,r,p) for r,p in SETTINGS},
            continuous={str(t):point(continuous,t,dc,ov,fixed) for t in sorted(set(continuous)|{.85})},
            distances=[float(x) if np.isfinite(x) else None for x in distance])
        for idx,k in enumerate(bank):
            report['features'][k][f'{mode}_history_distance_mm']=report['metro'][mode]['distances'][idx]
    ce=[]; shifts={}
    for k,v in reviewed.items():
        delta=world(truth[strict[k]],ref.affine).mean(0)-world(v,ref.affine).mean(0) if k in strict else np.zeros(3)
        q,actual,lost=xyz(v,ref.affine,delta,ref.shape)
        ce.append(q)
        if k in strict:
            shifts[k]=dict(requested_mm=delta.tolist(),rendered_mm=actual.tolist(),lost_voxels=lost)
    ce=np.concatenate(ce) if ce else np.empty((0,3),int)
    prompts={'O0':np.empty((0,3),int),'O1':prior['predicted'],'O2':prior['reviewed'],'O3a':ce,
             'O3b':oracle(ref,reviewed,truth,strict,False),'O4':oracle(ref,reviewed,truth,strict,True)}
    report['oracle']={}
    has_current=ov.any(0)
    for name,q in prompts.items():
        tree=nib.affines.apply_affine(ref.affine,q)
        from scipy.spatial import cKDTree
        kd=cKDTree(tree)
        historic=[bool((kd.query(world(t,ref.affine))[0]<=1).any()) for t in truth.values()]
        report['oracle'][name]=dict(B=bpoint(prior_distance(bank,q,ref.affine)),
            target_support={k:[h,bool(c)] for k,h,c in zip(truth,historic,has_current)},
            strict=sorted(strict.values()))
    report['centroid_shift']=shifts
    perturb=[]
    arr=old.get_fdata(dtype=np.float32)
    current=ref.get_fdata(dtype=np.float32)
    grid=np.argwhere(current[::8,::8,::8]>0)*8
    vals=current[tuple(grid.T)]
    v=vals/np.median(vals)
    samples=[]
    vectors=offset_vectors()
    for delta in vectors:
        off=np.linalg.solve(ref.affine[:3,:3],delta)
        samples.append(ndimage.map_coordinates(arr,(grid-off).T,order=1,prefilter=False))
    common=np.all(np.asarray(samples)>0,axis=0)
    for delta,sample in zip(vectors,samples):
        points,rendered,lost=xyz(prior['predicted'],ref.affine,delta,ref.shape)
        moved={k:xyz(p,ref.affine,delta,ref.shape)[0] for k,p in predicted.items()}
        moved={k:p for k,p in moved.items() if len(p)}
        centers=[world(p,ref.affine).mean(0) for p in moved.values()]
        drift,_,_=distances(centers,[world(t,ref.affine) for t in truth.values()],ref.affine)
        def diff(key):
            return float(np.mean(abs(v[key]-sample[key]/np.median(sample[key])))) if key.any() else None
        perturb.append(dict(requested_mm=delta.tolist(),rendered_mm=rendered.tolist(),
            subvoxel_mm=float(np.linalg.norm(delta-rendered)),lost_voxels=lost,
            matched_5mm=len(assign(drift,drift<=5)),joint_B=bpoint(prior_distance(bank,points,ref.affine)),
            own_support=int((sample>0).sum()),shared_support=int(common.sum()),
            own_l1=diff(sample>0),shared_l1=diff(common)))
    report['perturbation']=perturb
    anatomy=np.asarray(nib.load(root/f'visit{i}/anatomy.nii.gz').dataobj)
    old_scale,new_scale=np.median(arr[arr>0]),np.median(current[current>0])
    for k,coords in bank.items():
        xyz0=np.rint(coords.mean(0)).astype(int)
        report['features'][k]['anatomy_label']=int(anatomy[tuple(xyz0)])
        if len(coords):
            old_signal=arr[tuple(coords.T)]
            new_signal=current[tuple(coords.T)]
            mask=(old_signal>0)&(new_signal>0)
            report['features'][k]['local_temporal_l1']=float(np.mean(
                abs(old_signal[mask]/old_scale-new_signal[mask]/new_scale))) if mask.any() else None
    report['seconds']=time.monotonic()-started
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('root','cache','output'):p.add_argument(key,type=Path)
    p.add_argument('visit',type=int,choices=range(5))
    a=p.parse_args()
    result=compute(a.root,a.cache,a.visit)
    a.output.write_text(json.dumps(result,allow_nan=False,default=lambda x:x.tolist())+'\n')
    print(a.visit,round(result['seconds'],2),flush=True)
