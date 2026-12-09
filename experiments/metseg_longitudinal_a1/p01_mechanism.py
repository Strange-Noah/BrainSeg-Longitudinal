"""Explore P01's verified native probability archives without model execution."""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial.distance import cdist
from scipy.special import expit

from evaluator import assign, mask_metrics
from metro import point
from research.evaluate import evaluate
from run_pilot import dice_pair, groups
from runner import hash_file, validate_result
from p01_instances import CONNECTIVITY, physical, separate

LOW = (.05,.10,.20,.30,.40,.50,.60,.70,.80,.90)
THRESHOLD = (*LOW,.95,.99)
BASE_LOW, BASE_HIGH = .50, .99
BUDGETS = (0,1,3,5,9,13,20)
RADII = (2,5,10)
BOUNDARY_MM = 1.0


def flat(coords, shape):
    return np.sort(np.ravel_multi_index(coords.T,shape))


def catalog(bank, truth, affine, shape, probability):
    keys, targets = list(bank), list(truth)
    centers=np.asarray([physical(v.mean(0),affine) for v in bank.values()]).reshape(-1,3)
    target_centers=np.asarray([physical(v.mean(0),affine) for v in truth.values()]).reshape(-1,3)
    distances=cdist(centers,target_centers)
    gt_keys=[flat(v,shape) for v in truth.values()]
    masks={k:flat(bank[k],shape) for k in keys}
    overlap=np.array([[np.intersect1d(masks[k],t,assume_unique=True).size for t in gt_keys]
                       for k in keys],np.int64).reshape(distances.shape)
    peaks=np.asarray([probability.flat[masks[k]].max() for k in keys],np.float32)
    fixed=np.zeros(len(keys),bool)
    for i,_ in assign(distances,distances<=5):
        fixed[i]=True
    infos=[]
    for i,key in enumerate(keys):
        voxels=bank[key]
        high=voxels[probability[tuple(voxels.T)]>=np.float32(.90)]
        infos.append(dict(id=key,n=len(voxels),peak=float(peaks[i]),center=centers[i].tolist(),
             high_center=physical(high.mean(0),affine).tolist() if len(high) else None,
             intersections={t:int(overlap[i,j]) for j,t in enumerate(targets) if overlap[i,j]},
             merged=bool(np.count_nonzero(overlap[i])>1)))
    return peaks,distances,overlap,fixed,masks,infos


def classification(bank, truth, affine, shape, probability):
    peaks,d,overlap,fixed,masks,infos=catalog(bank,truth,affine,shape,probability)
    keys,targets=list(bank),list(truth)
    def score(threshold):
        r=point(peaks,threshold,d,overlap>0,fixed)
        r['accepted']=[keys[i] for i in r['accepted']]
        for lane in ('distance','overlap'):
            part=r[lane]
            part['pairs']=[[keys[i],targets[j]] for i,j in part['pairs']]
            paired={i for i,_ in part['pairs']}
            part['fp_ids']=[i for i in r['accepted'] if i not in paired]
        return r
    # Higher than every possible probability yields the empty operating point.
    scores=[1.000001,*[float(t) for t in sorted(set(peaks),reverse=True)]]
    curve=[dict(high=h,**score(h)) for h in scores]
    return score,curve,masks,infos


def envelope(rows):
    out={}
    for lane in ('overlap','distance'):
        out[lane]={}
        for budget in BUDGETS:
            chosen=max((r for r in rows if r[lane]['fp']<=budget),
                       key=lambda r:(r[lane]['tp'],-r[lane]['fp'],r['high']))
            out[lane][str(budget)]={'low':chosen.get('low'),'high':chosen['high'],**chosen[lane]}
    return out


def pareto(rows,lane):
    best={}
    for r in rows:
        n=r[lane]['fp']
        if n not in best or r[lane]['tp']>best[n][lane]['tp']:
            best[n]=r
    previous=-1
    result=[]
    for fp,r in sorted(best.items()):
        if r[lane]['tp']>previous:
            previous=r[lane]['tp']
            result.append({'low':r.get('low'),'high':r['high'],**r[lane]})
    return result


def component_metrics(bank, truth, work, shape, affine):
    pred=np.zeros(shape,bool)
    target=np.zeros(shape,bool)
    for voxels in bank.values():pred[tuple(voxels.T)]=True
    for voxels in truth.values():target[tuple(voxels.T)]=True
    box=ndi.find_objects((pred|target).astype(np.uint8))[0]
    formal=evaluate(pred[box],target[box],affine)
    by_match={}
    for lane in ('overlap','distance'):
        by_match[lane]={t:mask_metrics(*dice_pair(bank[k],truth[t]),affine) for k,t in work[lane]['pairs']}
    return formal,by_match


def link(old,new):
    edges=[]
    for parent,a in old.items():
        for child,b in new.items():
            overlap=len(np.intersect1d(a,b,assume_unique=True))
            if overlap:
                edges.append(dict(parent=parent,child=child,n=overlap,iou=overlap/(len(a)+len(b)-overlap)))
    return edges


def lesion_stats(probability, truth, banks, metadata, affine, stratum):
    out={}
    for i,coords in truth.items():
        values=probability[tuple(coords.T)]
        high=coords[values>=np.float32(.90)]
        row=dict(stratum=stratum[str(i)],peak=float(values.max()),mean=float(values.mean()),p90=float(np.quantile(values,.9)),
                 fractions={str(t):float(np.mean(values>=np.float32(t))) for t in THRESHOLD},
                 high_centroid=physical(high.mean(0),affine).tolist() if len(high) else None,
                 candidates={})
        for low,bank in banks.items():
            data=[]
            for c in metadata[low]:
                hit=c['intersections'].get(i,0)
                distance=np.linalg.norm(physical(coords,affine)-c['center'],axis=1)
                if not hit and distance.min()>max(RADII):
                    continue
                data.append(dict(id=c['id'],covered_voxels=hit,coverage=hit/len(coords),merge=c['merged'],
                                 centroid_distance_mm=float(np.linalg.norm(physical(coords.mean(0),affine)-c['center'])),
                                 accepted=c['peak']>=np.float32(BASE_HIGH),
                                 single_roi_coverage={str(r):float(np.mean(distance<=r)) for r in RADII}))
            row['candidates'][str(low)]=data
        out[i]=row
    return out


def border(mask,affine):
    inverse=np.linalg.inv(affine[:3,:3])
    span=np.ceil(BOUNDARY_MM*np.linalg.norm(inverse,axis=1)).astype(int)
    grid=np.stack(np.meshgrid(*(np.arange(-s,s+1) for s in span),indexing='ij'),axis=-1)
    footprint=np.linalg.norm(grid@affine[:3,:3].T,axis=-1)<=BOUNDARY_MM+1e-7
    return ndi.binary_dilation(mask,structure=footprint),ndi.binary_erosion(mask,structure=footprint)


def zone_stats(start,end,support,start_mask,end_mask,hint,truth,affine):
    outer,inner=border(hint,affine)
    total={k:[0,0.,0,0] for k in ('interior','boundary_1mm','exterior')}
    width=16
    for first in range(0,start.shape[0],width):
        d=np.s_[first:first+width]
        regions=(inner[d],outer[d]&~inner[d],~outer[d])
        delta=end[d]-start[d]
        added=end_mask[d]&~start_mask[d]
        lost=start_mask[d]&~end_mask[d]
        for name,region in zip(total,regions):
            use=region&support[d]
            row=total[name]
            row[0]+=int(use.sum())
            row[1]+=float(np.sum(delta,where=use,dtype=np.float64))
            row[2]+=int((use&added).sum())
            row[3]+=int((use&lost).sum())
    zones={k:dict(n=v[0],delta_mean=v[1]/v[0] if v[0] else None,added=v[2],lost=v[3]) for k,v in total.items()}
    both=(hint|end_mask)
    box=ndi.find_objects(both.astype(np.uint8))[0]
    agreement=mask_metrics(end_mask[box],hint[box],affine)
    missing=truth&~hint
    excess=hint&~truth
    mr=int(missing.sum())
    er=int(excess.sum())
    def dice(a,b):
        return 2*int((a&b).sum())/int(a.sum()+b.sum())
    return dict(zones=zones,prompt_agreement=agreement,missing_n=mr,excess_n=er,
                R_missing=float((end_mask&missing).sum()/mr) if mr else None,
                R_reject=1-float((end_mask&excess).sum()/er) if er else None,
                D_refine=dice(end_mask,truth)-dice(hint,truth))


def run(spec, output, assignment_output):
    for key,path in {'reference':spec['reference'],'gt':spec['gt'],'historical_gt':spec['historical_gt'],
                     **spec['prompts']}.items():
        if hash_file(path)!=spec['input_hashes'][key]:
            raise ValueError('Frozen MRI, reference label or prompt SHA changed')
    ref=nib.load(spec['reference'])
    affine,shape=ref.affine,ref.shape
    gt=nib.load(spec['gt'])
    old=nib.load(spec['historical_gt'])
    for image in (gt,old):
        if image.shape!=shape or not np.allclose(image.affine,affine,atol=1e-5,rtol=0):
            raise ValueError('Inputs do not occupy the same L0 native grid')
    truth_mask=np.asarray(gt.dataobj)==3
    truth=groups(ndi.label(truth_mask,CONNECTIVITY)[0])
    previous=groups(ndi.label(np.asarray(old.dataobj)==3,CONNECTIVITY)[0])
    prev_centers=[v.mean(0) for v in previous.values()]
    gt_centers=[v.mean(0) for v in truth.values()]
    strata=spec['strata']
    if set(strata)!=set(map(str,truth)):
        raise ValueError('Frozen GT lineage changed')
    arm_data,transition,methods,assignments_out,links={},{},{},{},{}
    last,last_mask,last_banks,last_name=None,None,None,None
    support=np.zeros(shape,bool)
    for arm in ('P0','P1','P2'):
        f=spec['archives'][arm]
        if hash_file(f['path'])!=f['sha256']:
            raise ValueError('Frozen probability object SHA changed')
        validate_result(f['path'],spec['reference'])
        probability=np.zeros(shape,np.float32)
        with np.load(f['path'],allow_pickle=False) as n:
            pos=n['pos']
            if last is None:
                support.flat[pos]=True
            elif np.count_nonzero(support)!=len(pos) or not support.flat[pos].all():
                raise ValueError('Expected common native probability support')
            logits=n['logit']
            for first in range(0,len(pos),2**20):
                section=slice(first,first+2**20)
                probability.flat[pos[section]]=expit(logits[section].astype(np.float64)).astype(np.float32)
        del pos,logits
        print(arm,'validated and decoded',flush=True)
        banks,infos,curves,mask_banks={}, {}, {}, {}
        frozen_work=None
        for low in LOW:
            bank=groups(ndi.label(probability>=np.float32(low),CONNECTIVITY)[0])
            score,curve,masks,rows=classification(bank,truth,affine,shape,probability)
            for row in curve:row['low']=low
            banks[low],infos[low],curves[low],mask_banks[low]=bank,rows,curve,masks
            if low==BASE_LOW:
                frozen_work=score(BASE_HIGH)
        fixed=banks[BASE_LOW]
        accepted={k:fixed[k] for k in frozen_work['accepted']}
        base_mask=np.zeros(shape,bool)
        for v in accepted.values():base_mask[tuple(v.T)]=True
        all_rows=[r for curve in curves.values() for r in curve]
        arm_data[arm]=dict(lesions=lesion_stats(probability,truth,banks,infos,affine,strata),
                           work=frozen_work,curves=curves,fixed_budget=envelope(curves[BASE_LOW]),
                           grid_budget=envelope(all_rows),candidates=infos,
                           pareto={lane:pareto(all_rows,lane) for lane in ('overlap','distance')},
                           threshold_links={f'{x}->{y}':link(mask_banks[x],mask_banks[y])
                                            for x,y in zip(LOW,LOW[1:])})
        for t in truth:
            row=arm_data[arm]['lesions'][t]
            row['matches']={method:[p for p in frozen_work[method]['pairs'] if p[1]==t]
                            for method in ('overlap','distance')}
            if last is not None:
                b=truth[t]
                diff=probability[tuple(b.T)]-last[tuple(b.T)]
                row['delta_previous']={f'q{q}':float(np.quantile(diff,q/100)) for q in (0,10,50,90,100)}
                row['delta_previous']['mean']=float(diff.mean())
        if last is not None:
            hin=nib.load(spec['prompts'][arm])
            if hin.shape!=shape or not np.allclose(hin.affine,affine,atol=1e-5,rtol=0):
                raise ValueError('Prompt changed native frame')
            hint=np.asarray(hin.dataobj)>0
            contrast=f'{last_name}->{arm}'
            transition[contrast]=zone_stats(last,probability,support,last_mask,base_mask,hint,truth_mask,affine)
            prior_overlap=arm_data[last_name]['work']['overlap']
            overlap=frozen_work['overlap']
            transition[contrast]['tp_added']=sorted({j for _,j in overlap['pairs']}-{j for _,j in prior_overlap['pairs']})
            transition[contrast]['tp_lost']=sorted({j for _,j in prior_overlap['pairs']}-{j for _,j in overlap['pairs']})
            all_edges=link(last_banks,mask_banks[BASE_LOW])
            old_fp=set(prior_overlap['fp_ids']);new_fp=set(overlap['fp_ids'])
            fp_edges=[edge for edge in all_edges if edge['parent'] in old_fp and edge['child'] in new_fp]
            transition[contrast]['fp_support_links']=fp_edges
            old_ids,new_ids=sorted(old_fp),sorted(new_fp)
            mapping={(e['parent'],e['child']):e['iou'] for e in fp_edges}
            iou=np.array([[mapping.get((a,b),0.) for b in new_ids] for a in old_ids]).reshape(len(old_ids),len(new_ids))
            pairs=[(old_ids[i],new_ids[j]) for i,j in assign(1-iou,iou>0)]
            transition[contrast]['fp_paired']=pairs
            transition[contrast]['fp_added']=sorted(new_fp-{b for _,b in pairs})
            transition[contrast]['fp_lost']=sorted(old_fp-{a for a,_ in pairs})
            links[contrast]=all_edges
        last,last_mask,last_banks,last_name=probability,base_mask,mask_banks[BASE_LOW],arm
        del banks
        instances={f'I{i}':{} for i in range(5)}
        lineage={f'I{i}':{} for i in range(5)}
        trees={}
        for parent,coords in accepted.items():
            separated,tree_nodes=separate(coords,probability,affine,prev_centers,gt_centers)
            trees[parent]=tree_nodes
            for method,(part,detail) in separated.items():
                children=[]
                for label in range(1,int(part.max())+1):
                    ident=f'{parent}.{label}'
                    voxels=coords[part==label]
                    instances[method][ident]=voxels
                    children.append(ident)
                    assignments_out[f'{arm}_{method}_{ident}']=flat(voxels,shape)
                lineage[method][parent]={'children':children,**detail}
        methods[arm]={}
        for method,bank in instances.items():
            score,curve,_,records=classification(bank,truth,affine,shape,probability)
            # The accepted parent may split into children whose peak is below .99. Evaluate them
            # explicitly at the inherited operating point and also retain a child-peak curve.
            working=score(0)
            team,contours=component_metrics(bank,truth,working,shape,affine)
            methods[arm][method]=dict(working=working,team_semantic=team,contours=contours,
                                      candidate_curve=curve,children=records,lineage=lineage[method])
        arm_data[arm]['trees']=trees
        print(arm,'measured',len(accepted),'accepted parents',flush=True)
    record=dict(arms=arm_data,transition=transition,cross_arm_lineage=links,separation=methods,
                provenance={k:{a:h for a,h in v.items() if a!='path'} for k,v in spec['archives'].items()},settings=dict(low=LOW,high=BASE_HIGH,budgets=BUDGETS,
                                                         gt_instances=len(truth),history_seeds=len(previous)))
    np.savez_compressed(assignment_output,**assignments_out)
    output.write_text(json.dumps(record,allow_nan=False,default=lambda v:v.tolist()))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('spec',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('assignments',type=Path)
    args=p.parse_args()
    run(json.loads(args.spec.read_bytes()),args.output,args.assignments)
