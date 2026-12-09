"""Paired native-space measures for the planned Prompt refinement conditions."""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from scipy.special import expit

from p01_mechanism import classification, component_metrics
from refinement_prompts import footprint
from priors import CC, component_labels
from run_pilot import groups
from candidates import fusion_events
from runner import hash_file, validate_result


def correction(base, arm, missing, excess, *, background=None, other=None):
    def fraction(mask, outside):
        den=int(mask.sum())
        counts=[int(np.count_nonzero(x&mask)) for x in (base,arm)]
        scores=[(1-x/den if outside else x/den) if den else None for x in counts]
        return dict(region_n=den,baseline_foreground=counts[0],arm_foreground=counts[1],
                    baseline=scores[0],arm=scores[1],delta=scores[1]-scores[0] if den else None)
    scores = {'R_missing':fraction(missing,False),'R_reject':fraction(excess,True)}
    if background is not None:
        scores['R_reject_background'] = fraction(background, True)
        scores['other_lesion_occupancy'] = fraction(other, False)
    return scores


def differences(arm, reference):
    return {key: float(value-reference[key]) for key,value in arm.items()
            if isinstance(value,(int,float)) and not isinstance(value,bool)
            and isinstance(reference.get(key),(int,float))}


def perturbation(audit, arm):
    radius = float(np.cbrt(3*audit['gt_volume_mm3']/(4*np.pi)))
    actual_shift = float(np.linalg.norm(audit['actual_ras_mm']))
    epsilon = actual_shift if arm=='P5' else (0. if audit['status']=='erosion_not_applicable' else 1.)
    return dict(equivalent_radius_mm=radius, epsilon_mm=epsilon, normalized_epsilon=epsilon/radius,
                actual_centroid_shift_mm=actual_shift,
                delta_volume_mm3=audit['volume_mm3']-audit['gt_volume_mm3'],
                relative_volume_change=audit['volume_mm3']/audit['gt_volume_mm3']-1)


def instance_occupancy(coords, other, start):
    if coords is None or not other.any():
        return None
    local=coords-start
    valid=np.all((local>=0)&(local<other.shape),axis=1)
    return float(other[tuple(local[valid].T)].sum()/other.sum())



def following(u,v):
    squared=float(np.dot(u,u))
    if squared<=1e-12:
        return {'alpha':None,'e_perp_mm':None}
    alpha=float(np.dot(v,u)/squared)
    return {'alpha':alpha,'e_perp_mm':float(np.linalg.norm(v-alpha*u))}


def response(base,arm,mask):
    a,b=base[mask],arm[mask]
    if not a.size:
        return dict(n=0,baseline=None,arm=None,delta=None)
    def stats(p):
        return {'mean':float(p.mean(dtype=np.float64)),'peak':float(p.max()),'p90':float(np.quantile(p,.9))}
    return dict(n=len(a),baseline=stats(a),arm=stats(b),delta=stats(b-a))


def load_archive(entry,ref_path,shape):
    path=entry['path']
    if hash_file(path)!=entry['sha256']:
        raise ValueError('Readback archive identity mismatch')
    validate_result(path,ref_path)
    prob=np.zeros(shape,np.float32)
    support=np.zeros(shape,bool)
    with np.load(path,allow_pickle=False) as d:
        pos=d['pos']
        x=d['logit']
        support.flat[pos]=True
        for start in range(0,len(pos),2**20):
            chunk=slice(start,start+2**20)
            prob.flat[pos[chunk]]=expit(x[chunk].astype(np.float64)).astype(np.float32)
    return prob,support


def accepted(prob,truth,affine):
    bank=groups(ndi.label(prob>=np.float32(.50),CC)[0])
    score,curve,_,records=classification(bank,truth,affine,prob.shape,prob)
    point=score(.99)
    final={k:bank[k] for k in point['accepted']}
    semantic=np.zeros(prob.shape,bool)
    for pts in final.values():
        semantic[tuple(pts.T)]=True
    matches={j:[] for j in truth}
    for r in records:
        if r['id'] in final:
            for t in r['intersections']:
                matches[t].append(r)
    reliable={}
    state={}
    for t,items in matches.items():
        if not items:
            state[t]='missed_or_empty'
        elif len(items)>1:
            state[t]='split_or_overlap_ambiguous'
        elif items[0]['merged']:
            state[t]='merge_ambiguous'
        else:
            state[t]='unique'
            reliable[t]=final[items[0]['id']]
    return final,semantic,point,curve,reliable,state


def get_dice(truth,coords,shape):
    if not len(coords):
        return 0.
    a=np.ravel_multi_index(truth.T,shape)
    b=np.ravel_multi_index(coords.T,shape)
    return float(2*len(np.intersect1d(a,b,assume_unique=True))/(len(a)+len(b)))


def global_zones(base,arm,support,before,after,prompt,affine):
    kernel=footprint(affine,1.)
    eroded=ndi.binary_erosion(prompt,structure=kernel)
    dilated=ndi.binary_dilation(prompt,structure=kernel)
    out={name:[0,0.,0,0] for name in ('interior','boundary_1mm','exterior')}
    for start in range(0,base.shape[0],16):
        s=np.s_[start:start+16]
        d=arm[s]-base[s]
        for name,mask in zip(out,(eroded[s],dilated[s]&~eroded[s],~dilated[s])):
            use=mask&support[s]
            row=out[name]
            row[0]+=int(use.sum())
            row[1]+=float(np.sum(d,where=use,dtype=np.float64))
            row[2]+=int(np.count_nonzero(use&after[s]&~before[s]))
            row[3]+=int(np.count_nonzero(use&before[s]&~after[s]))
    return {k:dict(n=v[0],mean_delta=v[1]/v[0] if v[0] else None,added=v[2],lost=v[3]) for k,v in out.items()}


def aggregate(rows):
    groups={'prompt_eligible':lambda r:r['prompt']['eligible'],
            'prompt_ineligible':lambda r:not r['prompt']['eligible'],
            'common_detected':lambda r:r['state']['P0']==r['state']['arm']=='unique',
            'originally_missed':lambda r:r['state']['P0']=='missed_or_empty',
            'weak_response':lambda r:r['stratum']=='weak_axial',
            'normal_control':lambda r:r['stratum']=='normal_axial'}
    for stratum in ('weak_axial','normal_axial'):
        groups[f'eligible_{stratum}'] = (
            lambda r,group=stratum: r['prompt']['eligible'] and r['stratum']==group)
        for reference in ('P0','P2'):
            groups[f'eligible_common_{reference}_{stratum}'] = (
                lambda r,ref=reference,group=stratum: r['prompt']['eligible']
                and r['stratum']==group and r['state'][ref]==r['state']['arm']=='unique')
    summary={}
    for name,selected in groups.items():
        records=[r for r in rows.values() if selected(r)]
        metrics={}
        for key,fetch in (
            ('Delta_R_missing',lambda r:r['R_missing']['delta']),
            ('Delta_R_reject',lambda r:r['R_reject']['delta']),
            ('Delta_R_reject_background',lambda r:r['R_reject_background']['delta']),
            ('Delta_other_lesion_occupancy',lambda r:r['other_lesion_occupancy']['delta']),
            ('Delta_instance_other_lesion_error',lambda r:r['instance_other_lesion_error']['delta']),
            ('Delta_D_vs_P2',lambda r:r['Delta_D_vs_P2']),
            ('Delta_D_refine',lambda r:r['Delta_D_refine']),
            ('Delta_D_added',lambda r:r['Delta_D_added']),
            ('alpha',lambda r:r.get('following',{}).get('alpha')),
            ('e_perp_mm',lambda r:r.get('following',{}).get('e_perp_mm'))):
            values=[v for r in records if (v:=fetch(r)) is not None]
            metrics[key]=dict(n=len(values),mean=float(np.mean(values)) if values else None)
        summary[name]=dict(lesions=len(records),metrics=metrics)
    return summary


def run(spec):
    for file in (spec['reference'],spec['gt'],spec['geometry'],spec['supports'],*spec['prompts'].values()):
        if hash_file(file['path'])!=file['sha256']:
            raise ValueError('Truth or prompt fingerprint mismatch')
    ref_path=spec['reference']['path']
    ref=nib.load(ref_path)
    gt=nib.load(spec['gt']['path'])
    shape,affine=ref.shape,ref.affine
    if gt.shape!=shape or not np.allclose(gt.affine,affine,atol=1e-5,rtol=0):
        raise ValueError('GT geometry differs from the reference')
    truth_labels=component_labels(np.asarray(gt.dataobj))
    truth=groups(truth_labels)
    if set(map(str,truth))!=set(spec['strata']):
        raise ValueError('GT identity inventory differs from the prior experiment')
    geometry=json.loads(Path(spec['geometry']['path']).read_bytes())
    working=None
    if 'working_support' in spec:
        receipt=spec['working_support']
        if hash_file(receipt['path'])!=receipt['sha256']:
            raise ValueError('Working support receipt fingerprint mismatch')
        working=json.loads(Path(receipt['path']).read_bytes())
        observed=spec.get('worker_input_ready',{})
        for arm,rec in observed.items():
            if (rec['working_prior_nonzero']!=working['arms'][arm]['union_nonzero']
                or not np.isclose(rec['working_prior_voxel_mm3'],working['working_voxel_mm3'],atol=1e-9,rtol=0)):
                raise ValueError('CPU and worker prompt support differ')

    base,support=load_archive(spec['archives']['P0'],ref_path,shape)
    base_final,base_mask,base_work,_,base_unique,base_state=accepted(base,truth,affine)
    base_team,_=component_metrics(base_final,truth,base_work,shape,affine)
    exact,exact_support=load_archive(spec['archives']['P2'],ref_path,shape)
    if not np.array_equal(exact_support,support):
        raise ValueError('P0/P2 common support mismatch')
    exact_final,exact_mask,exact_work,_,exact_unique,exact_state=accepted(exact,truth,affine)
    exact_team,_=component_metrics(exact_final,truth,exact_work,shape,affine)
    del exact_support
    result={}
    linear=affine[:3,:3]
    margin=np.ceil(5*np.linalg.norm(np.linalg.inv(linear),axis=1)).astype(int)
    with np.load(spec['supports']['path'],allow_pickle=False) as masks:
        for arm in ('P3','P4','P5'):
            prob,arm_support=load_archive(spec['archives'][arm],ref_path,shape)
            if not np.array_equal(support,arm_support):
                raise ValueError('Original and new probability support differ')
            final,mask,work,curve,unique,states=accepted(prob,truth,affine)
            loc20=groups(ndi.label(prob>=np.float32(.20),CC)[0])
            low_score,low_curve,_,_=classification(loc20,truth,affine,shape,prob)
            team,contours=component_metrics(final,truth,work,shape,affine)
            prompt_image=nib.load(spec['prompts'][arm]['path'])
            if prompt_image.shape!=shape or not np.allclose(prompt_image.affine,affine,atol=1e-5,rtol=0):
                raise ValueError('Prompt is not materialized on the accepted original grid')
            prompt=np.asarray(prompt_image.dataobj)>0
            union=np.zeros(shape,bool)
            for target in truth:union.flat[masks[f'{arm}_{target}']]=True
            if not np.array_equal(prompt,union):
                raise ValueError('Per-instance prompt support does not reconstruct the model input')
            del union
            arms={}
            for j,g in truth.items():
                audit=geometry[arm]['instances'][str(j)]
                h=np.column_stack(np.unravel_index(masks[f'{arm}_{j}'],shape))
                combined=np.vstack([g,h])
                start=np.maximum(0,combined.min(0)-margin)
                end=np.minimum(shape,combined.max(0)+margin+1)
                box=tuple(slice(a,b) for a,b in zip(start,end))
                gm=truth_labels[box]==j
                hm=np.zeros(gm.shape,bool)
                hm[tuple((h-start).T)]=True
                domain=support[box]
                roi=ndi.binary_dilation(hm|gm,structure=footprint(affine,5.))
                edge=ndi.binary_dilation(hm,structure=footprint(affine,1.))&~ndi.binary_erosion(hm,structure=footprint(affine,1.))
                missing,excess=gm&~hm,hm&~gm
                # Binary recovery uses the complete region and decoded prediction, with ambiguity
                # classified separately. Continuous summaries only use shared measured support.
                background=hm&(truth_labels[box]==0)
                other=excess&~background
                regions=dict(background=background,other=other)
                row=correction(base_mask[box],mask[box],missing,excess,**regions)
                row['regions_vs_P2']=correction(exact_mask[box],mask[box],missing,excess,**regions)
                start_error=instance_occupancy(base_unique.get(j),other,start)
                end_error=instance_occupancy(unique.get(j),other,start)
                exact_error=instance_occupancy(exact_unique.get(j),other,start)
                row['instance_other_lesion_error']=dict(region_n=int(other.sum()),P0=start_error,P2=exact_error,
                    arm=end_error,delta=end_error-start_error if end_error is not None and start_error is not None else None,
                    delta_vs_P2=end_error-exact_error if end_error is not None and exact_error is not None else None)
                row['perturbation']=perturbation(audit,arm)
                if working is not None:
                    n=working['arms'][arm]['instance_nonzero'][str(j)]
                    row['perturbation']['working_nonzero']=n
                    row['perturbation']['working_support_mm3']=n*working['working_voxel_mm3']
                D_H=get_dice(g,h,shape)
                def lesion_dice(state,matched):
                    if state=='missed_or_empty':
                        return 0.
                    return get_dice(g,matched[j],shape) if state=='unique' else None
                D_0=lesion_dice(base_state[j],base_unique)
                D_P=lesion_dice(states[j],unique)
                D_2=lesion_dice(exact_state[j],exact_unique)
                row.update(D_2=D_2,Delta_D_vs_P2=D_P-D_2 if D_P is not None and D_2 is not None else None,
                           prompt=audit,stratum=spec['strata'][str(j)],D_H=D_H,D_0=D_0,D_P=D_P,
                           Delta_D_refine=D_P-D_H if D_P is not None else None,
                           Delta_D_added=D_P-D_0 if D_P is not None and D_0 is not None else None,
                           state={'P0':base_state[j],'P2':exact_state[j],'arm':states[j]},
                           local_response={k:response(base[box],prob[box],r&domain) for k,r in
                             (('missing',missing),('excess',excess),('background_excess',background),
                              ('other_lesion_excess',other),('inside_5mm_roi',hm&roi),
                              ('outside_5mm_roi',~hm&roi),('boundary_1mm',edge))})
                row['continuous_vs_P2']={k:response(exact[box],prob[box],region&domain) for k,region in
                  (('missing',missing),('excess',excess),('background_excess',background),
                   ('other_lesion_excess',other),('inside_5mm_roi',hm&roi),
                   ('outside_5mm_roi',~hm&roi),('boundary_1mm',edge))}
                if states[j]=='unique':
                    row['gt_centroid_error_mm']=float(np.linalg.norm(linear@(unique[j].mean(0)-g.mean(0))))
                if arm=='P5':
                    u=linear@(h.mean(0)-g.mean(0))
                    if audit['eligible'] and j in unique and j in exact_unique:
                        v=linear@(unique[j].mean(0)-exact_unique[j].mean(0))
                        row['following']=dict(u_mm=u.tolist(),v_mm=v.tolist(),**following(u,v))
                    else:
                        row['following']=dict(u_mm=u.tolist(),v_mm=None,alpha=None,e_perp_mm=None)
                arms[j]=row
            result[arm]=dict(lesions=arms,strata=aggregate(arms),team=team,classification=work,curve=curve,
                             low20_curve=low_curve,low20=low_score(.20),contours=contours,
                             events=fusion_events(base_mask,mask,truth_labels>0),
                             events_vs_P2=fusion_events(exact_mask,mask,truth_labels>0),
                             team_deltas={'vs_P0':differences(team,base_team),'vs_P2':differences(team,exact_team)},
                             freezing_point_deltas={label:{key:differences(work[key],reference[key])
                                 for key in ('distance','overlap','fixed')}
                                 for label,reference in (('vs_P0',base_work),('vs_P2',exact_work))},
                             global_zones_vs_P2=global_zones(exact,prob,support,exact_mask,mask,prompt,affine),
                             global_zones=global_zones(base,prob,support,base_mask,mask,prompt,affine))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('spec',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    data=run(json.loads(a.spec.read_bytes()))
    a.out.write_text(json.dumps(data,allow_nan=False,default=lambda v:v.tolist()))
