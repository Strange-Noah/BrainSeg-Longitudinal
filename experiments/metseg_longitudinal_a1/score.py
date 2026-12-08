"""CPU scoring from already accepted A1 native probability archives."""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage
from scipy.special import expit

from evaluator import localize
from metro import bank_model, point
from contours import score as score_contours
from run_pilot import groups
from candidates import false_positive_mask, fusion_events, hysteresis
from runner import CONDITIONS, ORACLE, validate_result

STRUCT=np.ones((3,3,3),bool)


def evaluate(reference, gt_path, outputs, old_probability_mask=None, historical_gt=None, prompt_masks=None, strata=None):
    ref=nib.load(reference)
    gt=nib.load(gt_path)
    if gt.shape!=ref.shape or not np.allclose(gt.affine,ref.affine,atol=1e-5,rtol=0):
        raise ValueError('GT geometry differs from the native T1c reference')
    truth=np.asarray(gt.dataobj)==3
    labs=ndimage.label(truth,structure=STRUCT)[0]
    targets=groups(labs)
    historical_fp=None
    if old_probability_mask is not None:
        old=np.asarray(nib.load(old_probability_mask).dataobj)>0
        previous_truth=np.asarray(nib.load(historical_gt).dataobj)==3
        historical_fp=false_positive_mask(old,previous_truth)
    def load(path):
        validate_result(path,reference)
        with np.load(path,allow_pickle=False) as src:
            return src['pos'],expit(src['logit'].astype(np.float64)).astype(np.float32)
    baseline_key='P0' if any(k.startswith('P') for k in outputs) else 'A0'
    requested=('P0','P1','P2') if baseline_key=='P0' else tuple(k for k in CONDITIONS if k.startswith('A'))
    if set(outputs)-set(requested):
        raise ValueError('Keep Prompt diagnostics and longitudinal arms in separate reports')
    baseline=None
    base=load(outputs[baseline_key]) if baseline_key in outputs else None
    result={}
    for condition in requested:
        if condition not in outputs:
            continue
        pos,p=load(outputs[condition])
        if base is not None:
            shared,base_index,arm_index=np.intersect1d(base[0],pos,assume_unique=True,return_indices=True)
        else:
            shared=base_index=arm_index=np.empty(0,dtype=int)
        valid=np.zeros(ref.shape,bool)
        dense=np.zeros(ref.shape,np.float32)
        valid.flat[pos]=True
        dense.flat[pos]=p
        region,n=ndimage.label(valid&(dense>=.5),structure=STRUCT)
        bank=groups(region)
        scores=np.asarray(ndimage.maximum(dense,region,np.arange(1,n+1))) if n else np.empty(0)
        dc,ov,fixed,_=bank_model(bank,targets,ref.affine)
        loc=point(scores,.99,dc,ov,fixed)
        decoded=hysteresis(dense,valid,np.zeros_like(valid),ref.affine,low=.5,high=.99,
                            supported_high=.99,radius_mm=0)[0]
        if condition==baseline_key:
            baseline=decoded
        per_lesion={}
        sh_gt=labs.flat[shared]
        for j in targets:
            keep=sh_gt==j
            a,b=(base[1][base_index[keep]] if base is not None else np.empty(0)),p[arm_index[keep]]
            diff=b-a
            per_lesion[j]=dict(stratum=(strata or {}).get(str(j),'unspecified'),common_voxels=int(len(diff)),mean=float(diff.mean()) if len(diff) else None,
                p90=float(np.quantile(diff,.9)) if len(diff) else None,
                delta_peak=float(b.max()-a.max()) if len(diff) else None,
                candidate_overlap=bool(np.any(ov[:,list(targets).index(j)])),
                baseline_candidate_fraction=float(np.mean(a>=.5)) if len(diff) else None,
                condition_candidate_fraction=float(np.mean(b>=.5)) if len(diff) else None)
        low_labels,_=ndimage.label(valid&(dense>=.20),structure=STRUCT)
        low_bank=groups(low_labels)
        summaries={}
        for label in ('weak_axial','normal_axial','all'):
            rows=[x for x in per_lesion.values() if label=='all' or x['stratum']==label]
            def mean(field):
                measured=[x[field] for x in rows if x[field] is not None]
                return {'n':len(measured),'mean':float(np.mean(measured)) if measured else None}
            summaries[label]={'target_n':len(rows),**{field:mean(field) for field in ('delta_peak','mean','p90')}}
        result[condition]=dict(track='diagnostic-oracle' if condition in ORACLE else 'observational',
            localization=localize(bank,targets,ref.affine,ref.shape,budget=False),
            response_strata=summaries,
            low_candidate_localization={'threshold':.20,'metrics':localize(low_bank,targets,ref.affine,ref.shape,budget=False)},
            classification=loc,threshold_curve={str(t):point(scores,t,dc,ov,fixed) for t in np.unique(scores)},contours=score_contours(decoded,truth,ref.affine),delta_probability=per_lesion,
            events=fusion_events(baseline,decoded,truth,historical_fp) if baseline is not None else None)
        if baseline is not None:
            recall=result[condition]['events']
            n=result[baseline_key]['contours']['team']['matched_lesions'] if baseline_key in result else 0
            result[condition]['existing_tp_retention']=(n-recall['tp_suppression'])/n if n else None
        if prompt_masks and condition in prompt_masks and base is not None:
            from runner import binary_geometry
            binary_geometry(prompt_masks[condition],reference)
            mask=np.asarray(nib.load(prompt_masks[condition]).dataobj).astype(bool)
            prompt=mask.flat[shared]
            diff=p[arm_index]-base[1][base_index]
            result[condition]['location_response']={
                k:{'n':int(v.sum()),'mean_delta':float(diff[v].mean()) if v.any() else None}
                for k,v in (('inside',prompt),('outside',~prompt))}

    shared_gt=set.intersection(*(set(arm['contours']['own']) for arm in result.values())) if result else set()
    for arm in result.values():
        arm['common_gt_contours']={k:arm['contours']['own'][k] for k in sorted(shared_gt)}
    contrasts={}
    if baseline_key=='P0':
        for a,b in (('P0','P1'),('P1','P2')):
            if a in outputs and b in outputs:
                pa,pr=load(outputs[a]);pb,ps=load(outputs[b])
                same,ia,ib=np.intersect1d(pa,pb,assume_unique=True,return_indices=True)
                gt_ids=labs.flat[same]
                d=ps[ib]-pr[ia]
                contrasts[b+'-'+a]={}
                for j in targets:
                    region=gt_ids==j
                    contrasts[b+'-'+a][j]={'n':int(region.sum()),'mean':float(d[region].mean()) if region.any() else None,
                        'p90':float(np.quantile(d[region],.9)) if region.any() else None,
                        'peak_change':float(ps[ib][region].max()-pr[ia][region].max()) if region.any() else None}
    return {'arms':{k:result.get(k,{'state':'unavailable'}) for k in requested},'contrasts':contrasts,
            'longitudinal_identity':'ambiguous unless bound to A3/A4 adjudication'}


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('manifest',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    spec=json.loads(a.manifest.read_bytes())
    a.output.write_text(json.dumps(evaluate(**spec),allow_nan=False,default=lambda x:x.tolist())+'\n')
