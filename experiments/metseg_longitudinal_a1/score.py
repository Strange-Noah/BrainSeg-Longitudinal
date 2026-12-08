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
from runner import CONDITIONS, validate_result

STRUCT=np.ones((3,3,3),bool)


def evaluate(reference, gt_path, outputs, old_probability_mask=None, historical_gt=None):
    ref=nib.load(reference)
    truth=np.asarray(nib.load(gt_path).dataobj)==3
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
    base_pos,base_p=load(outputs['A0'])
    result={}
    for condition in CONDITIONS:
        pos,p=load(outputs[condition])
        shared,base_index,arm_index=np.intersect1d(base_pos,pos,assume_unique=True,return_indices=True)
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
        if condition=='A0':
            baseline=decoded
        per_lesion={}
        sh_gt=labs.flat[shared]
        for j in targets:
            keep=sh_gt==j
            a,b=base_p[base_index[keep]],p[arm_index[keep]]
            diff=b-a
            per_lesion[j]=dict(common_voxels=int(len(diff)),mean=float(diff.mean()) if len(diff) else None,
                p90=float(np.quantile(diff,.9)) if len(diff) else None,
                delta_peak=float(b.max()-a.max()) if len(diff) else None,
                candidate_overlap=bool(np.any(ov[:,list(targets).index(j)])),
                baseline_candidate_fraction=float(np.mean(a>=.5)) if len(diff) else None,
                condition_candidate_fraction=float(np.mean(b>=.5)) if len(diff) else None)
        result[condition]=dict(track='diagnostic-oracle' if condition in ('A3','A4') else 'observational',
            localization=localize(bank,targets,ref.affine,ref.shape,budget=False),
            classification=loc,contours=score_contours(decoded,truth,ref.affine),delta_probability=per_lesion,
            events=fusion_events(baseline,decoded,truth,historical_fp))
    shared_gt=set.intersection(*(set(arm['contours']['own']) for arm in result.values()))
    for arm in result.values():
        arm['common_gt_contours']={k:arm['contours']['own'][k] for k in sorted(shared_gt)}
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('manifest',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    spec=json.loads(a.manifest.read_bytes())
    a.output.write_text(json.dumps(evaluate(**spec),allow_nan=False,default=lambda x:x.tolist())+'\n')
