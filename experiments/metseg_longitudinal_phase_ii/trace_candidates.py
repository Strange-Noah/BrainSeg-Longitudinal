"""Stable visit-local component trace for the accepted Axial Pilot arms."""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage
from scipy.special import expit

from candidates import _matched_components, false_positive_mask, hysteresis
from research.evaluate import STRUCTURE
from rigid import warp


def load_prob(path, ref):
    prob = np.full(ref.shape,.1,np.float32)
    valid = np.zeros(ref.shape,bool)
    with np.load(path,allow_pickle=False) as source:
        if tuple(source['shape']) != ref.shape or not np.allclose(source['affine'],ref.affine,atol=1e-5):
            raise ValueError("Native probability geometry mismatch")
        pos = source['pos']
        continuous = expit(source['logit'].astype(np.float64)).astype(np.float32)
        valid.flat[pos] = True
        prob.flat[pos] = np.where(continuous < .2,.1,continuous)
    return prob,valid


def decode(data,history,affine,threshold):
    return hysteresis(*data,history,affine,low=.50,high=.99,
                      supported_high=threshold,radius_mm=1 if threshold<.99 else 0)[0]


def report(inputs, cache, pair):
    def visit(slot):
        file = nib.load(inputs/f'visit{slot}/gt.nii.gz')
        return file,np.asarray(file.dataobj)==3

    def align(mask):
        return warp(mask,previous.affine,current.affine,current.shape,np.eye(4),order=0)

    previous,prior_truth = visit(pair-1)
    current,truth = visit(pair)
    baseline = load_prob(cache/f'{pair}-v3.npz',current)
    base_mask = decode(baseline,np.zeros(current.shape,bool),current.affine,.99)
    previous_base = load_prob(cache/f'{pair-1}-v3.npz',previous)
    previous_pred = decode(previous_base,np.zeros(previous.shape,bool),previous.affine,.99)
    history_fp = align(false_positive_mask(previous_pred,prior_truth))
    past_labels,_ = ndimage.label(history_fp,structure=STRUCTURE)
    truth_labels,_ = ndimage.label(truth,structure=STRUCTURE)
    baseline_labels,_ = ndimage.label(base_mask,structure=STRUCTURE)
    _,base_tp = _matched_components(truth_labels,baseline_labels)
    baseline_fp = baseline_labels.copy()
    baseline_fp[np.isin(baseline_fp,list(base_tp))]=0
    result = {}
    for mode in ('reviewed','prediction'):
        path = cache/f'{pair}-{mode}.npz'
        route = baseline if pair==3 and mode=='reviewed' else load_prob(path,current)
        prior = align(prior_truth if mode=='reviewed' else previous_pred)
        condition={}
        for arm,mask in (('A',decode(route,prior,current.affine,.99)),
                         ('B',decode(baseline,prior,current.affine,.85)),
                         ('A+B',decode(route,prior,current.affine,.85))):
            ids,_ = ndimage.label(mask,structure=STRUCTURE)
            _,tp = _matched_components(truth_labels,ids)
            false = ids.copy()
            false[np.isin(false,list(tp))]=0
            paired_base,paired_now = _matched_components(baseline_fp,false)
            _,historical = _matched_components(past_labels,false) if mode=='prediction' else (set(),set())
            rows=[]
            for item,region in enumerate(ndimage.find_objects(ids),1):
                if item in tp:
                    continue
                inside = ids[region]==item
                base_ids = np.unique(baseline_fp[region][inside])
                old = np.unique(past_labels[region][inside]) if mode=='prediction' else []
                p = route[0][region][inside] if arm!='B' else baseline[0][region][inside]
                rows.append(dict(candidate_id=item,voxels=int(inside.sum()),
                                 baseline_fp_overlaps=[int(i) for i in base_ids if i],
                                 historic_fp_overlaps=[int(i) for i in old if i],
                                 introduced=item not in paired_now,matched_historic_fp=item in historical,
                                 clipped_peak=float(p.max()),
                                 potential_match_conflict=bool(truth[region][inside].any())))
            condition[arm]={'retained':len(paired_base),'historical':len(historical) if mode=='prediction' else None,
                            'introduced':sum(x['introduced'] for x in rows),'candidates':rows}
        result[mode]=condition
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('inputs','cache','output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--pair',type=int,choices=(1,3,4),required=True)
    args=parser.parse_args()
    data=report(args.inputs,args.cache,args.pair)
    args.output.write_text(json.dumps(data,allow_nan=False)+'\n')
    print(f'Candidate trace verified by scoring for pair {args.pair}',flush=True)
