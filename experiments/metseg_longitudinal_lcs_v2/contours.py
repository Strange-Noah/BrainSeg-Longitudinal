"""Current MRI contours, evaluated separately from propagated-mask fidelity."""
import argparse
import json
from pathlib import Path
import nibabel as nib
import numpy as np
from scipy import ndimage

from candidates import hysteresis
from research.evaluate import evaluate
from trace_candidates import load_prob
from run_pilot import groups, dice_pair, STRUCTURE
from evaluator import mask_metrics
from metro import bank_model, point
from route_cache import route_path


def score(mask,gt,affine):
    bank=groups(ndimage.label(mask,structure=STRUCTURE)[0])
    truth=groups(ndimage.label(gt,structure=STRUCTURE)[0])
    dc,overlap,fixed,rows=bank_model(bank,truth,affine)
    assigned=point(np.ones(len(bank)),1,dc,overlap,fixed)['distance']['pairs']
    per={}
    for a,b in assigned:
        target=list(truth)[b]
        pred=list(bank)[a]
        x,y=dice_pair(bank[pred],truth[target])
        per[target]=dict(candidate=pred,**mask_metrics(x,y,affine))
    box = ndimage.find_objects((mask|gt).astype(np.int8))
    region=box[0] if box else (slice(0,1),)*3
    legacy=evaluate(mask[region],gt[region],affine)
    return dict(own=per,gt=len(truth),catalog=rows,team=legacy)


def run(root,cache,i,acceptance):
    def load(visit):
        ref=nib.load(root/f'visit{visit}/gt.nii.gz')
        return ref,np.asarray(ref.dataobj)==3
    prev,old_gt=load(i-1)
    ref,gt=load(i)
    assert ref.shape==prev.shape and np.allclose(ref.affine,prev.affine)
    def decode(data,prior,threshold):
        return hysteresis(*data,prior,ref.affine,low=.5,high=.99,supported_high=threshold,
                          radius_mm=int(threshold<.99))[0]
    empty=np.zeros(ref.shape,bool)
    baseline=load_prob(cache/f'{i}-v3.npz',ref)
    hist=decode(load_prob(cache/f'{i-1}-v3.npz',prev),empty,.99)
    old_score=score(hist,old_gt,prev.affine)
    base=score(decode(baseline,empty,.99),gt,ref.affine)
    strict={v['target_id']:v['strict_history_id']
            for v in json.loads((root/f'comparison-pair{i}.json').read_text())['methods']['R0']['lesions']
            if v['strict_history_id'] is not None}
    result={}
    for prior,mask in [('reviewed',old_gt),('prediction',hist)]:
        route=load_prob(route_path(cache,i,prior,old_gt,acceptance),ref)
        modes={'baseline':base,'A':score(decode(route,empty,.99),gt,ref.affine),
               'B':score(decode(baseline,mask,.85),gt,ref.affine),
               'AB':score(decode(route,mask,.85),gt,ref.affine)}
        for val in modes.values():
            val['true_two_timepoint_change_error_mm3']=[
                abs(m['signed_volume_mm3']-old_score['own'][strict[j]]['signed_volume_mm3'])
                for j,m in val['own'].items() if j in strict and strict[j] in old_score['own']]
        result[prior]=modes
    common=set.intersection(*(set(x['own']) for m in result.values() for x in m.values()))
    return dict(visit_slot=i,common_gt=sorted(common),metrics=result)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('root','cache','output'):p.add_argument(key,type=Path)
    p.add_argument('visit',type=int,choices=(1,3,4))
    p.add_argument('--phase-i-acceptance',type=Path,required=True)
    a=p.parse_args()
    data=run(a.root,a.cache,a.visit,a.phase_i_acceptance)
    a.output.write_text(json.dumps(data,allow_nan=False,default=lambda x:x.tolist())+'\n')
    print(f'Current contour replay pair {a.visit}',flush=True)
