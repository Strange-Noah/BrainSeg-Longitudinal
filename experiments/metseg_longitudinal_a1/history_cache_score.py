"""Reconstruct Final Pilot historical priors and score admitted Axial archives."""
import argparse
import hashlib
import json
from pathlib import Path

import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np
from scipy.stats import rankdata

from candidates import false_positive_mask, fusion_events
from p01_mechanism import component_metrics, envelope
from priors import component_labels
from refinement_score import accepted, load_archive
from run_pilot import groups
from runner import canonical, hash_file


def read(path):
    return json.loads(path.read_bytes())


def align(mask, original, current):
    image = nib.Nifti1Image(mask.astype(np.uint8), original.affine)
    return np.asarray(resample_from_to(image, current, order=0).dataobj)>0


def run(root):
    seal=read(root/'HISTORY_ADMISSION_PRIVATE.json')
    config=read(root/'20261206-final/metseg-task.json')
    assert hashlib.sha256(canonical(config['science'])).hexdigest()==seal['science_sha256']
    prior_metrics={v['visit_index']:v for v in read(root/'final-summary.json')['longitudinal']}
    accepted_baseline={}
    out={}
    for idx in (2,3,4):
        current=root/f'{idx}-T1c.nii.gz'
        gt_file=root/f'{idx}-gt.nii.gz'
        for f in (current,gt_file):
            if hash_file(f)!=seal['archive_hashes'][f.name]:
                raise ValueError('Historical geometry asset hash mismatch')
        ref=nib.load(current)
        raw=nib.load(gt_file)
        if raw.shape!=ref.shape or not np.allclose(raw.affine,ref.affine,atol=1e-5,rtol=0):
            raise ValueError('Historical reference grid mismatch')
        gt=component_labels(np.asarray(raw.dataobj))
        truth=groups(gt)
        mask=gt>0
        base=None
        arms={}
        for arm in ('A0',) if idx==2 else ('A0','A1','A2'):
            f=root/f'{idx}-{arm}.npz'
            prob,valid=load_archive(dict(path=f,sha256=seal['archive_hashes'][f.name]),current,ref.shape)
            final,decoded,point,curve,unique,state=accepted(prob,truth,ref.affine)
            if arm=='A0':
                accepted_baseline[idx]=(ref,mask,decoded)
                base=valid
            elif not np.array_equal(base,valid):
                raise ValueError('Common probability support mismatch')
            if idx==2:
                continue
            team,contour=component_metrics(final,truth,point,ref.shape,ref.affine)
            arm_receipt=prior_metrics[idx]['control']
            expected_prior=None
            if arm!='A0':
                name='prediction' if arm=='A1' else 'reviewed_prior_gt'
                arm_receipt=prior_metrics[idx]['conditions'][name]['comparisons']['A']['metrics']
                previous_ref,previous_gt,previous_decoded=accepted_baseline[idx-1]
                expected_prior=align(previous_decoded if arm=='A1' else previous_gt,previous_ref,ref)
                evidence=prior_metrics[idx]['conditions'][name]['lesions']
                for row in evidence:
                    coords=tuple(truth[row['label']].T)
                    if not np.isclose(expected_prior[coords].mean(),row['history_coverage'],atol=1e-9,rtol=0):
                        raise ValueError('Reconstructed prior failed archived lesion coverage check')
            for k in ('dice','false_positives','matched_lesions'):
                if not np.isclose(team[k],arm_receipt[k],atol=1e-8,rtol=0):
                    raise ValueError('Historical decode failed archived metrics check')
            peaks={i:float(prob[tuple(g.T)].max()) for i,g in truth.items()}
            ranks=dict(zip(peaks,rankdata([-p for p in peaks.values()],method='min').tolist()))
            candidate={i:bool((prob[tuple(g.T)]>=.50).any()) for i,g in truth.items()}
            prior_hash='zero' if expected_prior is None or not expected_prior.any() else hashlib.sha256(
                canonical(list(ref.shape))+np.ascontiguousarray(expected_prior,dtype=np.uint8).tobytes()).hexdigest()
            case=config['cohort'][idx]
            recipe=dict(bundle=config['science']['code_sha256'],mode='Axial V3, epochs 04/06, TTA4, FP32',
                        model_inputs={n:h for n,h in config['science']['inputs'].items()
                           if (n.startswith(f'visit{idx}/') and not n.endswith('/gt.nii.gz'))
                           or n==f'visit{idx-1}/T1c.nii.gz' or '/v3_combined_070mm/epoch_' in n},
                        prior=prior_hash,visit=case['exam_id'])
            old_fp=None
            if arm=='A1':
                old_fp=align(false_positive_mask(previous_decoded,previous_gt),previous_ref,ref)
            events=fusion_events(accepted_baseline[idx][2],decoded,mask,old_fp)
            for row in curve:row['low']=.50
            arms[arm]=dict(team=team,contours=contour,work=point,budget=envelope(curve),curve=curve,
                           decoded_unique_state=state,peaks=peaks,ranks=ranks,candidate=candidate,
                           events=events, reconstructed_forward_sha256=hashlib.sha256(canonical(recipe)).hexdigest())
        if arms:
            for arm in ('A1','A2'):
                a0,other=arms['A0'],arms[arm]
                other['candidate_gained']=[i for i in truth if other['candidate'][i] and not a0['candidate'][i]]
                other['candidate_lost']=[i for i in truth if a0['candidate'][i] and not other['candidate'][i]]
                other['rank_change']={i:other['ranks'][i]-a0['ranks'][i] for i in truth}
                other['common_overlap_contours']={i:{'A0':a0['contours']['overlap'][i],
                    'arm':other['contours']['overlap'][i]} for i in a0['contours']['overlap'].keys()
                    & other['contours']['overlap'].keys()}
            out[f'pair_{idx-2}']=arms
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    args.output.write_text(json.dumps(run(args.root),allow_nan=False))
