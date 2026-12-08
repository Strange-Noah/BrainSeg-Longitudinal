"""Create blinded reader packets from already selected adjacent Native T1c visits."""
from pathlib import Path
import json
import csv
import zipfile
import numpy as np
import nibabel as nib
from scipy import ndimage
from priors import component_labels


def packet(history,followup,output):
    """Inputs are (T1c path, raw GT path). No predictions enter the bundle."""
    components=[]
    arrays=[]
    for time,(mri,mask) in enumerate((history,followup)):
        ref,gt=nib.load(mri),nib.load(mask)
        if ref.shape!=gt.shape or not np.allclose(ref.affine,gt.affine,atol=1e-5,rtol=0):
            raise ValueError('Native label frame mismatch')
        labels=component_labels(np.asarray(gt.dataobj))
        arrays.append((ref,labels))
        for index,roi in enumerate(ndimage.find_objects(labels),1):
            pos=np.argwhere(labels[roi]==index)+[s.start for s in roi]
            components.append(dict(time=time,id=index,voxel_count=len(pos),
                mm3=float(len(pos)*abs(np.linalg.det(ref.affine[:3,:3]))),
                centroid_ras_mm=nib.affines.apply_affine(ref.affine,pos.mean(0)).tolist()))
    (a,old),(b,new)=arrays
    if a.shape==b.shape and np.allclose(a.affine,b.affine,atol=1e-5,rtol=0):
        both=(old>0)&(new>0)
        overlap=np.unique(np.column_stack((old[both],new[both])),axis=0).tolist()
    else:
        overlap=None
    with zipfile.ZipFile(output,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for i,pair in enumerate((history,followup)):
            for src,name in zip(pair,('T1c.nii.gz','raw_GT.nii.gz')):
                z.write(src,f'{i}/{name}')
        z.writestr('components.json',json.dumps(components,sort_keys=True))
        z.writestr('adjudicator-only.json',json.dumps({'overlap_suggestions':overlap,
            'status':'unreviewed, geometric proposals only',
            'notes':'Hold these links until independent reader submissions are locked.'}))
        z.writestr('reader-form.csv','reader_id,historical_component,current_component,status,confidence,reason\n')
        z.writestr('README.txt','0 precedes 1. Load the MRI and raw GT for each timepoint. Use raw label 3 with 26-connectivity as in components.json. Each reader submits an independent reader-form.csv. Do not inspect the adjudicator-only suggestions until both readers have independently submitted. Mark persistent, ambiguous, new, or resolved and leave uncertain links blank. The adjudicator confirms one-to-one accepted links and records disagreements. Candidate response labels and model predictions are kept outside this reader packet.')
    return len(components),len(overlap) if overlap is not None else None
