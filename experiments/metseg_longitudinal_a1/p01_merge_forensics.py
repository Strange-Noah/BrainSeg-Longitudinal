"""Measure GT-constrained response points inside already merged parents."""
import argparse
import json
from itertools import combinations
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from scipy.special import expit

from p01_instances import CONNECTIVITY, physical, saddle
from run_pilot import groups
from runner import hash_file


def run(spec, mechanism):
    ref=nib.load(spec['reference'])
    gt=groups(ndi.label(np.asarray(nib.load(spec['gt']).dataobj)==3,CONNECTIVITY)[0])
    out={}
    for arm,record in mechanism['arms'].items():
        parents=[r for r in record['candidates']['0.5'] if r['merged'] and r['id'] in record['work']['accepted']]
        if not parents:
            out[arm]=[]
            continue
        asset=spec['archives'][arm]
        if hash_file(asset['path'])!=asset['sha256']:
            raise ValueError('Merged-parent probability identity mismatch')
        probability=np.zeros(ref.shape,np.float32)
        with np.load(asset['path'],allow_pickle=False) as data:
            coords=data['pos']
            logits=data['logit']
            for first in range(0,len(coords),2**20):
                region=slice(first,first+2**20)
                probability.flat[coords[region]]=expit(logits[region].astype(np.float64)).astype(np.float32)
        labels,_=ndi.label(probability>=np.float32(.5),CONNECTIVITY)
        boxes=ndi.find_objects(labels)
        out[arm]=[]
        for parent in parents:
            roi=boxes[parent['id']-1]
            offset=np.array([s.start for s in roi])
            support=labels[roi]==parent['id']
            values=probability[roi]
            inside={}
            for i in parent['intersections']:
                coords=gt[int(i)]
                coords=coords[labels[tuple(coords.T)]==parent['id']]
                loc=coords[np.argmax(probability[tuple(coords.T)])]
                inside[i]=loc
            for (i,a),(j,b) in combinations(inside.items(),2):
                aa,bb=tuple(a-offset),tuple(b-offset)
                s=saddle(values,support,aa,bb)
                out[arm].append({'parent':parent['id'],'gt_ids':[int(i),int(j)],
                    'points_voxel':[a.tolist(),b.tolist()],
                    'peaks':[float(values[aa]),float(values[bb])],
                    'saddle':s,'prominence':float(min(values[aa],values[bb])-s),
                    'distance_mm':float(np.linalg.norm(physical(a,ref.affine)-physical(b,ref.affine)))})
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('spec','mechanism','output'):p.add_argument(name,type=Path)
    args=p.parse_args()
    out=run(json.loads(args.spec.read_bytes()),json.loads(args.mechanism.read_bytes()))
    args.output.write_text(json.dumps(out,allow_nan=False))
