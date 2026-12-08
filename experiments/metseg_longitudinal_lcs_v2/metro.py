"""Evaluate candidate selection by fixed labels, rematched distance and team overlap."""
import numpy as np
from scipy.spatial import cKDTree
from evaluator import assignments, assign, distances, world


def bank_model(bank,truth,affine):
    keys=list(bank); gt=list(truth)
    centers=[world(v,affine).mean(0) for v in bank.values()]
    dc,ds,_=distances(centers,[world(v,affine) for v in truth.values()],affine)
    overlap=np.array([[bool(set(map(tuple,a)) & set(map(tuple,b))) for b in truth.values()]
                      for a in bank.values()],bool).reshape(dc.shape)
    fixed=np.zeros(len(keys),bool)
    assigned=assign(dc,dc<=5)
    for i,_ in assigned: fixed[i]=True
    return dc,overlap,fixed,[{'id':k,'primary':next((gt[j] for a,j in assigned if a==i),None),
        'associated_gt':[gt[j] for j in np.flatnonzero(overlap[i]|(dc[i]<=5))],
        'foreground_center_gt':[gt[j] for j in np.flatnonzero(ds[i]==0)],
        'duplicate':bool(not fixed[i] and (overlap[i]|(dc[i]<=5)).any()),
        'background':bool(not (overlap[i]|(dc[i]<=5)).any()),
        'merge':bool(overlap[i].sum()>1),
        'split_association':bool((overlap[i]&(overlap.sum(0)>1)).any())} for i,k in enumerate(keys)]


def prior_distance(bank,coords,affine):
    tree=cKDTree(world(coords,affine))
    return np.array([tree.query(world(v,affine))[0].min() for v in bank.values()])


def point(scores, threshold, dc, overlap, fixed):
    accepted=scores>=threshold
    result=assignments(dc,overlap,accepted)
    for key,pairs in result.copy().items():
        result[key]={'pairs':pairs,'tp':len(pairs),'fp':int(accepted.sum())-len(pairs),'fn':dc.shape[1]-len(pairs)}
    return dict(accepted=np.flatnonzero(accepted).tolist(),**result,
                fixed={'tp':int((accepted&fixed).sum()),'fp':int((accepted&~fixed).sum())})
