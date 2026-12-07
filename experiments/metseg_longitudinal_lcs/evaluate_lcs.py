"""Physical candidate localization, fixed-bank classification, conditional masks."""
import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.stats import rankdata


def ratio(a,b):
    return a/b if b else None


def world(index, affine):
    return np.asarray(index) @ affine[:3,:3].T + affine[:3,3]


def match(candidates, targets, tolerance):
    distances=cdist(np.asarray(candidates).reshape(-1,3),np.asarray(targets).reshape(-1,3))
    valid=distances<=tolerance
    penalty=(min(distances.shape)+1)*(1+tolerance)
    i,j=linear_sum_assignment(np.where(valid,distances,penalty))
    return [(int(a),int(b),float(distances[a,b])) for a,b in zip(i,j) if valid[a,b]],valid


def localization(points, gt_points, affine, shape, radii=(2,5,10)):
    points=np.asarray(points).reshape(-1,3)
    centers=np.array([np.asarray(g).mean(0) for g in gt_points]).reshape(-1,3)
    tree=cKDTree(points)
    nearest=[tree.query(np.asarray(g))[0] for g in gt_points]
    inverse=np.linalg.inv(affine)
    bounds=np.ceil(max(radii)*np.linalg.norm(inverse[:3,:3],axis=1)).astype(int)+1
    lookup={}
    for point in points:
        voxel=world(point,inverse)
        axes=[np.arange(max(0,int(np.floor(v))-b),min(s,int(np.ceil(v))+b+1))
              for v,b,s in zip(voxel,bounds,shape)]
        grid=np.column_stack([a.ravel() for a in np.meshgrid(*axes,indexing='ij')])
        distance=np.linalg.norm(world(grid,affine)-point,axis=1)
        for index,d in zip(np.ravel_multi_index(grid[distance<=max(radii)].T,shape),distance[distance<=max(radii)]):
            lookup[index]=min(lookup.get(index,np.inf),d)
    volumes=np.fromiter(lookup.values(),dtype=float)
    result={}
    for radius in radii:
        pairs,_=match(points,centers,radius)
        result[str(radius)]=dict(matches=pairs,coverage=[float(np.mean(d<=radius)) for d in nearest],
                                 search_mm3=float(np.count_nonzero(volumes<=radius)*abs(np.linalg.det(affine[:3,:3]))))
    return dict(candidates=len(points),truth=len(centers),radii=result,
                minimum_grid_radius_for_90pct=[next((r for r in radii if np.mean(d<=r)>=.9),None) for d in nearest])


def classification(labels, scores, gt, visits, thresholds=()):
    y=np.asarray(labels,dtype=bool)
    s=np.asarray(scores,dtype=float)
    n=int(y.sum())
    neg=len(y)-n
    if len(y)!=len(s) or not np.isfinite(s).all() or n>gt:
        raise ValueError('Invalid fixed candidate bank')
    roc=ratio(float(rankdata(s)[y].sum()-n*(n+1)/2),n*neg)
    order=np.argsort(-s,kind='stable')
    cuts=np.flatnonzero(np.r_[s[order][:-1]!=s[order][1:],True]) if len(s) else []
    true=np.cumsum(y[order])[cuts].astype(int) if len(s) else np.array([],int)
    sizes=np.asarray(cuts,dtype=int)+1
    ap=ratio(float(np.sum(np.diff(np.r_[0,true])*true/sizes)),n)
    def row(tp,fp,threshold):
        return dict(threshold=threshold,tp=tp,fp=fp,fn=gt-tp,
                    conditional_recall=ratio(tp,n),roc_fpr=ratio(fp,neg),fp_rejection=ratio(neg-fp,neg),
                    sensitivity=ratio(tp,gt),fp_per_visit=ratio(fp,visits))
    curve=[row(0,0,None)]+[row(int(t),int(k-t),float(s[order[i]])) for i,t,k in zip(cuts,true,sizes)]
    fixed=[row(int((y&(s>=t)).sum()),int((~y&(s>=t)).sum()),t) for t in thresholds]
    return dict(auc=roc,ap=ap,pool_tp=n,pool_fp=neg,pool_sensitivity=ratio(n,gt),froc=curve,fixed=fixed)


def surfaces(mask,affine):
    points,weights=[],[]
    for axis in range(3):
        other=[i for i in range(3) if i!=axis]
        area=np.linalg.norm(np.cross(*[affine[:3,i] for i in other]))
        padded=np.pad(mask,1)
        center=padded[1:-1,1:-1,1:-1]
        for sign in (-1,1):
            slices=[slice(1,-1)]*3
            slices[axis]=slice(0,-2) if sign<0 else slice(2,None)
            coords=np.argwhere(center&~padded[tuple(slices)]).astype(float)
            coords[:,axis]+=sign*.5
            points.extend(world(coords,affine))
            weights.extend(np.full(len(coords),area))
    return np.asarray(points),np.asarray(weights)


def segmentation(pred,gt,affine,tolerance=1.):
    n,m=int(pred.sum()),int(gt.sum())
    dv=abs(np.linalg.det(affine[:3,:3]))
    out=dict(dice=ratio(2*int((pred & gt).sum()),n+m),signed_volume_mm3=(n-m)*dv,
             absolute_volume_mm3=abs(n-m)*dv,hd95_mm=None,assd_mm=None,surface_dice=None)
    if not n or not m:
        return out
    a,wa=surfaces(pred,affine)
    b,wb=surfaces(gt,affine)
    x,y=cKDTree(b).query(a)[0],cKDTree(a).query(b)[0]
    def q(d,w):
        i=np.argsort(d)
        return float(d[i][np.searchsorted(np.cumsum(w[i]),.95*w.sum())])
    out.update(hd95_mm=max(q(x,wa),q(y,wb)),assd_mm=float((x@wa+y@wb)/(wa.sum()+wb.sum())),
               surface_dice=float((wa[x<=tolerance].sum()+wb[y<=tolerance].sum())/(wa.sum()+wb.sum())))
    return out


def volume_change(previous,current):
    if previous is None or current is None:
        return None
    signed=current['signed_volume_mm3']-previous['signed_volume_mm3']
    return dict(signed_mm3=signed,absolute_mm3=abs(signed))
