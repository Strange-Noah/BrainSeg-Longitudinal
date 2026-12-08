"""Supplemental native-frame L/C/S metrics."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from evaluate_lcs import world, ratio, classification, segmentation


def assign(cost, eligible):
    size=min(cost.shape)
    if not size or not eligible.any():
        return []
    penalty=(size+1)*(1+cost[eligible].max())
    rows,cols=linear_sum_assignment(np.where(eligible,cost,penalty))
    return [(int(i),int(j)) for i,j in zip(rows,cols) if eligible[i,j]]


def distances(points, voxels, affine):
    points=np.asarray(points).reshape(-1,3)
    centers=np.array([v.mean(0) for v in voxels]).reshape(-1,3)
    dc=cdist(points,centers)
    ds=np.column_stack([cKDTree(v).query(points)[0] for v in voxels]) if voxels else dc.copy()
    radius=np.cbrt(3*np.array([len(v) for v in voxels])*abs(np.linalg.det(affine[:3,:3]))/(4*np.pi))
    return dc,ds,dc/radius


def localize(items,truth,affine,shape,radii=(1,2,3,5,8,10),budget=True):
    ids=list(items); target=list(truth)
    points=np.asarray([world(v,affine).mean(0) for v in items.values()]).reshape(-1,3)
    gt=[world(v,affine) for v in truth.values()]
    dc,ds,dn=distances(points,gt,affine)
    distance={}
    for kind,matrix in [('centroid_mm',dc),('foreground_center_mm',ds),('normalized_centroid',dn)]:
        limits=(0,1,2,3,5,10) if kind!='normalized_centroid' else (.5,1,2,3)
        distance[kind]={str(t):[[ids[i],target[j],float(matrix[i,j])] for i,j in assign(matrix,matrix<=t)]
                        for t in limits}
    inv=np.linalg.inv(affine)
    physical=np.linalg.norm(inv[:3,:3],axis=1)
    voxel_mm3=abs(np.linalg.det(affine[:3,:3]))
    spheres={}
    for i,point in enumerate(points):
        center=world(point,inv)
        start=np.ceil(center-max(radii)*physical-1e-9).astype(int)
        stop=np.floor(center+max(radii)*physical+1e-9).astype(int)+1
        grid=np.column_stack([a.ravel() for a in np.meshgrid(
            *(np.arange(l,h) for l,h in zip(start,stop)),indexing='ij')])
        dist=np.linalg.norm(world(grid,affine)-point,axis=1)
        inside=((grid>=0)&(grid<shape)).all(1)
        spheres[i]=(grid,dist,inside)
    radius_rows={}
    totals=[[np.linalg.norm(v-p,axis=1) for v in gt] for p in points]
    for r in radii:
        q=np.array([[np.mean(d<=r) for d in row] for row in totals]).reshape(len(ids),len(target))
        best=np.max(q,axis=0,initial=0)
        union=[np.mean(np.logical_or.reduce([row[j]<=r for row in totals],axis=0)) if totals else 0
               for j in range(len(target))]
        sets=[]; uncut=0
        for grid,dist,inside in spheres.values():
            uncut+=int((dist<=r).sum())
            sets.append(set(np.ravel_multi_index(grid[(dist<=r)&inside].T,shape)))
        merged=set().union(*sets)
        summed=sum(map(len,sets))
        radius_rows[str(r)]=dict(matrix=q.tolist(),best=best.tolist(),union=union,
            paired={str(k):[[ids[i],target[j]] for i,j in assign(1-q,q>=k)] for k in (.5,.9,1.)},
            sum_mm3=summed*voxel_mm3,union_mm3=len(merged)*voxel_mm3,
            support=ratio(summed,uncut),fov_lost_mm3=(uncut-summed)*voxel_mm3)
        if r==5 and budget:
            acc=set()
            curve=[]
            for i,sphere in enumerate(sets):
                acc.update(sphere)
                cost=dc[:i+1]
                curve.append([i+1,len(acc)*voxel_mm3,len(assign(cost,cost<=5))])
            radius_rows[str(r)]['budget_curve']=curve
    return dict(candidate_ids=ids,gt_ids=target,distances=distance,roi=radius_rows,
                minimum_single_roi={str(k):[next((r for r in radii if radius_rows[str(r)]['best'][j]>=k),None)
                                            for j in range(len(target))] for k in (.9,1.)})


def assignments(dc, graph, accepted):
    active=np.flatnonzero(accepted)
    subsets={'distance':assign(dc[active],dc[active]<=5),
             'overlap':assign(np.zeros_like(dc[active]),graph[active])}
    return {name:[[int(active[i]),int(j)] for i,j in pairs] for name,pairs in subsets.items()}


def mask_metrics(pred,truth,affine):
    one=segmentation(pred,truth,affine,1)
    one['nsd_2mm']=segmentation(pred,truth,affine,2)['surface_dice']
    one['relative_volume_error']=ratio(one['signed_volume_mm3'],float(truth.sum()*abs(np.linalg.det(affine[:3,:3]))))
    return one


def cache_identity(metadata):
    import hashlib,json
    fields=('manifest','visit','checkpoint','precision','preprocessing','history','transform','condition','source')
    if any(not metadata.get(k) for k in fields):
        raise ValueError('Incomplete cache identity')
    return hashlib.sha256(json.dumps({k:metadata[k] for k in fields},sort_keys=True).encode()).hexdigest()
