"""GT-assisted sphere and target prompts. These assets remain private."""
import numpy as np
from scipy import ndimage
from priors import component_labels


def prompts(raw, affine, radius=2.):
    labels=component_labels(raw)
    shape=raw.shape
    linear=affine[:3,:3]
    limits=np.ceil(radius*np.linalg.norm(np.linalg.inv(linear),axis=1)).astype(int)+1
    result=np.zeros(shape,bool)
    records=[]
    for i,roi in enumerate(ndimage.find_objects(labels),1):
        pts=np.argwhere(labels[roi]==i)+[s.start for s in roi]
        centroid=pts.mean(0)
        axes=[np.arange(max(0,int(c)-h),min(n,int(c)+h+1)) for n,c,h in zip(shape,centroid,limits)]
        grid=np.column_stack([a.ravel() for a in np.meshgrid(*axes,indexing='ij')])
        inside=grid[np.linalg.norm((grid-centroid)@linear.T,axis=1)<=radius+1e-9]
        if not len(inside):
            raise ValueError('Fixed sphere has no valid native voxel center')
        result[tuple(inside.T)]=True
        records.append({'target':i,'sphere_voxels':len(inside)})
    return {'P1':result,'P2':labels>0},records
