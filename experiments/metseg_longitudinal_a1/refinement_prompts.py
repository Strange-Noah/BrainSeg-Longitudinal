"""Render P01's three diagnostic priors in the exact current native lattice."""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from priors import CC, component_labels
from runner import binary_geometry, hash_file


def footprint(affine,radius):
    """All voxel-center offsets within radius on the physical lattice."""
    linear=affine[:3,:3]
    limits=np.ceil(radius*np.linalg.norm(np.linalg.inv(linear),axis=1)).astype(int)
    grid=np.stack(np.meshgrid(*(np.arange(-n,n+1) for n in limits),indexing='ij'),axis=-1)
    return np.linalg.norm(grid@linear.T,axis=-1)<=radius+1e-9


def morph(coords,shape,affine,mode):
    kernel=footprint(affine,1.)
    margin=np.array(kernel.shape)//2
    start=coords.min(0)-margin
    size=coords.max(0)-start+1+margin
    local=np.zeros(size,bool)
    local[tuple((coords-start).T)]=True
    op=ndi.binary_erosion if mode=='P3' else ndi.binary_dilation
    rendered=np.argwhere(op(local,structure=kernel,border_value=0))+start
    if not len(rendered):
        return coords,'erosion_not_applicable'
    centered=coords.mean(0)-rendered.mean(0)
    rendered+=-np.floor(-centered+.5).astype(int)
    valid=np.all((rendered>=0)&(rendered<shape),axis=1)
    return rendered[valid],None if valid.all() else 'fov_truncated'


def render(labels,affine,mode):
    linear=affine[:3,:3]
    voxel_volume=abs(np.linalg.det(linear))
    requested=np.array([2.,0.,0.]) if mode=='P5' else np.zeros(3)
    offset=-np.floor(-np.linalg.solve(linear,requested)+.5).astype(int)
    combined=np.zeros(labels.shape,bool)
    children={}
    rows={}
    for index,roi in enumerate(ndi.find_objects(labels),1):
        coords=np.argwhere(labels[roi]==index)+[s.start for s in roi]
        if mode=='P5':
            rendered=coords+offset
            valid=np.all((rendered>=0)&(rendered<labels.shape),axis=1)
            status=None if valid.all() else 'fov_truncated'
            rendered=rendered[valid]
        else:
            rendered,status=morph(coords,labels.shape,affine,mode)
        if not len(rendered):
            raise ValueError('A prompt instance was lost to FOV clipping')
        combined[tuple(rendered.T)]=True
        children[index]=np.ravel_multi_index(rendered.T,labels.shape)
        local=rendered-rendered.min(0)
        single=np.zeros(local.max(0)+1,bool)
        single[tuple(local.T)]=True
        n_components=ndi.label(single,CC)[1]
        actual=linear@(rendered.mean(0)-coords.mean(0))
        error=float(np.linalg.norm(actual-requested))
        rows[index]=dict(gt_id=index,voxels=len(rendered),gt_voxels=len(coords),
             volume_mm3=len(rendered)*voxel_volume,gt_volume_mm3=len(coords)*voxel_volume,
             centroid_ras=nib.affines.apply_affine(affine,rendered.mean(0)).tolist(),
             requested_ras_mm=requested.tolist(),actual_ras_mm=actual.tolist(),
             rendering_error_mm=error,component_count=int(n_components),status=status)
    union,n=ndi.label(combined,CC)
    reverse={}
    for i,idx in children.items():
        ids=np.unique(union.flat[idx])
        rows[i]['union_components']=ids.tolist()
        for u in ids:
            reverse.setdefault(u,[]).append(i)
    for row in rows.values():
        linked=set(k for u in row['union_components'] for k in reverse[u])
        row['merged_with']=sorted(linked-{row['gt_id']})
        row['eligible']=row['status'] is None and row['rendering_error_mm']<=.5 and row['component_count']==1 and not row['merged_with']
    return combined,children,dict(instances=rows,union_components=int(n),union_voxels=int(combined.sum()))


def generate(gt,reference,exact,dest):
    ref=nib.load(reference)
    gt_img=nib.load(gt)
    binary_geometry(exact,reference)
    if gt_img.shape!=ref.shape or not np.allclose(gt_img.affine,ref.affine,atol=1e-5,rtol=0):
        raise ValueError('Raw label and reference are not coincident')
    label=component_labels(np.asarray(gt_img.dataobj))
    if not np.array_equal(np.asarray(nib.load(exact).dataobj)>0,label>0):
        raise ValueError('Exact frozen P2 differs from the raw enhancing label')
    dest.mkdir(parents=True,mode=0o700,exist_ok=True)
    archive={}
    records={}
    for mode in ('P3','P4','P5'):
        mask,children,audit=render(label,ref.affine,mode)
        hdr=ref.header.copy()
        hdr.set_data_dtype(np.uint8)
        path=dest/f'{mode}.nii.gz'
        nib.save(nib.Nifti1Image(mask.astype(np.uint8),ref.affine,hdr),path)
        binary_geometry(path,reference)
        if not np.array_equal(np.asarray(nib.load(path).dataobj)>0,mask):
            raise ValueError('NIfTI rendering readback differs')
        records[mode]=dict(sha256=hash_file(path),**audit)
        archive.update({f'{mode}_{i}':v for i,v in children.items()})
    np.savez_compressed(dest/'REFINEMENT_SUPPORT_PRIVATE.npz',**archive)
    (dest/'REFINEMENT_GEOMETRY_PRIVATE.json').write_text(json.dumps(records,indent=2)+'\n')
    return records


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('gt','reference','exact','dest'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    generate(args.gt,args.reference,args.exact,args.dest)
