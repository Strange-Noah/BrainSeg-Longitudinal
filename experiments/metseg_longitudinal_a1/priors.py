"""Build diagnostic prompts from explicitly adjudicated component links."""
import numpy as np
from scipy import ndimage

CC=np.ones((3,3,3),bool)


def component_labels(raw):
    return ndimage.label(raw==3,structure=CC)[0]


def build(history, current, links, affine):
    """Return A2, A3 and A4 on a common native grid with explicit audit."""
    if history.shape!=current.shape:
        raise ValueError('History and current labels need the same native lattice')
    pairs=[(int(a),int(b)) for a,b in links]
    if not pairs or any(len({p[i] for p in pairs})!=len(pairs) for i in (0,1)):
        raise ValueError('Expected independently adjudicated one-to-one links')
    a,b=component_labels(history),component_labels(current)
    unlinked=(a>0)&~np.isin(a,[x for x,_ in pairs])
    oracle=unlinked.copy()
    exact=unlinked.copy()
    audit=[]
    for i,j in pairs:
        q,r=np.argwhere(a==i),np.argwhere(b==j)
        if i<1 or j<1 or not len(q) or not len(r):
            raise ValueError('Unknown instance label')
        target=r.mean(0)-q.mean(0)
        offsets=-np.floor(-target+.5).astype(int)
        points=q+offsets
        valid=((points>=0)&(points<a.shape)).all(1)
        if not valid.all():
            raise ValueError('Location Oracle must preserve the entire linked shape')
        oracle[tuple(points.T)]=True
        exact[tuple(r.T)]=True
        audit.append(dict(historical=i,current=j,voxels=len(q),
            requested_ras_mm=(affine[:3,:3]@target).tolist(),
            rendered_ras_mm=(affine[:3,:3]@offsets).tolist()))
    return {'A2':a>0,'A3':oracle,'A4':exact},audit
