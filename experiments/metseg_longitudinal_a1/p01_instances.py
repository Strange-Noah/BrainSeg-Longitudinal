"""Parent-constrained separation at P01's frozen hysteresis operating point."""
from itertools import combinations
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.segmentation import watershed

CONNECTIVITY = np.ones((3, 3, 3), bool)
TREE_LEVELS = (.55, .60, .65, .70, .75, .80, .85, .90, .95, .99)
MIN_DISTANCE_MM = 2.0
MIN_PROMINENCE = .05


def physical(voxels, affine):
    return np.asarray(voxels) @ affine[:3, :3].T + affine[:3, 3]


def saddle(values, support, a, b):
    """Exact maximin for 26-neighbor paths between two voxels in the parent."""
    maximum = min(values[a], values[b])
    levels = np.unique(values[support & (values <= maximum)])
    low, high = 0, len(levels) - 1
    while low < high:
        mid = (low + high + 1) // 2
        labels, _ = ndi.label(support & (values >= levels[mid]), CONNECTIVITY)
        if labels[a] and labels[a] == labels[b]:
            low = mid
        else:
            high = mid - 1
    return float(levels[low])


def tree(values, support):
    prev = np.where(support, 1, 0)
    ids = ['parent']
    rows, splits = [], []
    for level in TREE_LEVELS:
        labels, _ = ndi.label(support & (values >= np.float32(level)), CONNECTIVITY)
        nodes = []
        for index, roi in enumerate(ndi.find_objects(labels), 1):
            active = labels[roi] == index
            coords = np.argwhere(active) + [s.start for s in roi]
            peak = tuple(coords[np.argmax(values[tuple(coords.T)])])
            node = dict(id=f'{level:.2f}/{index}', ancestor=ids[prev[peak] - 1],
                        peak=peak, n=int(len(coords)), level=level)
            nodes.append(node)
        for old in ids:
            children = [n for n in nodes if n['ancestor'] == old]
            if len(children) > 1:
                splits.extend(n['peak'] for n in children)
        rows.extend(nodes)
        prev, ids = labels, [n['id'] for n in nodes]
    return rows, splits


def peak_seeds(values, support):
    peaks = support & (values == ndi.maximum_filter(np.where(support, values, -np.inf),
                                                        size=3, mode='constant', cval=-np.inf))
    labels, _ = ndi.label(peaks, CONNECTIVITY)
    result = []
    for index, roi in enumerate(ndi.find_objects(labels), 1):
        coords = np.argwhere(labels[roi] == index) + [s.start for s in roi]
        result.append(tuple(coords[0]))
    return result


def filtered_seeds(values, support, points, affine):
    chosen = []
    for point in sorted(set(points), key=lambda p: (-values[p], p)):
        if any(np.linalg.norm(physical(np.subtract(point, other), affine) - affine[:3, 3])
               < MIN_DISTANCE_MM or min(values[point], values[other]) - saddle(values, support, point, other)
               < MIN_PROMINENCE for other in chosen):
            continue
        chosen.append(point)
    return chosen


def position_seeds(centers, coords, offset, affine):
    if not centers:
        return []
    target = physical(np.asarray(centers), affine)
    d, idx = cKDTree(physical(coords + offset, affine)).query(target)
    return list(dict.fromkeys(tuple(coords[i]) for d_i, i in zip(d, idx) if d_i <= MIN_DISTANCE_MM))


def separate(coords, probability, affine, history_centers, gt_centers):
    offset = coords.min(axis=0)
    box = tuple(slice(a, b + 1) for a, b in zip(offset, coords.max(axis=0)))
    values = probability[box]
    local = coords - offset
    support = np.zeros(values.shape, bool)
    support[tuple(local.T)] = True
    nodes, split_points = tree(values, support)
    primary = tuple(local[np.argmax(values[tuple(local.T)])])
    maxima=peak_seeds(values,support)
    seeds = dict(I0=[primary],
                 I1=filtered_seeds(values,support,[primary,*split_points],affine),
                 I2=filtered_seeds(values,support,maxima,affine),
                 I3=position_seeds(history_centers,local,offset,affine),
                 I4=position_seeds(gt_centers,local,offset,affine))
    for key in ('I3','I4'):
        if len(seeds[key]) < 2:
            seeds[key] = [primary]
    output = {}
    for method, points in seeds.items():
        marks=np.zeros(support.shape,np.int32)
        for i,point in enumerate(points,1):
            marks[point]=i
        partition=watershed(-values, marks, mask=support, connectivity=CONNECTIVITY)[tuple(local.T)]
        if partition.min()!=1 or (np.bincount(partition)[1:] == 0).any() or partition.max()!=len(points):
            raise ValueError('Separation lost support or a seed')
        pairs = []
        for a,b in combinations(points,2):
            s = saddle(values,support,a,b)
            pairs.append(dict(seed_values=[float(values[a]),float(values[b])],saddle=s,
                              prominence=float(min(values[a],values[b])-s)))
        output[method]=(partition,dict(seeds=[(np.asarray(p)+offset).tolist() for p in points],pairs=pairs))
    for row in nodes:
        row['peak'] = (np.asarray(row['peak']) + offset).tolist()
    diagnostics=[]
    for q in maxima:
        if q==primary:
            continue
        s=saddle(values,support,primary,q)
        diagnostics.append(dict(voxel=(np.asarray(q)+offset).tolist(),peak=float(values[q]),saddle=s,
            distance_mm=float(np.linalg.norm(affine[:3,:3]@np.subtract(q,primary))),
            prominence=float(min(values[primary],values[q])-s)))
    return output, {'nodes':nodes,'primary':(np.asarray(primary)+offset).tolist(),
                    'primary_peak':float(values[primary]),'peak_to_primary':diagnostics}
