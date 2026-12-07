"""CPU-only paired evaluation. Private output uses visit-local slots."""
from pathlib import Path
import argparse
import json
import time
import numpy as np
import nibabel as nib
from scipy import ndimage, signal
from scipy.stats import rankdata
from scipy.special import expit
from scipy.spatial import cKDTree

from candidates import _matched_components, false_positive_mask, fusion_events, hysteresis
from research.evaluate import components, evaluate
from rigid import fit, fit_landmarks, normalize, sample_grid, warp
from synthmorph_cpu import field_data, pull_resample


SETTINGS = [(0,.75),(1,.65),(1,.75),(1,.85),(2,.75)]


def evidence_box(*masks):
    active = np.logical_or.reduce([mask for mask in masks if mask is not None])
    if not active.any():
        return (slice(0,1),)*3
    result = []
    for axis,size in enumerate(active.shape):
        selected = np.flatnonzero(active.any(axis=tuple(i for i in range(3) if i!=axis)))
        result.append(slice(max(0,int(selected[0])-1),min(size,int(selected[-1])+2)))
    return tuple(result)


def evidence(base, result, truth, affine, old_fp=None):
    box = evidence_box(base,result,truth,old_fp)
    offset = np.array([axis.start for axis in box])
    adjusted = affine.copy()
    adjusted[:3,3] = nib.affines.apply_affine(affine,offset)
    base,result,truth,old_fp = (v[box] if v is not None else None for v in (base,result,truth,old_fp))
    metrics0, metrics1 = evaluate(base, truth, adjusted), evaluate(result, truth, adjusted)
    events = fusion_events(base, result, truth, old_fp)
    tp0, tp1 = (m['matched_lesions'] for m in (metrics0, metrics1))
    fp0, fp1 = (m['false_positives'] for m in (metrics0, metrics1))
    recovered, suppressed = (events[k] for k in ('tp_recovery','tp_suppression'))
    introduced, rejected = (events[k] for k in ('fp_introduction','fp_rejection'))
    assert tp1-tp0 == recovered-suppressed and fp1-fp0 == introduced-rejected
    retained = tp0-suppressed
    fn = metrics0['truth_lesions']-tp0
    return dict(metrics=metrics1, **events, tp_retained=retained, fp_retained=fp0-rejected,
                fidelity=[retained,tp0,retained/tp0 if tp0 else None],
                loss=[suppressed,tp0,suppressed/tp0 if tp0 else None],
                recovery=[recovered,fn,recovered/fn if fn else None])


def visit(root, i):
    ref = nib.load(root/f'visit{i}/T1c.nii.gz')
    seg = nib.load(root/f'visit{i}/gt.nii.gz')
    if ref.shape != seg.shape or not np.allclose(ref.affine,seg.affine):
        raise ValueError("Native MRI/label frame mismatch")
    truth = np.asarray(seg.dataobj)==3
    label, lesions = components(truth,ref.affine)
    return ref, normalize(ref.get_fdata(dtype=np.float32)), truth, label, lesions


def probability(cache, i, ref):
    paths = [(cache/f'{i}-{name}.npz', floor) for name,floor in [('v3',.2),('cor',.01),('sag',.01)]]
    if not all(p.is_file() for p,_ in paths):
        return None
    fused = np.zeros(ref.shape,np.float64)
    support = np.zeros(ref.shape,bool)
    for path,floor in paths:
        with np.load(path,allow_pickle=False) as f:
            if tuple(f['shape']) != ref.shape or not np.allclose(f['affine'],ref.affine,atol=1e-5):
                raise ValueError("Probability archive frame mismatch")
            pos = f['pos']
            p = expit(f['logit'].astype(np.float64)).astype(np.float32)
        support.flat[pos] = True
        dense = np.full(ref.shape, floor/2, dtype=np.float32)
        dense.flat[pos] = np.where(p < floor, floor/2, p)
        fused += dense
    fused = (fused/3).astype(np.float32)
    fused[fused < .20] = .10
    return fused,support


def decode(p, support, mask, affine, radius=0, peak=.85):
    return hysteresis(p,support,mask,affine,low=.30,high=.85,supported_high=peak,radius_mm=radius)[0]


def boundary_mm(mask, affine):
    total = 0.
    for axis in range(3):
        padded = np.pad(mask, [(1,1) if j==axis else (0,0) for j in range(3)])
        x,y = [affine[:3,j] for j in range(3) if j != axis]
        total += np.count_nonzero(np.diff(padded,axis=axis))*np.linalg.norm(np.cross(x,y))
    return float(total)


def oracle_integer(old, new):
    def crop(a):
        v = np.argwhere(a)
        lo,hi = v.min(0),v.max(0)+1
        return a[tuple(slice(l,h) for l,h in zip(lo,hi))]
    a,b = crop(old),crop(new)
    counts = signal.fftconvolve(b.astype(float),a[::-1,::-1,::-1],mode='full')
    return float(2*np.rint(counts.max())/(old.sum()+new.sum()))


def landmarks(root, i, ref):
    path = root/f'visit{i}/anatomy.nii.gz'
    if not path.exists():
        return None
    img = nib.load(path)
    if img.shape != ref.shape or not np.allclose(img.affine,ref.affine,atol=1e-5):
        raise ValueError("Anatomy frame mismatch")
    values = np.asarray(img.dataobj)
    groups = [int(n) for n in np.unique(values) if n > 0]
    return values,{n:nib.affines.apply_affine(ref.affine,np.argwhere(values==n).mean(0)) for n in groups}


def score(root, cache, old_i, new_i):
    old, mov, source, source_ids, source_objects = visit(root,old_i)
    ref, target, truth, target_ids, targets = visit(root,new_i)
    same = bool(old.shape==ref.shape and np.allclose(old.affine,ref.affine,atol=1e-5))
    history_map = warp(source_ids,old.affine,ref.affine,ref.shape,np.eye(4),order=0)
    strict = {}
    if same:
        hit = (history_map>0)&truth
        matched = np.unique(np.stack((history_map[hit],target_ids[hit]),axis=1),axis=0)
        strict = {int(b):int(a) for a,b in matched if (matched[:,0]==a).sum()==1 and (matched[:,1]==b).sum()==1}
    oracles = {j:oracle_integer(source_ids==k,target_ids==j) for j,k in strict.items()}
    start = time.monotonic()
    rigid, parameters = fit(mov,target,old.affine,ref.affine)
    times = {'R0':0.,'R1':time.monotonic()-start}
    methods = {'R0':np.eye(4),'R1':rigid}
    anatomy = landmarks(root,old_i,old),landmarks(root,new_i,ref)
    anatomy_status = 'missing_label_pair'
    if all(x is not None for x in anatomy):
        start = time.monotonic()
        common = sorted(set(anatomy[0][1]) & set(anatomy[1][1]))
        fit_ids = [x for x in common if x%2==0]
        try:
            methods['R3'] = fit_landmarks(*[np.array([entry[1][x] for x in fit_ids]) for entry in anatomy])
        except ValueError as error:
            anatomy_status = str(error)
        else:
            anatomy_status = 'measured'
            times['R3'] = time.monotonic()-start
    # A deliberately offset lattice gives a complementary MRI proxy. Target
    # tumour exclusion and lesion-neighbourhood measurements occur only here.
    index = sample_grid(ref.shape,ref.affine,3.,offset=1)
    coords = tuple(index.T)
    target_sample = target[coords]
    ordinary = (target_sample > 0)&~truth[coords]
    distance = cKDTree(nib.affines.apply_affine(ref.affine,np.argwhere(truth))).query(
        nib.affines.apply_affine(ref.affine,index))[0] if truth.any() else np.full(len(index),np.inf)
    local = ordinary & (distance >= 2.) & (distance <= 12.)
    target_g = ndimage.gaussian_gradient_magnitude(target,1.)[coords]
    target_raw = target[coords]
    past = probability(cache,old_i,old)
    present = probability(cache,new_i,ref)
    if past:
        old_pred = decode(*past,np.zeros(old.shape,bool),old.affine)
    elif old_i == 2:
        # The independently verified P2 Tri-view mask for this exam contains zero voxels.
        old_pred = np.zeros(old.shape,bool)
    else:
        old_pred = None
    prior_fp = false_positive_mask(old_pred,source) if old_pred is not None else None
    if present:
        baseline,candidate_ids,peaks,_ = hysteresis(
            *present,np.zeros(ref.shape,bool),ref.affine,low=.30,high=.85,supported_high=.85,radius_mm=0)
        positive_candidate = np.unique(candidate_ids[truth])
        _, candidate_match = _matched_components(target_ids,candidate_ids)
        candidate_positive = np.array([i in candidate_match for i in range(1,len(peaks)+1)],bool)
        positive_n = int(candidate_positive.sum())
        negative_n = len(peaks)-positive_n
        auc = (float((rankdata(peaks)[candidate_positive].sum()-positive_n*(positive_n+1)/2)
                     /(positive_n*negative_n)) if positive_n and negative_n else None)
        candidate_separation = dict(matched=positive_n,unmatched=negative_n,peak_auc=auc,
            matched_peak_median=float(np.median(peaks[candidate_positive])) if positive_n else None,
            unmatched_peak_median=float(np.median(peaks[~candidate_positive])) if negative_n else None)
        present_counts = np.bincount(candidate_ids.ravel())
    else:
        baseline = None
        candidate_separation = None
    results = {}
    dense = None
    synth_path = root/f'R2-pair{new_i}'
    synth_geometry = synth_path/'geometry.json'
    if synth_geometry.exists():
        geo = json.loads(synth_geometry.read_text())
        if geo['sampled_folds'] == 0:
            dense = field_data(synth_path/'history-to-current.nii.gz',ref)
            methods['R2'] = None
            times['R2'] = geo['fit_seconds']
    # Compare image differences on a shared target lattice and shared support.
    common_support = np.ones(len(index),dtype=bool)
    fixed_world = nib.affines.apply_affine(ref.affine,index)
    for name,forward in methods.items():
        source_world = (fixed_world+dense[coords] if forward is None else
                        nib.affines.apply_affine(np.linalg.inv(forward),fixed_world))
        source_points = nib.affines.apply_affine(np.linalg.inv(old.affine),source_world)
        values = ndimage.map_coordinates(mov,source_points.T,order=1,prefilter=False)
        common_support &= values>0
    for name,forward in methods.items():
        begin = time.monotonic()
        if forward is None:
            delta = geo
            inverse_error = geo['inverse_p95_mm']
            def resample(data, order):
                return pull_resample(data,old.affine,ref.affine,dense,order=order)
        else:
            delta = np.linalg.det(forward[:3,:3])
            assert np.isclose(delta,1.,atol=1e-6)
            inverse_error = float(np.max(np.abs(forward@np.linalg.inv(forward)-np.eye(4))))
            def resample(data, order):
                return warp(data,old.affine,ref.affine,ref.shape,forward,order=order)
        readout = resample(mov,1)
        readout_sample = readout[coords]
        readout_g = ndimage.gaussian_gradient_magnitude(readout,1.)[coords]
        del readout
        moved_ids = resample(source_ids,0)
        lesions = []
        for j, obj in enumerate(targets,1):
            region = target_ids==j
            assigned = strict.get(j)
            count = int(region.sum())
            old_instance = moved_ids == assigned if assigned else None
            overlap = int(np.count_nonzero(old_instance & region)) if assigned else None
            lesion = dict(target_id=j, volume_mm3=obj['volume_mm3'],
                          strict_history_id=assigned, status='strict_proxy' if assigned else 'ambiguous',
                          history_union_fraction=float(np.count_nonzero((moved_ids>0)&region)/count),
                          assigned_history_fraction=overlap/count if assigned else None,
                          integer_translation_oracle_dice=oracles.get(j),
                          ideal_history_presence_support=True if assigned else None)
            if present:
                current_ids = np.unique(candidate_ids[region])
                current_ids = current_ids[current_ids!=0]
                lesion.update(current_fused_peak=float(present[0][region&present[1]].max())
                              if (region&present[1]).any() else None,
                              valid_current_probability_voxels=int((region&present[1]).sum()),
                              low_threshold_candidate_ids=current_ids.tolist())
                if assigned:
                    lesion['oracle_presence_support_eligible_candidate_ids'] = current_ids.tolist()
            if assigned:
                lesion['assigned_dice']=float(2*overlap/(old_instance.sum()+count))
                lesion['assigned_centroid_mm']=float(np.linalg.norm(
                    nib.affines.apply_affine(ref.affine,np.argwhere(old_instance).mean(0))-obj['centroid_world_mm']
                )) if old_instance.any() else None
            lesions.append(lesion)
        retained = []
        for j,obj in enumerate(source_objects,1):
            a,b=source_ids==j,moved_ids==j
            n=int(b.sum())
            retained.append(dict(history_id=j,input_volume_mm3=obj['volume_mm3'],
                                 output_volume_mm3=float(n*abs(np.linalg.det(ref.affine[:3,:3]))),
                                 input_surface_mm2=boundary_mm(a,old.affine),output_surface_mm2=boundary_mm(b,ref.affine),
                                 lost=n==0,small=obj['volume_mm3']<100.,
                                 centroid_render_error_mm=float(np.linalg.norm(
                                      nib.affines.apply_affine(ref.affine,np.argwhere(b).mean(0))-
                                      nib.affines.apply_affine(forward,obj['centroid_world_mm']))) if n and forward is not None else None))
        image_metrics={}
        for tag,keep in [('global',ordinary),('perilesional',local),
                         ('global_common',ordinary&common_support),('perilesional_common',local&common_support)]:
            joint=keep&(readout_sample>0)
            image_metrics[tag] = dict(available=int(keep.sum()),overlap=int(joint.sum()),
                 abs_time_difference=float(np.abs(target_raw[joint]-readout_sample[joint]).mean()) if joint.any() else None,
                 edge_mae=float(np.abs(target_g[joint]-readout_g[joint]).mean()) if joint.any() else None,
                 target_iqr=float(np.subtract(*np.percentile(target_raw[joint],[75,25]))) if joint.any() else None,
                 history_iqr=float(np.subtract(*np.percentile(readout_sample[joint],[75,25]))) if joint.any() else None)
        downstream={}
        if present:
            masks={'reviewed':moved_ids>0}
            aligned_fp=None
            if old_pred is not None:
                masks['prediction']=resample(old_pred,0)
                aligned_fp=resample(prior_fp,0)
            for prior, mask in masks.items():
                by_radius = {}
                downstream[prior] = {}
                for radius,peak in SETTINGS:
                    if radius not in by_radius:
                        _, _, _, history_support = hysteresis(
                            *present,mask,ref.affine,low=.30,high=.85,supported_high=.85,radius_mm=radius)
                        by_radius[radius] = history_support
                    historical = by_radius[radius]
                    keep = peaks>=np.where(historical,peak,.85)
                    output = np.r_[False,keep][candidate_ids]
                    result = evidence(baseline,output,truth,ref.affine,
                                      aligned_fp if prior=='prediction' else None)
                    result['candidate_states'] = [
                        dict(candidate_id=j, peak=float(pk), voxels=int(present_counts[j]),
                             overlaps_gt=bool(j in positive_candidate), has_history=bool(historical[j-1]),
                             accepted=bool(keep[j-1]))
                        for j,pk in enumerate(peaks,1)]
                    downstream[prior][f'{radius}mm_{peak}'] = result
        held_out = []
        if all(x is not None for x in anatomy):
            ids = [n for n in common if n%2]
            a,b = (np.array([entry[1][n] for n in ids]) for entry in anatomy)
            if forward is not None:
                mapped = nib.affines.apply_affine(forward,a)
            else:
                reverse = field_data(synth_path/'current-to-history.nii.gz',old)
                points = nib.affines.apply_affine(np.linalg.inv(old.affine),a)
                displacement = np.column_stack([ndimage.map_coordinates(
                    reverse[...,j],points.T,order=1,prefilter=False) for j in range(3)])
                mapped = a+displacement
                del reverse
            held_out = np.linalg.norm(mapped-b,axis=1).tolist()
        results[name]=dict(held_out_anatomy_centroid_mm=held_out,forward=forward.tolist() if forward is not None else None, jacobian=delta, same_native_grid=same,
                           inverse_error=inverse_error,
                           fit_seconds=times[name], evaluation_seconds=time.monotonic()-begin,
                           image_metrics=image_metrics, lesions=lesions, history=retained, downstream=downstream)
    return {'old_slot':old_i,'current_slot':new_i,'R1_parameters':parameters.tolist(),'R3_status':anatomy_status,'candidate_peak_separation':candidate_separation,'methods':results}


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('input',type=Path)
    parser.add_argument('cache',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--pair',type=int,choices=(1,3,4),required=True)
    args=parser.parse_args()
    output=score(args.input,args.cache,args.pair-1,args.pair)
    args.output.write_text(json.dumps(output,allow_nan=False,indent=2,default=lambda x:x.item())+'\n')
    print(f'Pair {args.pair}: {", ".join(output["methods"])}',flush=True)
