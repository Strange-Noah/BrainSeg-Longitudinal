"""Aggregate from private replay, omitting visit and candidate identifiers."""
import json
from pathlib import Path
from statistics import mean
import numpy as np
from evaluate_lcs import classification

BUDGETS=(.25,.5,1,2,4)
MODES=('fixed','distance','overlap')


def stats(x):
    return [float(t) for t in np.quantile(x,[.50,.90,.95])] if len(x) else None


def curves(banks,mode,truth):
    limits=sorted(set().union(*(set(map(float,b)) for b in banks)),reverse=True)
    pts=[[0,0,None]]
    for t in limits:
        rows=[]
        for b in banks:
            scores=sorted(float(x) for x in b if float(x)>=t)
            if scores:
                rows.append(b[str(scores[0])][mode])
        pts.append([sum(r['tp'] for r in rows),sum(r['fp'] for r in rows),t])
    return [[a,b,t,a/truth,b/len(banks)] for a,b,t in pts]


def envelope(curve):
    return {str(b):max(point[3] for point in curve if point[4]<=b) for b in BUDGETS}


def pareto(curve):
    front=[]
    for pt in sorted(curve,key=lambda r:(r[1],-r[0])):
        if not front or pt[0]>front[-1][0]:
            front.append(pt)
    return front


def fixed_point(banks,keys,kind,truth):
    pts=[]
    for key in keys:
        rows=[a[key][kind] for a in banks]
        tp,fp=sum(r['tp'] for r in rows),sum(r['fp'] for r in rows)
        pts.append([tp,fp,key,tp/truth,fp/len(banks)])
    return pts


def loc(rows):
    n=sum(len(x['gt_ids']) for x in rows)
    out={'truth':n,'candidates':sum(len(x['candidate_ids']) for x in rows)}
    out['distance']={}
    for name in rows[0]['distances']:
        out['distance'][name]={}
        for limit in rows[0]['distances'][name]:
            matches=[v[2] for row in rows for v in row['distances'][name][limit]]
            out['distance'][name][limit]=dict(matched=len(matches),missing=n-len(matches),quantiles=stats(matches))
    out['roi']={}
    for r in rows[0]['roi']:
        data=[x['roi'][r] for x in rows]
        best=[q for d in data for q in d['best']]
        union=[q for d in data for q in d['union']]
        out['roi'][r]=dict(mean_single=mean(best) if best else None,mean_union=mean(union) if union else None,
            paired={k:sum(len(d['paired'][k]) for d in data) for k in data[0]['paired']},
            avg_union_mm3=mean(d['union_mm3'] for d in data),avg_sum_mm3=mean(d['sum_mm3'] for d in data),
            avg_crop_mm3=mean(d['fov_lost_mm3'] for d in data))
    return out


def avg_metrics(rows,keys):
    return {k:mean(vals) if (vals:=[r[k] for r in rows if r[k] is not None]) else None for k in keys}


def run(root):
    visits=[json.loads((root/f'v2-replay-{i}.json').read_bytes()) for i in range(5)]
    pairs=[v for v in visits if 'oracle' in v]
    assert sum(len(v['scores']) for v in visits)==137
    fixed_labels=[x['primary'] is not None for v in visits for x in v['catalog']]
    scores=[s for v in visits for s in v['scores']]
    summary=dict(localization=loc([v['localization'] for v in visits]),
                 classification=classification(fixed_labels,scores,28,5,(.65,.75,.85)),
                 seconds=[v['seconds'] for v in visits],metro={})
    summary['five_visit_froc']={m:curves([v['ordinary'] for v in visits],m,28) for m in MODES}
    for metric in MODES:
        prob=curves([v['ordinary'] for v in pairs],metric,23)
        result={'B0':fixed_point([v['ordinary'] for v in pairs],['0.85'],metric,23)[0],
                'B1':prob,'B1_frontier':pareto(prob),'sensitivity_at_budget':envelope(prob)}
        for history in ('reviewed','predicted'):
            data=[v['metro'][history] for v in pairs]
            kept=fixed_point([v['discrete'] for v in data],list(data[0]['discrete']),metric,23)
            cont=curves([v['continuous'] for v in data],metric,23)
            delta={k:envelope(kept+[[0,0,None,0,0]])[k]-v for k,v in envelope(prob).items()}
            delta_cont={k:envelope(cont)[k]-v for k,v in envelope(prob).items()}
            result[history]=dict(B2=kept,B2_frontier=pareto(kept),B3=cont,
                                 B3_frontier=pareto(cont),delta_sensitivity_B2=delta,delta_sensitivity_B3=delta_cont)
        summary['metro'][metric]=result
    p=pairs[-1]; target=0.8242868781089783
    base=p['ordinary']['0.85']
    lowered=p['ordinary'][str(target)]
    supported=p['metro']['predicted']['discrete']['1mm_0.75']
    assert lowered['accepted']==supported['accepted']
    assert lowered['overlap']['pairs']==supported['overlap']['pairs']
    assert len(set(supported['accepted'])-set(base['accepted']))==1
    summary['same_recovered_candidate_and_gt']=True
    summary['registration']={n:{h:loc([v['registration'][n][h]['localization'] for v in pairs])
                                  for h in ('reviewed','predicted')} for n in pairs[0]['registration']}
    summary['registration_rendering']={}
    for n in summary['registration']:
        summary['registration_rendering'][n]={}
        for h in ('reviewed','predicted'):
            data=[x for v in pairs for x in v['registration'][n][h]['instances']]
            summary['registration_rendering'][n][h]=dict(
                source=len(data),lost=sum(r['lost'] for r in data),
                split=sum(r.get('rendered_components',0)>1 for r in data),
                strict_error_mm=stats([r['strict_center_error'] for r in data if 'strict_center_error' in r]),
                centroid_gap_mm=stats([r['center_gap'] for r in data if r['center_gap'] is not None]))
    summary['oracle']={name:{m:[sum(v['oracle'][name]['B'][m][k] for v in pairs) for k in ('tp','fp')]
                            for m in MODES} for name in pairs[0]['oracle']}
    summary['oracle_support']={name:{
        f'history_{int(h)}_current_{int(c)}':sum([h,c]==flags for v in pairs
            for flags in v['oracle'][name]['target_support'].values())
        for h in (False,True) for c in (False,True)} for name in pairs[0]['oracle']}
    summary['perturb']=[]
    for cols in zip(*(p['perturbation'] for p in pairs)):
        x=cols[0]
        summary['perturb'].append(dict(requested_mm=x['requested_mm'],matches_5mm=sum(r['matched_5mm'] for r in cols),
            tp=sum(r['joint_B']['overlap']['tp'] for r in cols),fp=sum(r['joint_B']['overlap']['fp'] for r in cols),
            mean_shared_l1=mean(r['shared_l1'] for r in cols),mean_subvoxel_mm=mean(r['subvoxel_mm'] for r in cols),
            lost_voxels=sum(r['lost_voxels'] for r in cols)))
    summary['V_I']={}
    for key,v in visits[0]['views'].items():
        if key=='size_filter': continue
        summary['V_I'][key]={t:[sum(r['views'][key][t]['overlap'][f] for r in visits) for f in ('tp','fp')] for t in v}
    summary['size_filter']={t:[sum(r['views']['size_filter'][t]['overlap'][f] for r in visits) for f in ('tp','fp')]
                            for t in visits[0]['views']['size_filter']}
    summary['candidate_features']={}
    for name in ('physical_volume_mm3','surface_area_mm2','compactness','mean','peak','p90'):
        summary['candidate_features'][name]=[stats([v['features'][str(r['id'])][name] for v in visits for r in v['catalog']
                if (r['primary'] is not None)==flag]) for flag in (True,False)]
    feature_rows=[json.loads((root/f'v2-features-{i}.json').read_bytes()) for i in range(5)]
    summary['feature_seconds']=[r['seconds'] for r in feature_rows]
    for name in ('tube','blob','brain_surface_center_mm'):
        summary['candidate_features'][name]=[stats([f['features'][str(r['id'])][name]
            for v,f in zip(visits,feature_rows) for r in v['catalog']
            if (r['primary'] is not None)==flag]) for flag in (True,False)]
    contour=[json.loads((root/f'v2-contours-{i}.json').read_bytes()) for i in (1,3,4)]
    summary['contours']={}
    keys=('dice','hd95_mm','assd_mm','surface_dice','nsd_2mm','signed_volume_mm3','absolute_volume_mm3','relative_volume_error')
    for mode in ('reviewed','prediction'):
        summary['contours'][mode]={}
        for arm in ('baseline','A','B','AB'):
            data=[x['metrics'][mode][arm] for x in contour]
            own=[x for r in data for x in r['own'].values()]
            common=[r['own'][str(k)] for r,v in zip(data,contour) for k in v['common_gt']]
            change=[q for r in data for q in r['true_two_timepoint_change_error_mm3']]
            # Pilot visit 1 belongs to one patient, visits 3 and 4 to the other.
            macro=mean([data[0]['team']['dice'],mean(r['team']['dice'] for r in data[1:])])
            summary['contours'][mode][arm]=dict(own_n=len(own),own=avg_metrics(own,keys),common_n=len(common),
                common=avg_metrics(common,keys),all_dice=sum(x['dice'] for x in own)/23,
                change_n=len(change),change_mae=mean(change) if change else None,team_patient_macro_dice=macro)
    return summary


if __name__=='__main__':
    import sys
    summary=run(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(summary,allow_nan=False,indent=2)+'\n')
