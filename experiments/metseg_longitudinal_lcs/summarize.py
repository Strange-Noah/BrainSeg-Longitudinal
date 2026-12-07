"""Publish aggregate metrics only."""
import argparse
from pathlib import Path
import json
from statistics import mean,median
from evaluate_lcs import classification


def aggregate(root):
    visits=[json.loads((root/f'lcs-{i}.json').read_bytes()) for i in range(5)]
    follow=[v for v in visits if v['conditions']]
    labels=[x for v in visits for x in v['labels']]
    scores=[x for v in visits for x in v['scores']]
    gt=sum(v['localization']['truth'] for v in visits)
    assert gt==28 and len(follow)==3
    obj=classification(labels,scores,gt,len(visits),(.65,.75,.85))
    obj['duplicates']=sum(len(v['duplicate_candidates']) for v in visits)
    obj['merges']=sum(len(v['merges']) for v in visits)
    obj['splits']=sum(len(v['splits']) for v in visits)
    def loc(rows):
        result=dict(candidates=sum(r['candidates'] for r in rows),truth=sum(r['truth'] for r in rows))
        for radius in ('2','5','10'):
            e=[r['radii'][radius] for r in rows]
            distances=[d for r in e for _,_,d in r['matches']]
            cover=[x for r in e for x in r['coverage']]
            result[radius]=dict(matched=len(distances),distance_median_mm=median(distances) if distances else None,
                                mean_gt_voxel_coverage=mean(cover) if cover else None,
                                mean_search_mm3=mean(r['search_mm3'] for r in e))
        result['90pct_radius_histogram']={str(r):sum(x==r for v in rows for x in v['minimum_grid_radius_for_90pct'])
                                           for r in (2,5,10,None)}
        return result
    regs={}
    for method in ('R0','R1','R2','R3'):
        rows=[v['registrations'][method] for v in follow]
        regs[method]=loc(rows)
        regs[method]['history_lost']=sum(len(r['lost_history_ids']) for r in rows)
        seg=[r for v in rows for r in v['common_segmentation'].values()]
        regs[method]['conditional_segmentation']=dict(n=len(seg))
        for key in ('dice','hd95_mm','assd_mm','surface_dice','absolute_volume_mm3'):
            vals=[x[key] for x in seg if x[key] is not None]
            regs[method]['conditional_segmentation'][key]=mean(vals) if vals else None
        vc=[x['absolute_mm3'] for v in rows for x in v.get('strict_volume_change',{}).values()]
        regs[method]['strict_change_error']=dict(n=len(vc),mae_mm3=mean(vc) if vc else None)
    def counts(rows):
        return {k:sum(r[k] for r in rows) for k in ('tp','fp')}
    ceiling={n:counts([v['conditions'][n] for v in follow]) for n in follow[0]['conditions']}
    perturb={}
    for shift in ('-5','-2','0','2','5'):
        rows=[v['perturbation'][shift] for v in follow]
        assert all(r['mask_only']==r['joint_mri_mask'] for r in rows)
        perturb[shift]=dict(**counts([r['mask_only'] for r in rows]),
                            localization=loc([r['localization'] for r in rows]),
                            joint_mri_normalized_l1=mean(r['joint_mri_normalized_l1'] for r in rows),
                            lost_voxels=sum(r['mask_fov_voxels_lost'] for r in rows),
                            rendered_shift_mm=mean(sum(v*v for v in r['rendered_shift_mm'])**.5 for r in rows))
    return dict(visits=len(visits),followups=len(follow),truth=gt,candidate_classification=obj,
                metseg_localization=loc([v['localization'] for v in visits]),registration=regs,
                B_fixed_ceiling=ceiling,B_fixed_perturbation=perturb,
                strict=sum(len(v['strict_history']) for v in follow),
                followup_truth=sum(v['localization']['truth'] for v in follow))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(aggregate(a.root),allow_nan=False,indent=2)+'\n')
