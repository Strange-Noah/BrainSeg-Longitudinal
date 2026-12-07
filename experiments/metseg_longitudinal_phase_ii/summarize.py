"""Aggregate paired results without publishing lesion- or patient-level rows."""
import argparse
import json
from pathlib import Path
from statistics import mean,median


def summarize(path):
    pairs = [json.loads((path/f'comparison-pair{i}.json').read_text()) for i in (1,3,4)]
    assert len({p['current_slot'] for p in pairs})==3
    out={'pairs':len(pairs),'r3_status':[p.get('R3_status') for p in pairs],'methods':{}}
    for method in ('R0','R1','R2','R3'):
        selected=[p['methods'][method] for p in pairs if method in p['methods']]
        refs=[l for p in selected for l in p['lesions'] if l['status']=='strict_proxy']
        if not selected:
            out['methods'][method]={'status':'not_measured','pairs':0}
            continue
        historical=[l for p in selected for l in p['history']]
        geom={}
        for scope in ('global','perilesional','global_common','perilesional_common'):
            rows=[p['image_metrics'][scope] for p in selected]
            geom[scope]={metric:(mean(vals) if (vals:=[r[metric] for r in rows if r[metric] is not None]) else None)
                         for metric in ('abs_time_difference','edge_mae','history_iqr')}
            geom[scope]['samples_with_overlap']=sum(r['overlap'] for r in rows)
        held=[d for row in selected for d in row['held_out_anatomy_centroid_mm']]
        downstream={}
        for mode in ('reviewed','prediction'):
            observed=[row['downstream'][mode] for row in selected if mode in row['downstream']]
            downstream[mode]={'pairs':len(observed),'conditions':{}}
            if observed:
                for name in observed[0]:
                    samples=[o[name] for o in observed]
                    matched,total,fp=(sum(s['metrics'][k] for s in samples)
                                      for k in ('matched_lesions','truth_lesions','false_positives'))
                    downstream[mode]['conditions'][name]=dict(
                        matched=matched,total=total,fp=fp,dice_mean=mean(s['metrics']['dice'] for s in samples),
                        recovered=sum(s['tp_recovery'] for s in samples),
                        suppressed=sum(s['tp_suppression'] for s in samples),
                        historical_fp=sum(s['historical_fp_continuation'] for s in samples)
                        if mode=='prediction' else None)
        out['methods'][method]={
            'status':'complete' if len(selected)==len(pairs) else 'partial',
            'pairs':len(selected),'history_instances':len(historical),
            'lost':sum(l['lost'] for l in historical),'small_lost':sum(l['lost'] and l['small'] for l in historical),
            'strict_instances':len(refs),'ambiguous_targets':sum(len(p['lesions']) for p in selected)-len(refs),
            'strict_dice':mean(l['assigned_dice'] for l in refs) if refs else None,
            'strict_coverage':mean(l['assigned_history_fraction'] for l in refs) if refs else None,
            'oracle_presence_candidates':sum(bool(l.get('oracle_presence_support_eligible_candidate_ids')) for l in refs),
            'strict_existing_history_overlap':sum(l['assigned_history_fraction']>0 for l in refs),
            'strict_integer_oracle':mean(l['integer_translation_oracle_dice'] for l in refs) if refs else None,
            'native_history_volume_absolute_change_mm3':median(abs(l['output_volume_mm3']-l['input_volume_mm3'])
                                                            for l in historical) if historical else None,
            'native_history_surface_absolute_change_mm2':median(abs(l['output_surface_mm2']-l['input_surface_mm2'])
                                                            for l in historical) if historical else None,
            'geometry':geom,'anatomy_holdout_n':len(held),
            'anatomy_holdout_median_mm':median(held) if held else None,
            'fit_seconds':[p['fit_seconds'] for p in selected],
            'scoring_seconds':[p['evaluation_seconds'] for p in selected],
            'downstream':downstream,
        }
    return out


if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('measured',type=Path)
    arg.add_argument('output',type=Path)
    a=arg.parse_args()
    a.output.write_text(json.dumps(summarize(a.measured),indent=2,allow_nan=False)+'\n')
