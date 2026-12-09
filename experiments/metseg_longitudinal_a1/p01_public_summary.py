"""Export publishable aggregate data from the private P01 mechanism record."""
import argparse
import json
from pathlib import Path


def point(row):
    return {**{k:row[k] for k in ('low','high') if k in row},
            **{k:{n:row[k][n] for n in ('tp','fp','fn') if n in row[k]}
               for k in ('overlap','distance','fixed') if k in row}}


def safe_point(row):
    return {n:row[n] for n in ('low','high','tp','fp','fn') if n in row}


def aggregate(data):
    out={'settings':{k:v for k,v in data['settings'].items() if k!='history_seeds'},'arms':{},'transitions':{}}
    for arm,x in data['arms'].items():
        summary=dict(work=point(x['work']),curves={low:[point(r) for r in rows] for low,rows in x['curves'].items()})
        summary['budgets']={key:{lane:{fp:safe_point(row) for fp,row in values.items()}
                    for lane,values in x[key].items()} for key in ('fixed_budget','grid_budget')}
        summary['pareto']={lane:[safe_point(row) for row in rows] for lane,rows in x['pareto'].items()}
        summary['methods']={}
        for method,entry in data['separation'][arm].items():
            scores={}
            for lane,matched in entry['contours'].items():
                values=list(matched.values())
                scores[lane]={'n':len(values)}
                for k in ('dice','nsd_2mm','hd95_mm','assd_mm','absolute_volume_mm3'):
                    defined=[v[k] for v in values if v[k] is not None]
                    scores[lane][k]=sum(defined)/len(defined) if defined else None
            summary['methods'][method]={'work':point(entry['working']),'team_semantic':entry['team_semantic'],
                                        'matched_contours':scores,
                                        'split_parents':sum(len(r['children'])>1 for r in entry['lineage'].values())}
        out['arms'][arm]=summary
    for key,x in data['transition'].items():
        count_fields=('tp_added','tp_lost','fp_added','fp_lost','fp_paired')
        out['transitions'][key]={**{k:len(x[k]) for k in count_fields},
             **{k:x[k] for k in ('zones','prompt_agreement','missing_n','excess_n','R_missing','R_reject','D_refine')}}
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('private',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(aggregate(json.loads(a.private.read_bytes())),allow_nan=False,indent=2)+'\n')
