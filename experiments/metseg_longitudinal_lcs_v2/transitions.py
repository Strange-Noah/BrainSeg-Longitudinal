"""Add ID-preserving transitions to each private B work point."""
import json
from pathlib import Path
import sys


def change(base,result,ids):
    row={}
    for mode in ('distance','overlap'):
        def sets(work):
            links=work[mode]['pairs']
            matched={a for a,b in links}
            truth={b+1 for a,b in links}
            fp={ids[a] for a in work['accepted'] if a not in matched}
            return truth,fp
        reference,baseline_fp=sets(base)
        target,fp=sets(result)
        row[mode]=dict(tp_recovered=sorted(target-reference),tp_suppressed=sorted(reference-target),
                       fp_introduced=sorted(fp-baseline_fp),fp_rejected=sorted(baseline_fp-fp))
        delta=row[mode]
        assert len(target)-len(reference)==len(delta['tp_recovered'])-len(delta['tp_suppressed'])
        assert len(fp)-len(baseline_fp)==len(delta['fp_introduced'])-len(delta['fp_rejected'])
    return row


def enrich(row):
    ids=[r['id'] for r in row['catalog']]
    base=row['ordinary']['0.85']
    blocks=[row['ordinary']]
    for bank in row.get('metro',{}).values():
        blocks.extend([bank['discrete'],bank['continuous']])
    blocks.append({k:v['B'] for k,v in row.get('oracle',{}).items()})
    for block in blocks:
        for p in block.values():
            p['events_vs_B0']=change(base,p,ids)
    row['identity_contract']={'scope':'visit-local','candidate_namespace':'tri-view:low-0.30:cc26',
                              'ground_truth_namespace':'raw-label3:cc26',
                              'point_assignment_indices':'zero-based positions in the bank and GT raster order'}
    return row


if __name__=='__main__':
    root=Path(sys.argv[1])
    for i in range(5):
        result=enrich(json.loads((root/f'v2-replay-{i}.json').read_bytes()))
        (root/f'v2-ledger-{i}.json').write_text(json.dumps(result,allow_nan=False)+'\n')
