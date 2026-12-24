"""Read-only D08 acceptance. No training, unpickling, grants or provider writes."""
import io
import json
import math
import os
import tarfile
from collections import Counter, defaultdict
from cloud.storage import connect
from .formal import CLAIM, SLUG, check, collect, read, sha

PLAN = 'bce916117a87ab314ec45f12cf45156a2aed3ddd04637572e27f00585817f229'
ARCHIVE = '88383e3ca43591f1f371bfa2381c3419e67d8cc7dc8dbd4cc6955e23b04252e2'
ORIGINAL = '66dbcf07c7bc09454ae7dc255f52d1542f13f6c9'
SOURCE = '576095f0914757ab8cb56c3468256a52dad692cf'
LIMITS = ('1', '2', '4')


def verify(files):
    d = json.loads(files['summary.json'])
    folds = [json.loads(files[f'oof-{i}.json']) for i in range(5)]
    subjects = [{v['pid'] for v in f['test']} for f in folds]
    patients = set.union(*subjects)
    check(len(patients) == sum(map(len, subjects)) == 42)
    exams = set()
    info = []
    counts = {k: defaultdict(Counter) for k in LIMITS}
    for i, f in enumerate(folds):
        detail = d['details'][i]
        check(detail['model'] == sha(files[f'model-{i}.pkl']))
        nxt = (i + 1) % 5
        check({(v['pid'], v['exam']) for v in f['cal']} ==
              {(v['pid'], v['exam']) for v in folds[nxt]['test']})
        sizes = [len(patients - subjects[i] - subjects[nxt]), len(subjects[nxt]), len(subjects[i])]
        check(detail['patients'] == sizes)
        row = dict(fold=i, patients=sizes, fit=detail['fit'], positive=detail['positive'],
                   scans=len(f['test']), candidates=sum(len(v['rows']) for v in f['test']), budgets={})
        for v in f['test']:
            check(v['exam'] not in exams)
            exams.add(v['exam'])
            check(all(math.isfinite(r['score']) and 0 <= r['score'] <= 1 for r in v['rows']))
            for k in LIMITS:
                c = counts[k][v['pid']]
                seen = set()
                for r in v['rows']:
                    if r['score'] >= f['thresholds'][k]:
                        c['n'] += 1
                        if len(r['hits']) == 1:
                            seen.add(int(next(iter(r['hits']))))
                        elif len(r['hits']) > 1:
                            c['merged'] += 1
                for j, diam in enumerate(v['diam'], 1):
                    for name in ('all', 'micro' if diam < 3 else 'large'):
                        c[name] += 1
                        c[name+'_tp'] += int(j in seen)
        for k in LIMITS:
            m = detail['metrics'][k]
            t = m['test']
            check(m['threshold'] == f['thresholds'][k] and m['cal']['fp_scan'] <= int(k))
            row['budgets'][k] = [m['threshold'], m['cal']['fp_scan'], t['fp_scan'], t['tp'],
                                 t['total']['all'], t['matched'].get('micro', 0), t['total'].get('micro', 0)]
        info.append(row)
    check(len(exams) == 140 and sum(r['candidates'] for r in info) == 12207)
    result = {}
    for k in LIMITS:
        a = d['metrics'][k]
        group = counts[k].values()
        check(sum(c['n'] for c in group) == a['n'] and sum(c['merged'] for c in group) == a['merged'])
        for name in ('all', 'micro', 'large'):
            values = [c[name+'_tp']/c[name] for c in group if c[name]]
            check(sum(c[name] for c in group) == a['total'][name])
            check(sum(c[name+'_tp'] for c in group) == a['matched'][name])
            check(len(values) == a['macro'][name]['n'] and
                  math.isclose(sum(values)/len(values), a['macro'][name]['mean'], abs_tol=1e-12))
        result[k] = {j: a[j] for j in ('macro', 'retained', 'affected', 'strict_point', 'fragmented')}
    for name in ('candidate_AP', 'point_AP'):
        result[name] = d['metrics'][name]
    return dict(folds=info, metrics=result, seconds=d['seconds'], prepare=d['prepare'],
                sklearn=d['sklearn'], numpy=d['numpy'], members={k: sha(v) for k, v in files.items()})


def main():
    e = os.environ
    check(e['MODE'] == 'collect' and e['GITHUB_REPOSITORY'] == 'Strange-Noah/BrainSeg-Longitudinal'
          and e['GITHUB_EVENT_NAME'] == 'workflow_dispatch' and e['GITHUB_ACTOR'] == 'Strange-Noah'
          and e['GITHUB_REF'] == 'refs/heads/main' and e['MET23_HGB_SHA256'] == PLAN
          and e['APPROVED_GPU_BUDGET_SECONDS'] == '0' and e['FORMAL_TRAINING_AUTHORIZED'] == 'true'
          and e['FREE_RESOURCE_AUTHORIZED'] == 'true' and e['GPU_SESSION_SECONDS'] == '2700')
    prefix = 'private-bench/'+SLUG+'/'+PLAN+'/'
    raw = read(connect(), prefix+'plan.json', 8192)
    plan = json.loads(raw)
    check(sha(raw) == PLAN and plan['controller'] == ORIGINAL and plan['source'] == SOURCE)
    out = connect(output=True)
    claim = json.loads(read(out, CLAIM, 2048))
    check(claim['plan'] == PLAN and str(claim['run']) == '51422596026')
    proof = json.loads(read(out, prefix+'result.tar.receipt', 2048))
    check(proof == dict(sha256=ARCHIVE, plan=PLAN))
    body = read(out, prefix+'result.tar', 300000000)
    check(sha(body) == ARCHIVE)
    collect(body, plan)
    with tarfile.open(fileobj=io.BytesIO(body), mode='r:') as t:
        files = {m.name[7:]: t.extractfile(m).read() for m in t if m.isfile()}
    check(set(files) == {'summary.json', 'hash.json'} |
          {k for i in range(5) for k in (f'model-{i}.pkl', f'oof-{i}.json')})
    result = verify(files)
    result.update(bytes=len(body), bundle=plan['bundle'], receipt=sha(read(out, prefix+'result.tar.receipt', 2048)))
    print('MET23_VERIFIED', json.dumps(result, allow_nan=False, separators=(',', ':')))
    print('MET23_FORMAL_ACCEPTED', ARCHIVE)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        import traceback
        print('check lines', [x.lineno for x in traceback.extract_tb(exc.__traceback__) if x.filename == __file__])
        raise RuntimeError('Read-only audit stopped: '+type(exc).__name__) from None
