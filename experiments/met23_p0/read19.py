"""One private D19 GET lease. No notebook operations or scientific data transfer."""
import contextlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
import traceback
from . import auto19 as a
from .p1_dispatch import check, connect, dump, ls, sha

PAIRED = '4619e2d27224acf55ba5cd31b4bd9206f6a4f4d46c95bd41d4b3a856416d6ede'
STEM = 'met23-p1-read19-4619e2d272-r1'
DATASET = 'mathewzhou/' + STEM + '-inputs'
TTL = 43200


def authorize(e, head, now):
    check(e['GITHUB_EVENT_NAME'] == 'workflow_dispatch' and e['GITHUB_REF'] == 'refs/heads/main')
    check(e['GITHUB_ACTOR'] == 'Strange-Noah' and e['GITHUB_RUN_ATTEMPT'] == '1')
    check(e['GITHUB_REPOSITORY'] == e['NOVO_REPOSITORY'] == 'Strange-Noah/BrainSeg-Longitudinal')
    check(e['NOVO_APPROVED_WORKSTREAM_REF'] == 'origin/model/longitudinal-tracking')
    check(e['NOVO_SOURCE_SHA'] == head and re.fullmatch('[0-9a-f]{40}', head))
    check(e['ENTRYPOINT'] == 'experiments.met23_p0.read19' and e['MODE'] == 'prepare')
    check(not e['DATASET'] and not e['KERNEL'])
    check(e['FREE_RESOURCE_AUTHORIZED'] == e['FORMAL_TRAINING_AUTHORIZED'] == 'false')
    check(int(e['APPROVED_GPU_BUDGET_SECONDS']) == 0 and 1798560000 <= now < 1798565400)


def grants(pair):
    c, b = pair
    check(b == 'novo-nordisk-pbl-outputs')
    def url(k):
        return c.generate_presigned_url('get_object', Params=dict(Bucket=b, Key=k), ExpiresIn=TTL)
    def group(prefix, pin, tags, chunks=False):
        root = prefix + pin + '/'
        keys = ls(pair, root)
        result = {}
        for tag in sorted(tags | {'final'}):
            check(tag in keys and tag + '.json' in keys)
            rec = dict(get=url(root+tag), proof=url(root+tag+'.json'))
            if chunks and tag != 'final':
                base = tag+'.block'
                count = sum(k.startswith(base) and k[len(base):].isdigit() for k in keys)
                check(0 < count <= 512 and all(base+str(i) in keys for i in range(count)))
                rec['blocks'] = [dict(get=url(root+base+str(i))) for i in range(count)]
            result[tag] = rec
        return dict(plan=pin, outputs=result)
    expires = int(time.time()) + TTL - 120
    return dict(task=a.TASK, expires=expires,
                table=group(a.r.parent.PREFIX, a.r.PARENT, {'scores-'+str(i) for i in range(5)}),
                paired=group('private-bench/met23-p1-paired/', PAIRED, {'scan-'+str(i) for i in range(140)}),
                first=group(a.s.PREFIX, a.FIRST, {x+'-'+str(i) for x in ('S0','S1') for i in range(32)}, True))


def run():
    e = os.environ
    authorize(e, subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(), int(time.time()))
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    def existing():
        return [d for d in api.dataset_list(mine=True, search=STEM) if d.ref == DATASET]
    check(not existing())
    pair = connect(output=True)
    pkg = grants(pair)
    raw = dump(dict(pkg, source=e['NOVO_SOURCE_SHA'], run=e['GITHUB_RUN_ID']))
    print('D19_GET_HASH', sha(raw), len(raw), pkg['expires'], flush=True)
    # Bind one publication to the three immutable plans. No grants or case data in this receipt.
    plans = [pkg[k]['plan'] for k in ('table','paired','first')]
    marker = 'private-bench/met23-p1-direct19/publication/' + sha(dump(plans))
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d/'lease.json').write_bytes(raw)
        (d/'dataset-metadata.json').write_bytes(dump(dict(id=DATASET, title=STEM.replace('-',' ')+' inputs',
                                                          licenses=[dict(name='other')], isPrivate=True)))
        a.save(pair, marker, dump(dict(plans=plans, digest=sha(raw), run=e['GITHUB_RUN_ID'], source=e['NOVO_SOURCE_SHA'])))
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            api.dataset_create_new(tmp, public=False, quiet=True, convert_to_csv=False)
    for _ in range(48):
        rows = existing()
        if rows:
            item, = rows
            check(item.is_private and item.current_version_number == 1)
            try:
                got = a.lease(api, DATASET)
            except Exception:
                pass
            else:
                check(got == raw)
                print('D19_GET_READY', int(item.id), sha(got), pkg['expires'], flush=True)
                return
        time.sleep(5)
    raise RuntimeError('private input pending')


if __name__ == '__main__':
    try:
        run()
    except Exception as exc:
        lines = [v.lineno for v in traceback.extract_tb(exc.__traceback__) if v.filename == __file__]
        print('D19_GET_STOP', type(exc).__name__, lines, flush=True)
        raise SystemExit(1) from None
