"""One fixed synthetic CPU test. No research grants, model weights or formal dispatch."""
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
import traceback
import zipfile

from .dispatch import cli, require as check
from cloud.storage import connect

PINNED = {'bundle': '922d9439c2309d2dd7016789970e91ab0c1466085d8d2027dde86467c243d992', 'members': 36, 'science': 'e8a4b2651b9a32b6a6675ef517b3ad9024bd08e4', 'suite': 'e40dc92f0f7cd5bc3edba171d2f3b82baf62959a602aa433b14285b09c64c957', 'tests': 28}
IMAGE = '7de5e1496c568335455c8bb1f86f5c36f0591e87e92e9aa9f0eefcd07f227c66'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def authorize(e):
    check(e['GITHUB_ACTOR'] == 'Strange-Noah' and e['GITHUB_REF'] == 'refs/heads/main')
    check(e['GITHUB_EVENT_NAME'] == 'workflow_dispatch')
    check(e['GITHUB_REPOSITORY'] == e['NOVO_REPOSITORY'] == 'Strange-Noah/BrainSeg-Longitudinal')
    check(e['NOVO_APPROVED_WORKSTREAM_REF'] == 'origin/model/longitudinal-tracking')
    check(re.fullmatch('[a-f0-9]{40}', e['NOVO_SOURCE_SHA']))
    check(e['ENTRYPOINT'] == 'experiments.met23_p0.d14_test')
    check(e['MODE'] in ('validate', 'benchmark', 'collect') and not e['KERNEL'] and not e['DATASET'])
    check(e['FREE_RESOURCE_AUTHORIZED'] == e['FORMAL_TRAINING_AUTHORIZED'] == 'false')
    check(int(e['APPROVED_GPU_BUDGET_SECONDS']) == 0 and int(e['GPU_SESSION_SECONDS']) == 600)
    return dict(PINNED, controller=e['NOVO_SOURCE_SHA'], formal=False, mode='synthetic_cpu',
                seconds=600, image=IMAGE)


def get(pair, key, limit=64000):
    result = pair[0].get_object(Bucket=pair[1], Key=key)
    check(0 < result['ContentLength'] <= limit)
    data = result['Body'].read()
    check(len(data) == result['ContentLength'])
    return data


def once(pair, key, data):
    pair[0].put_object(Bucket=pair[1], Key=key, Body=data, IfNoneMatch='*',
                       Metadata={'sha256':sha(data)})
    check(data == get(pair, key))


def grant(pair, key, write=False):
    params = dict(Bucket=pair[1], Key=key)
    if write:
        params['IfNoneMatch'] = '*'
    return pair[0].generate_presigned_url('put_object' if write else 'get_object',
                                         Params=params, ExpiresIn=7200)


def verify(record, plan, claim, logs):
    result = json.loads(record)
    check(result['plan'] == plan and result['lease'] == claim['lease'])
    report = result['result']
    ids = report['ids']
    check(report['outcome'] == 'PASS' and report['cuda'] == 0)
    check(len(set(ids)) == len(ids) == report['tests'] == plan['tests'] > 0)
    check(sha(encode(sorted(ids))) == plan['suite'] == report['suite'])
    check('D14_SAVED %s %d %d' % (sha(record), len(record), len(ids)) in logs)
    return report


def ready(api, stem):
    check(not api.quota_view().gpu_quota.is_pay_to_scale_enabled)
    check(not any(k.ref.startswith('mathewzhou/'+stem+'-') for k in api.kernels_list(mine=True, search=stem)))
    check(not any(d.ref.startswith('mathewzhou/'+stem+'-') for d in api.dataset_list(mine=True, search=stem)))
    for k in api.kernels_list(mine=True, sort_by='dateRun', page_size=30):
        if k.ref.startswith('mathewzhou/met23-'):
            check(api.kernels_status(k.ref).status.name in ('COMPLETE', 'ERROR', 'CANCELLED'))


def publish(api, src, out, base, bundle, plan, stem, pin):
    dataset = 'mathewzhou/'+stem+'-inputs'
    kernel = 'mathewzhou/'+stem+'-batch'
    result = base+'result.json'
    expires = int(time.time()) + 7200
    lease = encode(dict(plan=plan, expires=expires, get=grant(src, bundle),
                        put=grant(out, result, True), confirm=grant(out, result)))
    digest = sha(lease)
    once(out, base+'claim.json', encode(dict(plan=plan, lease=digest, expires=expires,
                                             run=os.environ['GITHUB_RUN_ID'])))
    with tempfile.TemporaryDirectory() as wd:
        root = Path(wd)
        data = root/'input'
        data.mkdir()
        (data/'lease.json').write_bytes(lease)
        (data/'dataset-metadata.json').write_bytes(encode(dict(id=dataset, isPrivate=True,
            title=stem.replace('-', ' ')+' inputs', licenses=[dict(name='other')])))
        cli('datasets','create','-p',str(data),'-q','-t')
        for _ in range(32):
            try:
                items = [d for d in api.dataset_list(mine=True, search=stem) if d.ref == dataset]
                if items:
                    break
            except Exception:
                pass
            time.sleep(5)
        else:
            raise RuntimeError('input pending')
        check(len(items) == 1 and items[0].is_private and items[0].current_version_number == 1)
        for _ in range(30):
            try:
                api.dataset_download_files(dataset, path=wd, force=True, quiet=True)
                with zipfile.ZipFile(next(root.glob('*.zip'))) as archive:
                    check(archive.namelist() == ['lease.json'] and archive.read('lease.json') == lease)
                break
            except Exception:
                time.sleep(5)
        else:
            raise RuntimeError('input readback')
        folder = root/'job'
        folder.mkdir()
        prefix = 'EXPECTED='+repr(digest)+'\nPLAN='+repr(plan)+'\n'
        script = prefix + '\n'.join(Path(__file__).with_name(f).read_text()
                                     for f in ('device.py','d14_worker.py'))
        (folder/'main.py').write_text(script)
        (folder/'kernel-metadata.json').write_bytes(encode(dict(id=kernel, is_private=True,
            title=stem.replace('-', ' ')+' batch', code_file='main.py', language='python',
            kernel_type='script', enable_gpu=False, enable_internet=True,
            dataset_sources=[dataset], competition_sources=[], kernel_sources=[])))
        check(not api.quota_view().gpu_quota.is_pay_to_scale_enabled)
        message = cli('kernels','push','-p',str(folder),'-t',str(plan['seconds']))
        check(re.search(r'version\s+1\b',message,re.I))
        print('D14_SUBMITTED',pin,1,int(items[0].id),digest,flush=True)


def run():
    plan = authorize(os.environ)
    mode = os.environ['MODE']
    pin = sha(encode(plan))
    stem = 'met23-d14-'+pin[:12]
    base = 'private-bench/met23-d14/'+pin+'/'
    src, out = connect(), connect(output=True)
    bundle = 'private-bench/bundles/'+plan['bundle']+'.tar'
    check(sha(get(src,bundle,16000000)) == plan['bundle'])
    print('D14_PLAN',pin,plan['bundle'],plan['tests'],flush=True)
    from kaggle import api
    if mode != 'collect':
        check(out[0].list_objects_v2(Bucket=out[1],Prefix=base,MaxKeys=1)['KeyCount'] == 0)
        ready(api,stem)
        if mode == 'validate':
            print('D14_VALIDATED',pin,flush=True)
            return
        publish(api,src,out,base,bundle,plan,stem,pin)
        return
    from kaggle.api.kaggle_api_extended import ApiGetKernelRequest
    claim = json.loads(get(out,base+'claim.json'))
    check(claim['plan'] == plan)
    kernel = 'mathewzhou/'+stem+'-batch'
    req = ApiGetKernelRequest()
    req.user_name, req.kernel_slug = kernel.split('/')
    with api.build_kaggle_client() as client:
        m = client.kernels.kernels_api_client.get_kernel(req).to_dict()['metadata']
    check(m['ref'] == kernel and m['isPrivate'] and m['currentVersionNumber'] == 1)
    check(not m.get('enableGpu') and m['dockerImage'].endswith('@sha256:'+IMAGE))
    state = api.kernels_status(kernel).status.name
    print('D14_STATE',int(m['id']),1,state,flush=True)
    check(state == 'COMPLETE')
    record = get(out,base+'result.json')
    report = verify(record,plan,claim,api.kernels_logs(kernel+'/1'))
    check(get(out,base+'result.json') == record)
    print('D14_VERIFIED',sha(record),len(record),report['tests'],plan['suite'],flush=True)
    print('D14_ACCEPTED',pin,sha(record),flush=True)


if __name__ == '__main__':
    try:
        run()
    except Exception as exc:
        print('D14_STOP',type(exc).__name__,
              [f.lineno for f in traceback.extract_tb(exc.__traceback__) if f.filename == __file__])
        raise RuntimeError('Private synthetic test stopped') from None
