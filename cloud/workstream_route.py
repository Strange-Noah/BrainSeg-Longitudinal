"""Trusted-main routing, evaluated before personal code or secrets."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
from cloud.resolve_workstream import resolve


def route(name, source, actor, ref, event, mode='', dataset='', kernel='', cpu=False):
    if ref != 'refs/heads/main':
        raise PermissionError('Credential-bearing dispatch must originate on main')
    registry = json.loads(Path('cloud/workstreams.json').read_text())
    if name in ('met23-p1-input19', 'met23-p1-read19'):
        if (cpu or event != 'workflow_dispatch' or mode != 'prepare' or source or dataset or kernel):
            raise PermissionError('D19 fixed private input publication only')
    if name == 'met23-p1-auto19':
        raise PermissionError('D19 scheduler retired by owner')
    if name == 'met23-p0-d14':
        if (cpu or event != 'workflow_dispatch' or mode not in ('validate', 'benchmark', 'collect')
                or source or dataset or kernel):
            raise PermissionError('Fixed synthetic CPU checks only')
    if name == 'met23-p0-d15':
        if (cpu or event != 'workflow_dispatch' or mode not in ('validate', 'benchmark', 'collect')
                or source or dataset or kernel):
            raise PermissionError('Bounded two-device pilot only')
    if name == 'met23-p1-table19':
        if (cpu or event != 'workflow_dispatch' or mode not in ('formal', 'collect')
                or source or dataset or kernel):
            raise PermissionError('D19 fixed CPU baselines only')
    if name == 'met23-p1-response19':
        if (cpu or event != 'workflow_dispatch' or mode not in ('prepare', 'collect')
                or source or dataset or kernel):
            raise PermissionError('D19 frozen CPU response crops only')
    if name == 'met23-p1-sphere19':
        if (cpu or event != 'workflow_dispatch' or mode not in ('prepare', 'collect')
                or source or dataset or kernel):
            raise PermissionError('D19 fixed inference only')
    if name == 'met23-p1-d18':
        if (cpu or event != 'workflow_dispatch' or mode not in ('formal', 'collect')
                or source or dataset or kernel):
            raise PermissionError('D18 fixed pair continuation only')
    if name == 'met23-p1-d17':
        if (cpu or event != 'workflow_dispatch' or mode not in ('formal', 'collect')
                or source or dataset or kernel):
            raise PermissionError('D17 fixed pair continuation only')
    if name == 'met23-p1-d16':
        if (cpu or event != 'workflow_dispatch' or mode != 'collect'
                or source or dataset or kernel):
            raise PermissionError('D16 independent readback only')
    if name == 'met23-p0-chain':
        if cpu or event != 'workflow_dispatch' or mode not in ('validate','benchmark') or source or dataset or kernel:
            raise PermissionError('Fixed P0 pair only')
        # Resolve both original roles independently, pin only the event wrapper separately.
        routes = [route('met23-p0-'+role,'',actor,ref,event,mode) for role in ('cpu','gpu')]
        base = '4498309318aa4a5b4c238185c66934132b4e8398'
        branch = 'origin/model/longitudinal-tracking'
        wrapper = 'b00d3d6ce496b5576ebd15d7a154536243ca3f56'
        if any(r['source_sha'] != base or r['approved_ref'] != branch or
               r['entrypoint'] != 'experiments.met23_p0.dispatch' for r in routes):
            raise PermissionError('P0 dispatcher drift')
        subprocess.run(['git','merge-base','--is-ancestor',wrapper,branch],check=True)
        return dict(enabled='true', source_sha=base, approved_ref=branch,
                    chain_sha=wrapper, entrypoint='experiments.met23_p0.chain')
    if name in ('met23-p0-summary','met23-p0-native'):
        modes = ('collect',) if name == 'met23-p0-summary' else ('validate','benchmark','collect')
        if cpu or event != 'workflow_dispatch' or mode not in modes or source or dataset or kernel:
            raise PermissionError('D06 only permits fixed private P0 inputs')
    if name == 'met23-p1-hgb':
        if cpu or event != 'workflow_dispatch' or mode not in ('formal','collect') or source or dataset or kernel:
            raise PermissionError('Formal private CPU HGB only')
    if name == 'met23-p1-verify':
        if cpu or event != 'workflow_dispatch' or mode != 'collect' or source or dataset or kernel:
            raise PermissionError('Fixed D11 read-only verification only')
    if name in ('met23-p1-f0','met23-p1-f0-eval'):
        if cpu or event != 'workflow_dispatch' or mode not in ('prepare','collect','recover') or source or dataset or kernel:
            raise PermissionError('Fixed D12 inference only')
    if name == 'met23-p1-index':
        if cpu or event != 'workflow_dispatch' or mode != 'prepare' or source or dataset or kernel:
            raise PermissionError('Only frozen TRAIN index preparation is allowed')
    if name in ('met23-p1-targets','met23-p1-resenc','met23-p1-long'):
        if cpu or event != 'workflow_dispatch' or mode not in ('formal','collect','recover') or source or dataset or kernel:
            raise PermissionError('Fixed formal neural roles only')
    record = registry[name]
    if event == 'schedule' and not record['auto_recover']:
        return {'enabled': 'false', 'reason': 'automatic recovery disabled'}
    if event not in ('schedule', 'workflow_dispatch'):
        raise PermissionError('Unsupported dispatch event')
    if actor != record['authorized_actor']:
        raise PermissionError('Unauthorized dispatch actor')
    if name in ('met23-p0-cpu','met23-p0-gpu'):
        if cpu or event!='workflow_dispatch' or mode not in ('validate','benchmark','collect'):
            raise PermissionError('Private benchmark bridge only')
    if cpu:
        if not re.fullmatch('[0-9a-f]{40}', source):
            raise PermissionError('Expected immutable source SHA')
        shared = subprocess.run(['git', 'merge-base', '--is-ancestor', source, 'origin/main'], check=False).returncode == 0
        if shared:
            return {'enabled': 'true', 'source_sha': source, 'approved_ref': 'origin/main'}
    elif mode == 'formal' and not record['formal_enabled']:
        raise PermissionError('Formal training disabled for archived campaign')
    elif mode == 'recover' and not record['auto_recover'] and name not in ('met23-p1-targets','met23-p1-resenc','met23-p1-long','met23-p1-f0','met23-p1-f0-eval'):
        return {'enabled': 'false', 'reason': 'automatic recovery disabled'}
    source = source or record['source_sha']
    record = resolve(name, source, actor)
    if name == 'met23-p1-f0-eval' and mode == 'collect':
        # Keep the original D12 producer and authorize only its fixed reader.
        if (source != '1bf7b33c86b986d585c5e334e058a379002665a1' or
                record['branch'] != 'model/longitudinal-tracking' or
                record['entrypoint'] != 'experiments.met23_p0.p1_f0_eval'):
            raise PermissionError('Unexpected D12 source')
        audit = 'f83d3b752703fcba27fdf07f09690db2fa58ee87'
        branch = 'origin/'+record['branch']
        subprocess.run(['git', 'merge-base', '--is-ancestor', source, audit], check=True)
        subprocess.run(['git', 'merge-base', '--is-ancestor', audit, branch], check=True)
        return dict(enabled='true', source_sha=audit, approved_ref=branch,
                    dataset='', kernel='', entrypoint=record['entrypoint'])
    if name == 'met23-p1-hgb' and mode == 'collect':
        # The original formal plan and claim stay bound to their submission controller.
        if (source != '66dbcf07c7bc09454ae7dc255f52d1542f13f6c9' or
                record['branch'] != 'model/longitudinal-tracking' or
                record['entrypoint'] != 'experiments.met23_p0.formal'):
            raise PermissionError('Unexpected D08 source')
        audit = 'ba8bbfe044f9fe087fc28d308e67a6de52dd0d49'
        branch = 'origin/'+record['branch']
        subprocess.run(['git', 'merge-base', '--is-ancestor', source, audit], check=True)
        subprocess.run(['git', 'merge-base', '--is-ancestor', audit, branch], check=True)
        return dict(enabled='true', source_sha=audit, approved_ref=branch,
                    dataset='', kernel='', entrypoint='experiments.met23_p0.audit_hgb')
    for field, value in (('dataset', dataset), ('kernel', kernel)):
        if value and value != record[field]:
            raise PermissionError('Unregistered resource name')
    return {'enabled': 'true', 'source_sha': source, 'approved_ref': 'origin/'+record['branch'], 'dataset': record['dataset'], 'kernel': record['kernel'], 'entrypoint': record['entrypoint']}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cpu', action='store_true')
    args = p.parse_args()
    result = route(os.environ.get('WORKSTREAM', 'unet25d'), os.environ.get('SOURCE_SHA', ''), os.environ['DISPATCH_ACTOR'], os.environ['DISPATCH_REF'], os.environ['DISPATCH_EVENT'], os.environ.get('MODE', ''), os.environ.get('DATASET', ''), os.environ.get('KERNEL', ''), args.cpu)
    with open(os.environ['GITHUB_OUTPUT'], 'a') as f:
        for key,value in result.items():
            f.write(f'{key}={value}\n')
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
