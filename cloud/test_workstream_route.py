"""CPU-only authorization checks; no provider SDK, credentials or GPU calls."""
import json
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from cloud.resolve_workstream import resolve
from cloud.workstream_route import route

SHA=json.loads(Path('cloud/workstreams.json').read_text())['unet25d']['source_sha']

class RoutingTests(unittest.TestCase):
    def setUp(self):
        # Exercise disabled policy independently from the currently approved run.
        self.policy=json.loads(Path('cloud/workstreams.json').read_text())
        self.policy['unet25d'].update(auto_recover=False,formal_enabled=False)
        self.registry_patch=patch('cloud.workstream_route.Path', return_value=SimpleNamespace(read_text=lambda:json.dumps(self.policy)))
        self.registry_patch.start();self.addCleanup(self.registry_patch.stop)

    def test_explicit_v2_authorization_preserves_exact_source(self):
        self.policy['unet25d'].update(auto_recover=True,formal_enabled=True)
        with patch('cloud.resolve_workstream.subprocess.run'):
            r=self.call(mode='formal')
            self.assertEqual(r['source_sha'],SHA)
            self.assertEqual(r['entrypoint'],'experiments.unet25d.cohort.v2.interactive_recovery')
            with self.assertRaises(PermissionError):self.call(mode='formal',source='f'*40)

    def call(self, **kw):
        args=dict(name='unet25d',source='',actor='Strange-Noah',ref='refs/heads/main',event='workflow_dispatch',mode='collect')
        args.update(kw)
        return route(**args)

    def test_d14_test_only(self):
        name = 'met23-p0-d14'
        with patch('cloud.resolve_workstream.subprocess.run'):
            for mode in ('validate', 'benchmark', 'collect'):
                r = self.call(name=name, mode=mode)
                self.assertEqual(r['entrypoint'], 'experiments.met23_p0.d14_test')
                self.assertEqual(r['source_sha'], self.policy[name]['source_sha'])
            self.assertFalse(self.policy[name]['formal_enabled'])
            self.assertFalse(self.policy[name]['auto_recover'])
            for override in (dict(mode='formal'), dict(mode='recover'), dict(mode='prepare'),
                             dict(cpu=True), dict(actor='other'), dict(source='1'*40),
                             dict(event='schedule'), dict(kernel='other'), dict(dataset='other'),
                             dict(ref='refs/heads/other')):
                with self.assertRaises(PermissionError):
                    self.call(name=name, **override)

    def test_d15_test_only(self):
        name = 'met23-p0-d15'
        with patch('cloud.resolve_workstream.subprocess.run'):
            for mode in ('validate', 'benchmark', 'collect'):
                r = self.call(name=name, mode=mode)
                self.assertEqual(r['entrypoint'], 'experiments.met23_p0.d15_test')
                self.assertEqual(r['source_sha'], self.policy[name]['source_sha'])
            self.assertFalse(self.policy[name]['formal_enabled'])
            self.assertFalse(self.policy[name]['auto_recover'])
            for override in (dict(mode='formal'), dict(mode='recover'), dict(mode='prepare'),
                             dict(cpu=True), dict(actor='other'), dict(source='1'*40),
                             dict(event='schedule'), dict(kernel='other'), dict(dataset='other'),
                             dict(ref='refs/heads/other')):
                with self.assertRaises(PermissionError):
                    self.call(name=name, **override)

    def test_d19_cpu(self):
        name = 'met23-p1-table19'
        with patch('cloud.resolve_workstream.subprocess.run'):
            for mode in ('formal', 'collect'):
                r = self.call(name=name, mode=mode)
                self.assertEqual(r['entrypoint'], 'experiments.met23_p0.d19_cpu')
                self.assertEqual(r['source_sha'], self.policy[name]['source_sha'])
            self.assertTrue(self.policy[name]['formal_enabled'])
            self.assertFalse(self.policy[name]['auto_recover'])
            for override in (dict(mode='validate'), dict(mode='benchmark'), dict(mode='recover'), dict(mode='prepare'),
                             dict(cpu=True), dict(actor='other'), dict(source='1'*40),
                             dict(event='schedule'), dict(kernel='other'), dict(dataset='other'),
                             dict(ref='refs/heads/other')):
                with self.assertRaises(PermissionError):
                    self.call(name=name, **override)

    def test_r19_response(self):
        name = 'met23-p1-response19'
        with patch('cloud.resolve_workstream.subprocess.run'):
            for mode in ('prepare', 'collect'):
                r = self.call(name=name, mode=mode)
                self.assertEqual(r['entrypoint'], 'experiments.met23_p0.r19_response')
                self.assertEqual(r['source_sha'], self.policy[name]['source_sha'])
            self.assertFalse(self.policy[name]['formal_enabled'])
            self.assertFalse(self.policy[name]['auto_recover'])
            for override in (dict(mode='validate'), dict(mode='benchmark'), dict(mode='recover'), dict(mode='formal'),
                             dict(cpu=True), dict(actor='other'), dict(source='1'*40),
                             dict(event='schedule'), dict(kernel='other'), dict(dataset='other'),
                             dict(ref='refs/heads/other')):
                with self.assertRaises(PermissionError):
                    self.call(name=name, **override)

    def test_s19_infer(self):
        name = 'met23-p1-sphere19'
        with patch('cloud.resolve_workstream.subprocess.run'):
            for mode in ('prepare', 'collect'):
                r = self.call(name=name, mode=mode)
                self.assertEqual(r['entrypoint'], 'experiments.met23_p0.s19_infer')
                self.assertEqual(r['source_sha'], self.policy[name]['source_sha'])
            self.assertFalse(self.policy[name]['formal_enabled'])
            self.assertFalse(self.policy[name]['auto_recover'])
            for override in (dict(mode='validate'), dict(mode='benchmark'), dict(mode='recover'), dict(mode='formal'),
                             dict(cpu=True), dict(actor='other'), dict(source='1'*40),
                             dict(event='schedule'), dict(kernel='other'), dict(dataset='other'),
                             dict(ref='refs/heads/other')):
                with self.assertRaises(PermissionError):
                    self.call(name=name, **override)

    def test_d18_formal_pair(self):
        name = 'met23-p1-d18'
        with patch('cloud.resolve_workstream.subprocess.run'):
            for mode in ('formal', 'collect'):
                r = self.call(name=name, mode=mode)
                self.assertEqual(r['entrypoint'], 'experiments.met23_p0.d18_continue')
                self.assertEqual(r['source_sha'], self.policy[name]['source_sha'])
            self.assertTrue(self.policy[name]['formal_enabled'])
            self.assertFalse(self.policy[name]['auto_recover'])
            for override in (dict(mode='validate'), dict(mode='benchmark'), dict(mode='recover'), dict(mode='prepare'),
                             dict(cpu=True), dict(actor='other'), dict(source='1'*40),
                             dict(event='schedule'), dict(kernel='other'), dict(dataset='other'),
                             dict(ref='refs/heads/other')):
                with self.assertRaises(PermissionError):
                    self.call(name=name, **override)

    def test_d17_formal_pair(self):
        name = 'met23-p1-d17'
        with patch('cloud.resolve_workstream.subprocess.run'):
            for mode in ('formal', 'collect'):
                r = self.call(name=name, mode=mode)
                self.assertEqual(r['entrypoint'], 'experiments.met23_p0.d17_continue')
                self.assertEqual(r['source_sha'], self.policy[name]['source_sha'])
            self.assertTrue(self.policy[name]['formal_enabled'])
            self.assertFalse(self.policy[name]['auto_recover'])
            for override in (dict(mode='validate'), dict(mode='benchmark'), dict(mode='recover'), dict(mode='prepare'),
                             dict(cpu=True), dict(actor='other'), dict(source='1'*40),
                             dict(event='schedule'), dict(kernel='other'), dict(dataset='other'),
                             dict(ref='refs/heads/other')):
                with self.assertRaises(PermissionError):
                    self.call(name=name, **override)

    def test_d16_collect_only(self):
        name = 'met23-p1-d16'
        with patch('cloud.resolve_workstream.subprocess.run'):
            r = self.call(name=name, mode='collect')
            self.assertEqual(r['entrypoint'], 'experiments.met23_p0.d16_readback')
            self.assertEqual(r['source_sha'], self.policy[name]['source_sha'])
            self.assertFalse(self.policy[name]['formal_enabled'])
            self.assertFalse(self.policy[name]['auto_recover'])
            for override in (dict(mode='formal'), dict(mode='validate'), dict(mode='benchmark'), dict(mode='recover'), dict(mode='prepare'),
                             dict(cpu=True), dict(actor='other'), dict(source='1'*40),
                             dict(event='schedule'), dict(kernel='other'), dict(dataset='other'),
                             dict(ref='refs/heads/other')):
                with self.assertRaises(PermissionError):
                    self.call(name=name, **override)

    def test_d06_route(self):
        with patch('cloud.resolve_workstream.subprocess.run'):
            for key,mode in [('summary','collect'),('native','validate'),('native','collect'),('native','benchmark')]:
                name='met23-p0-'+key
                result=self.call(name=name,mode=mode)
                self.assertEqual(result['entrypoint'],'experiments.met23_p0.'+key)
                self.assertEqual(result['source_sha'],self.policy[name]['source_sha'])
                for bad in [dict(actor='other'),dict(mode='formal'),dict(source='a'*40),
                            dict(cpu=True),dict(kernel='user/custom'),dict(dataset='another')]:
                    with self.assertRaises(PermissionError):
                        self.call(**(dict(name=name,mode=mode)|bad))
                with self.assertRaises(PermissionError):self.call(name=name,event='schedule')
            with self.assertRaises(PermissionError):
                self.call(name='met23-p0-summary',mode='benchmark')

    def test_scheduled_disabled_without_personal_code(self):
        with patch('cloud.workstream_route.resolve', side_effect=AssertionError('must not resolve model')):
            self.assertEqual(self.call(event='schedule', actor='scheduler')['enabled'],'false')

    def test_manual_recovery_disabled(self):
        self.assertEqual(self.call(mode='recover')['enabled'],'false')

    def test_formal_refuses_old_authorization(self):
        with self.assertRaises(PermissionError): self.call(mode='formal')

    def test_other_actor_refused(self):
        with self.assertRaises(PermissionError): self.call(actor='someone-else')

    def test_other_dispatch_ref_refused(self):
        with self.assertRaises(PermissionError): self.call(ref='refs/heads/model/unet25d-kaggle')

    def test_missing_resolver_source_refused(self):
        with self.assertRaises(PermissionError): resolve('unet25d','','Strange-Noah')

    def test_unknown_source_refused(self):
        with self.assertRaises(PermissionError): self.call(source='1'*40)

    def test_registry_ancestor_required(self):
        with patch('cloud.resolve_workstream.subprocess.run', side_effect=subprocess.CalledProcessError(1,'git')):
            with self.assertRaises(subprocess.CalledProcessError): self.call()

    def test_registered_manual_collect(self):
        with patch('cloud.resolve_workstream.subprocess.run') as check:
            r=self.call()
        self.assertEqual(r['source_sha'],SHA)
        self.assertEqual(r['approved_ref'],'origin/model/unet25d-kaggle')
        check.assert_called_once_with(['git','merge-base','--is-ancestor',SHA,'origin/model/unet25d-kaggle'],check=True)

    def test_arbitrary_resources_refused(self):
        with patch('cloud.resolve_workstream.subprocess.run'):
            for key in ('dataset','kernel'):
                with self.assertRaises(PermissionError): self.call(**{key:'other/resource'})

    def test_cpu_shared_ancestor(self):
        with patch('cloud.workstream_route.subprocess.run',return_value=subprocess.CompletedProcess([],0)):
            self.assertEqual(self.call(cpu=True,source='2'*40)['approved_ref'],'origin/main')

    def test_cpu_registered_alternative(self):
        def git(args,check=False):
            return subprocess.CompletedProcess(args,1 if args[-1]=='origin/main' else 0)
        with patch('subprocess.run',side_effect=git):
            self.assertEqual(self.call(cpu=True,source=SHA)['source_sha'],SHA)
            with self.assertRaises(PermissionError):self.call(cpu=True,source='1'*40)

    def test_cpu_invalid_sha_refused(self):
        with self.assertRaises(PermissionError):self.call(cpu=True,source='main')

    def test_read19_lease_only(self):
        args = ('met23-p1-read19','','Strange-Noah','refs/heads/main')
        for event, mode in [('schedule','prepare'),('workflow_dispatch','formal'),
                            ('workflow_dispatch','collect'),('workflow_dispatch','recover'),
                            ('workflow_dispatch','benchmark'),('workflow_dispatch','validate')]:
            with self.assertRaises(PermissionError):
                route(*args,event,mode)
        for kw in [dict(cpu=True),dict(dataset='other'),dict(kernel='other')]:
            with self.assertRaises(PermissionError):
                route(*args,'workflow_dispatch','prepare',**kw)
        for i in (1,2,3):
            bad = list(args)
            bad[i] = 'other'
            with self.assertRaises(PermissionError):
                route(*bad,'workflow_dispatch','prepare')
        with patch('cloud.resolve_workstream.subprocess.run'):
            r = route(*args,'workflow_dispatch','prepare')
            self.assertEqual(r['source_sha'],'8e8abcbc939c67ef1f4c703016d0c7f26a46d150')
            self.assertEqual(r['entrypoint'],'experiments.met23_p0.read19')
            self.assertEqual((r['dataset'],r['kernel']),('',''))

    def test_input19_scope(self):
        args = ('met23-p1-input19','','Strange-Noah','refs/heads/main')
        for event, mode in [('schedule','prepare'),('workflow_dispatch','formal'),
                            ('workflow_dispatch','collect'),('workflow_dispatch','recover')]:
            with self.assertRaises(PermissionError):
                route(*args,event,mode)
        with patch('cloud.resolve_workstream.subprocess.run'):
            r = route(*args,'workflow_dispatch','prepare')
            self.assertEqual(r['entrypoint'],'experiments.met23_p0.input19')
            self.assertEqual((r['dataset'],r['kernel']),('',''))

    def test_auto19(self):
        for event in ('schedule','workflow_dispatch'):
            for mode in ('recover','formal','validate'):
                with self.assertRaises(PermissionError):
                    route('met23-p1-auto19','','Strange-Noah','refs/heads/main',event,mode)

    def test_workflow_order_and_secret_boundary(self):
        import yaml
        w=yaml.safe_load(Path('.github/workflows/kaggle-benchmark.yml').read_text())
        steps=w['jobs']['orchestrate']['steps']
        route_index=next(i for i,s in enumerate(steps) if s.get('id')=='route')
        checkout_index=next(i for i,s in enumerate(steps) if s.get('name')=='Check out exact approved workstream')
        self.assertLess(route_index,checkout_index)
        for step in steps[:-1]: self.assertNotIn('secrets.',json.dumps(step))
        self.assertIn("steps.route.outputs.enabled == 'true'",steps[-1]['if'])
        self.assertIn('steps.route.outputs.source_sha',steps[-1]['env']['NOVO_SOURCE_SHA'])
        self.assertEqual(w['permissions'],{'contents':'read'})
        cpu=yaml.safe_load(Path('.github/workflows/project-execute.yml').read_text())['jobs']['execute']['steps']
        self.assertEqual(cpu[0]['with']['ref'],'main')
        auth=next(i for i,s in enumerate(cpu) if s.get('id')=='route')
        approved=next(i for i,s in enumerate(cpu) if s.get('name')=='Check out authorized immutable source')
        self.assertLess(auth,approved)
        for step in cpu[:-1]:self.assertNotIn('secrets.',json.dumps(step))

if __name__=='__main__':unittest.main()
