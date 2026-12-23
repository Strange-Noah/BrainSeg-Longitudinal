"""Offline. No provider client, environment credentials or grants."""
import unittest
from unittest.mock import patch
import types
with patch.dict('sys.modules',{'cloud.storage':types.SimpleNamespace(connect=None)}):
    from experiments.met23_p0.dispatch import retry_names,validate

class Retry(unittest.TestCase):
    def test_reconcile(self):
        plan=dict(attempt=2,predecessor_terminal='ERROR',prior_seconds=100)
        def names(sec=2600,pin='a'*64,**updates):
            return retry_names(plan|updates,'met23-p0-cpu',sec,pin)
        stem,ds,k=names()
        self.assertEqual(stem,'met23-p0-cpu-r2-aaaaaaaaaa')
        self.assertNotEqual(ds,k)
        self.assertNotEqual(names(pin='b'*64),names())
        self.assertNotEqual(names(attempt=3),names())
        for change in (dict(attempt=1),dict(attempt=5),dict(attempt=2.),dict(prior_seconds=True),
                       dict(prior_seconds=0),dict(sec=2601),dict(sec=210),dict(pin='x'*64),
                       dict(predecessor_terminal='RUNNING')):
            with self.assertRaises(ValueError):names(**change)
    def test_gate(self):
        for role in ('cpu','gpu'):
            base='mathewzhou/met23-p0-'+role
            e=dict(DATASET=base+'-inputs',KERNEL=base+'-bench',MODE='benchmark',GPU_SESSION_SECONDS='1000',
                   FORMAL_TRAINING_AUTHORIZED='false',FREE_RESOURCE_AUTHORIZED='true',APPROVED_GPU_BUDGET_SECONDS='1000')
            self.assertEqual(validate(e)[1],role=='gpu')
            for kw in (dict(MODE='formal'),dict(FORMAL_TRAINING_AUTHORIZED='true'),dict(KERNEL=base)):
                with self.assertRaises(ValueError):validate(e|kw)
            if role=='gpu':
                with self.assertRaises(ValueError):validate(e|dict(APPROVED_GPU_BUDGET_SECONDS='999'))
