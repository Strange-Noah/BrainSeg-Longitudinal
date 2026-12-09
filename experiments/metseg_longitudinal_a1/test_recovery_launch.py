import json
from pathlib import Path
import tempfile
import time
import unittest

from dispatch_prompt import dispatch
from runner import canonical, hash_file
from worker_launch import sanitized_failure


class RecoveryLaunch(unittest.TestCase):
    def test_previous_release_and_new_identity_are_required(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)
            plan=folder/'plan.json'
            metadata=folder/'kernel-metadata.json'
            entry=folder/'entry.ipynb'
            entry.write_text('{}')
            expires=int(time.time())+7200
            plan.write_bytes(canonical({'attempt':'recovery','execution_id':'p01-recovery','expires':expires,
                                        'campaign':'prompt-utilization','cap_seconds':3600}))
            metadata.write_bytes(canonical({'id':'owner/test','is_private':True,'enable_gpu':True,
                                            'code_file':entry.name}))
            lease=dict(authorized=True,authorized_wall_seconds=3600,device_seconds=7200,expires=expires,
                       notebook='owner/test',execution_id='p01-recovery',previous_execution_id='p01-old',
                       plan_sha256=hash_file(plan),metadata_sha256=hash_file(metadata),entry_sha256=hash_file(entry))
            rejected=lambda *args:self.fail('No provider call before old GPU release')
            with self.assertRaises(ValueError):
                dispatch(lease,folder,rejected,rejected)
            with self.assertRaises(ValueError):
                dispatch({**lease,'previous_gpu_released':True,'previous_execution_id':'p01-recovery'},
                         folder,rejected,rejected)
            events=[]
            dispatch({**lease,'previous_gpu_released':True},folder,lambda *a:events.append('claim'),
                     lambda *a:events.append('provider'))
            self.assertEqual(events,['claim','provider'])

    def test_stderr_redacted(self):
        raw='''Traceback (most recent call last):
  File "/tmp/medical-patient-id/tools/_metseg_worker_g7vf.py", line 5, in <module>
  File "/tmp/case/file.py", line 30, in main
ModuleNotFoundError: No module named 'patient_identifier' https://dummy.example/?access_token=my-secret
'''
        evidence=sanitized_failure(raw,1,'runtime-ready')
        self.assertEqual(evidence['last_stage'],'runtime-ready')
        self.assertEqual(evidence['exception'],'ModuleNotFoundError')
        self.assertEqual(evidence['stderr_categories'],['dependency_missing'])
        self.assertEqual(evidence['traceback'],['<worker>:5 in <module>','file.py:30 in main'])
        self.assertNotIn('patient',json.dumps(evidence))
        self.assertNotIn('secret',json.dumps(evidence))


if __name__=='__main__':
    unittest.main()
