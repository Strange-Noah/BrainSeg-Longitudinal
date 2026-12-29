"""No live accounts or durable writes. Run with the registered bridge dependencies."""
from . import auto19 as m
import random, unittest, json
from unittest.mock import Mock,patch
from types import SimpleNamespace
from datetime import timedelta

class Continuation(unittest.TestCase):
    def test_policy(self):
        e=dict(GITHUB_ACTOR='Strange-Noah',GITHUB_REF='refs/heads/main',GITHUB_EVENT_NAME='schedule',
          GITHUB_REPOSITORY='Strange-Noah/BrainSeg-Longitudinal',NOVO_REPOSITORY='Strange-Noah/BrainSeg-Longitudinal',
          NOVO_APPROVED_WORKSTREAM_REF='origin/model/longitudinal-tracking',NOVO_SOURCE_SHA=m.PREVIOUS,
          ENTRYPOINT='experiments.met23_p0.auto19',KERNEL='',DATASET='',MODE='recover',
          FORMAL_TRAINING_AUTHORIZED='false',FREE_RESOURCE_AUTHORIZED='false',APPROVED_GPU_BUDGET_SECONDS='0')
        policy=m.authorize(e)
        for k,v in dict(GITHUB_ACTOR='other',MODE='formal',KERNEL='x',DATASET='x',GITHUB_REF='refs/heads/test',
                        NOVO_SOURCE_SHA='x',FREE_RESOURCE_AUTHORIZED='true',GITHUB_EVENT_NAME='push').items():
            with self.assertRaises(ValueError):m.authorize(e|{k:v})
        a=e|dict(GITHUB_EVENT_NAME='workflow_dispatch',MODE='formal',FORMAL_TRAINING_AUTHORIZED='true',
                 FREE_RESOURCE_AUTHORIZED='true',APPROVED_GPU_BUDGET_SECONDS='8400',GPU_SESSION_SECONDS='8400')
        self.assertEqual(m.authorize(a),policy)
        with self.assertRaises(ValueError):m.authorize(a|dict(GPU_SESSION_SECONDS='8401'))
    def test_stable_jobs(self):
        for pin,role,expected in [(m.FIRST,'sphere19','4374bbe00d9700645c34282b78ca6b17a12131a9b31394dd05376000f50d4654'),
              (m.RESPONSE,'response19','0c8156d86ab17a6a17857783e2c1f69720e9431e5c052a38d397f230abc31231')]:
            code=m.source(dict(role=role),pin,m.FIXED[pin][-1])
            self.assertEqual(m.sha(code.encode()),expected)
    def test_no_overlap(self):
        rng=random.Random(20261223)
        for _ in range(400):
            found=set(rng.sample(sorted(m.UNIVERSE),rng.randrange(281)))
            while m.split(found):
                p=m.child(m.PREVIOUS,found,[])
                new=m.names(p)
                self.assertTrue(0<len(new)<=64 and not new&found)
                found.update(new)
            self.assertEqual(found,m.UNIVERSE)
        for v in [['S0-1','S0-1'],['S1-140'],['S2-0']]:
            with self.assertRaises(ValueError):m.split(v)
    def test_br(self):
        for fold in range(5):
            for cur in range(0,2001,250):
                plan=m.brplan('a'*40,'b'*64,fold,cur,['x','y'] if cur else None)
                self.assertEqual(len(m.names(plan)),9-cur//250)
                compile(m.source(plan,'a'*64,'b'*64),'main.py','exec')
        with self.assertRaises(ValueError):m.brplan('a'*40,'b'*64,0,1,None)
    def test_quota(self):
        api=Mock()
        for left,reserved,ok in [(20580,0,True),(20579,0,False),(30000,1,False)]:
            q=SimpleNamespace(is_pay_to_scale_enabled=False,time_used=timedelta(),time_reserved=timedelta(seconds=reserved),
                              total_time_allowed=timedelta(seconds=left))
            api.quota_view.return_value.gpu_quota=q
            self.assertEqual(m.quota(api,True),ok)
            q.is_pay_to_scale_enabled=True
            with self.assertRaises(ValueError):m.quota(api,False)
    def test_running_no_push(self):
        p=m.child('a'*40,m.s.NAMES,[])
        for active in ['RUNNING','QUEUED']:
            with patch.object(m,'ls',side_effect=[set(),{'plan','claim-1'}]),patch.object(m,'verify_plan'),\
                 patch.object(m,'inspect_job',return_value={'state':active}),patch.object(m,'live',return_value=None),\
                 patch.object(m,'publish') as publish:
                w=[]
                self.assertIsNone(m.check_or_launch(None,None,p,'x',True,w))
                self.assertEqual(len(w),1)
                publish.assert_not_called()
    def test_replay(self):
        def record(api,out,p,pin,armed,watch):
            if p['role']=='sphere19':
                todo=m.names(p)
                if pin==m.FIRST:todo.remove('S1-2')
                self.assertFalse(set(done)&todo)
                done.update(todo)
                return dict(records={k:{'sha':pin} for k in todo},digest=pin)
            if p['role']=='response19':
                return dict(records={k:{'sha':pin} for k in m.r.NAMES})
            k=p['fold']
            seq.append((k,p['cursor']))
            if p['cursor']==0:return dict(fold=k,cursor=250,scored=False,records={'BR-%d-250'%k:{'sha':pin}})
            return dict(fold=k,cursor=2000,scored=True,records={'scores-BR-'+str(k):{'sha':pin}})
        done=set()
        seq=[]
        with patch.object(m,'already',side_effect=lambda o,h,r:dict(role=r,arms=list(m.s.ARMS),indices=list(range(32)))),\
             patch.object(m,'check_or_launch',side_effect=record),patch.object(m,'seal') as sealed:
            m.cpu_line(None,None,'a'*40,True,[])
            m.gpu_line(None,None,'a'*40,True,[])
            self.assertEqual(len(done),280)
            self.assertEqual(seq,[(f,j) for f in range(5) for j in [0,250]])
            self.assertEqual(sealed.call_count,2)
