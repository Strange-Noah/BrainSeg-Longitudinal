"""Offline tests only. Run with python -m unittest experiments.met23_p0.test_d06."""
import datetime as dt
import io
import json
import tarfile
import unittest
from unittest.mock import Mock
from pathlib import Path
from .summary import OPS, project
from .device import single
from .inputs import selected
from .native import authorize, quota, check_result, CFG, IMAGE, plan, sha


def pack(d):
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode="w") as t:
        for k,v in d.items():
            m=tarfile.TarInfo(k)
            m.size=len(v)
            t.addfile(m,io.BytesIO(v))
    return buf.getvalue()


class Native(unittest.TestCase):
    def test_gate(self):
        e=dict(GITHUB_REPOSITORY="Strange-Noah/BrainSeg-Longitudinal",GITHUB_REF="refs/heads/main",
               GITHUB_EVENT_NAME="workflow_dispatch",GITHUB_ACTOR="Strange-Noah",FORMAL_TRAINING_AUTHORIZED="false",
               MODE="benchmark",FREE_RESOURCE_AUTHORIZED="true",APPROVED_GPU_BUDGET_SECONDS="2700",GPU_SESSION_SECONDS="2700")
        authorize(e)
        for k in e:
            with self.assertRaises(ValueError):
                authorize(dict(e,**{k:'off'}))

    def test_free(self):
        api=Mock()
        q=api.quota_view.return_value.gpu_quota
        q.is_pay_to_scale_enabled=False
        q.total_time_allowed=dt.timedelta(seconds=35100)
        q.time_used=q.time_reserved=dt.timedelta(0)
        quota(api)
        q.time_reserved=dt.timedelta(seconds=1)
        with self.assertRaises(ValueError):quota(api)
        q.time_reserved=dt.timedelta(0)
        q.is_pay_to_scale_enabled=True
        with self.assertRaises(ValueError):quota(api)

    def test_reject_plan(self):
        with self.assertRaises(ValueError):plan(None,"../x","cpu","y")
        with self.assertRaises(ValueError):check_result(pack({"../x":b"no"}),"cpu","x")

    def test_native(self):
        env=dict(source="x",synthetic=False,code={"common/config.json":CFG},image="sha256:"+IMAGE["cpu"],device="CPU")
        r=dict(identity=True,geometry=True,weights=dict(HRNet=True,ResEncM=True,Long=True),common=8,A=8,B=8,
               warm_passes=3,replay=[2248,8139,12207],timings={k:[1,1,1,1] for k in ("decode","match","crop_hr","crop_3d","preprocess","load")})
        def run():
            d={"environment.json":json.dumps(env).encode(),"native.json":json.dumps(r).encode()}
            d["hash.json"]=json.dumps({k:sha(v) for k,v in d.items()}).encode()
            check_result(pack({"result/"+k:v for k,v in d.items()}),"cpu","x")
        run()
        for k in ["identity","geometry","warm_passes","B","replay"]:
            old=r[k]
            r[k]=False
            with self.assertRaises(ValueError):run()
            r[k]=old
        env["synthetic"]=True
        with self.assertRaises(ValueError):run()

    def test_worker(self):
        root=Path(__file__).parent
        compile("EXPECTED='a'\n"+(root/"device.py").read_text()+"\n"+(root/"worker.py").read_text(),"kernel","exec")

    def test_child(self):
        key="CUDA_VISIBLE_DEVICES"
        env={key:"4,2"}
        self.assertEqual(single(env,2,True)[key],"4")
        self.assertEqual(env[key],"4,2")
        self.assertEqual(single({},1,True)[key],"0")
        self.assertEqual(single({key:"GPU-deadbeef"},1,True)[key],"GPU-deadbeef")
        self.assertEqual(single({},0,False),{})

    def test_deny(self):
        for mask,n,gpu in [("",0,True),("2",2,True),("2,2",2,True),("0",1,False),
                           ("2,1,0",3,True),("-1",1,True),("1",1,1)]:
            with self.assertRaises(ValueError):
                single({"CUDA_VISIBLE_DEVICES":mask},n,gpu)


class Inputs(unittest.TestCase):
    def setUp(self):
        self.sel={r:[r+str(i) for i in range(8)] for r in ('A','B','common')}
        self.vis=[dict(exam_id=k,segmentation=k+'.nii.gz',modalities={m:k+m+'.nii.gz' for m in ('t1n','t1c','t2','t2f')}) for ids in self.sel.values() for k in ids]

    def test_minimal(self):
        self.assertEqual(len(dict(selected(self.sel,self.vis,"gpu"))),80)
        self.assertEqual(len(dict(selected(self.sel,self.vis,"cpu"))),120)

    def test_scope(self):
        for bad in ('../x.nii.gz','/x.nii.gz','x.txt'):
            self.vis[0]["segmentation"]=bad
            with self.assertRaises(ValueError):
                list(selected(self.sel,self.vis,'cpu'))
        self.sel['A']=self.sel['B']
        with self.assertRaises(ValueError):
            list(selected(self.sel,self.vis,'cpu'))


class TestProjection(unittest.TestCase):
    def setUp(self):
        self.data={k:dict(cold=1,hot=dict(n=3,p50=1,p95=2,seconds=3,rate=1)) for k in OPS}
        self.data.update(rss_MiB=54,secret="not-exported")

    def test_allowlist(self):
        self.assertNotIn("not-exported",str(project(self.data)))

    def test_invalid(self):
        for field,bad in (("n",2),("p50",float("nan")),("seconds",0),("rate",True)):
            self.setUp()
            self.data["match"]["hot"][field]=bad
            with self.assertRaises(ValueError):
                project(self.data)
