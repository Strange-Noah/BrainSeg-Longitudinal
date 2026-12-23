"""D07 private P0. One create per role across re-entry and pin changes."""
import hashlib
import json
import math
import os
import re
import tarfile
import time
import io
from .chain import check, sha, ARMS
from .inputs import grants
from .summary import PIN

BASE = "private-bench/met23-p0-d07/"
OLD_GPU = "a3999f6eb5bb5e445eea50d0fa366442c5e181c49c2ccec7cdcf22b9395b71e0"
CFG = "8b769084635fd4b6f1899546d1395cf1dec6d30c25080a02988e0f0fe1fb5e6d"
IMAGE = {"cpu":"7de5e1496c568335455c8bb1f86f5c36f0591e87e92e9aa9f0eefcd07f227c66",
         "gpu":"fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf"}


def authorize(e):
    check(e["GITHUB_REPOSITORY"]=="Strange-Noah/BrainSeg-Longitudinal" and
          e["GITHUB_REF"]=="refs/heads/main" and e["GITHUB_EVENT_NAME"]=="workflow_dispatch"
          and e["GITHUB_ACTOR"]=="Strange-Noah" and e["FORMAL_TRAINING_AUTHORIZED"]=="false")
    check(e["MODE"] in ("validate","benchmark","collect"))
    if e["MODE"]=="benchmark":
        check(e["FREE_RESOURCE_AUTHORIZED"]=="true" and
              int(e["APPROVED_GPU_BUDGET_SECONDS"])==int(e["GPU_SESSION_SECONDS"])==2700)


def read(pair,key,limit):
    c,b=pair
    r=c.get_object(Bucket=b,Key=key)
    check(0<r["ContentLength"]<=limit)
    return r["Body"].read()


def plan(source,pin,role,controller):
    check(re.fullmatch("[0-9a-f]{64}",pin))
    slug="met23-p0-"+role
    raw=read(source,"private-bench/"+slug+"/"+pin+"/plan.json",8192)
    d=json.loads(raw)
    check(sha(raw)==pin and d["role"]==slug and d["p0_only"] is True and d["controller"]==controller
          and d["seconds"]==2700 and type(d["seconds"]) is int and d["attempt"]==4 and
          d["prior_seconds"]=={"gpu":2400,"cpu":4200}[role] and d["config"]==CFG and
          d["input"]=="native" and re.fullmatch("[0-9a-f]{40}",d["source"]) and
          re.fullmatch("[0-9a-f]{64}",d["bundle"]))
    body=read(source,"private-bench/bundles/"+d["bundle"]+".tar",32*1024*1024)
    check(sha(body)==d["bundle"])
    with tarfile.open(fileobj=io.BytesIO(body),mode="r:") as tar:
        files={}
        for m in tar:
            check(m.isfile() and not m.name.startswith("/") and ".." not in m.name.split("/")
                  and m.name not in files and m.size<16*1024*1024)
            files[m.name]=tar.extractfile(m).read()
        spec=json.loads(files.pop("runtime.json"))
    check(spec["files"]=={k:sha(v) for k,v in files.items()} and spec["source"]==d["source"]
          and spec["phase"]=="P0" and spec["task"]=="MET-20261223-001" and spec["role"]==role
          and spec["input"]=="native" and spec["image"]=="sha256:"+IMAGE[role]
          and spec["files"]["common/config.json"]==CFG and "run_p0.py" in files)
    return d


def check_result(body,role,source):
    data={}
    with tarfile.open(fileobj=io.BytesIO(body),mode="r:") as tar:
        for m in tar:
            if m.isdir() and m.name=="result":
                continue
            check(m.isfile() and re.fullmatch(r"result/[A-Za-z0-9_.-]+",m.name) and
                  m.name[7:] not in data and m.size<900_000_000)
            data[m.name[7:]]=tar.extractfile(m).read()
    check(json.loads(data.pop("hash.json"))=={k:sha(v) for k,v in data.items()})
    env=json.loads(data["environment.json"])
    check(env["source"]==source and env["synthetic"] is False and env["code"]["common/config.json"]==CFG
          and env["image"]=="sha256:"+IMAGE[role] and (env["device"]=="CPU")==(role=="cpu"))
    report=json.loads(data["native.json"])
    check(report["identity"] is True and report["geometry"] is True and
          report["weights"]=={"HRNet":True,"ResEncM":True,"Long":True})
    if role=="cpu":
        check(report["common"]==8 and report["A"]==8 and report["B"]==8 and
              report["warm_passes"]==3 and report["replay"]==[2248,8139,12207])
        for name in ("decode","match","crop_hr","crop_3d","preprocess","load"):
            values=report["timings"][name]
            check(len(values)==4 and all(type(x) in (float,int) and 0<x<86400 for x in values))
            print("MET23_NATIVE_CPU",name,*values,flush=True)
    else:
        check(report["encoder_unchanged"] is True and report["recovery"] is True)
        cov=json.loads(data["coverage.json"])
        check(cov["synthetic"] is False and cov["complete"] is True and cov["verified_arms"]==ARMS and not cov["missing"])
        rows=[json.loads(line) for line in data["gpu.jsonl"].splitlines()]
        for arm in ARMS:
            for train in (False,True):
                rr=[r for r in rows if r["arm"]==arm and r.get("train") is train and "step" in r][-35:]
                check([r["step"] for r in rr]==list(range(35)))
                check(all(r["warmup"]==(i<5) and (i<5 or (r["valid"] is True and
                      0<r["seconds"]<2700 and r["peak_bytes"]>0 and r["mb"]==rr[-1]["mb"]
                      and r["checkpoint"]==rr[-1]["checkpoint"])) for i,r in enumerate(rr)))
                check(rr[-1]["stats"]["n"]==30 and rr[-1]["failed"]==0)
                print("MET23_NATIVE_GPU",arm,train,sum(r["seconds"] for r in rr[5:]),flush=True)


def quota(api):
    q=api.quota_view().gpu_quota
    check(not q.is_pay_to_scale_enabled and
          (q.total_time_allowed-q.time_used-q.time_reserved).total_seconds()>=9*3600+2700)


def main():
    e=os.environ
    authorize(e)
    from . import dispatch
    from cloud.storage import connect
    from kaggle.api.kaggle_api_extended import KaggleApi, ApiGetKernelRequest
    api=KaggleApi()
    api.authenticate()
    src=connect()
    out=connect(output=True)
    deadline=time.monotonic()+5100
    def meta(slug):
        req=ApiGetKernelRequest()
        req.user_name,req.kernel_slug=slug.split("/")
        with api.build_kaggle_client() as k:
            d=k.kernels.kernels_api_client.get_kernel(req).to_dict()["metadata"]
        check(d["ref"]==slug and d["currentVersionNumber"]==1 and d["isPrivate"] is True)
        return d
    def status(slug):
        return api.kernels_status(slug).status.name.upper()
    for role,pin,uid,state in [("cpu",PIN,154434347,"COMPLETE"),("gpu",OLD_GPU,154434769,"ERROR")]:
        slug="mathewzhou/met23-p0-"+role+"-r2-"+pin[:10]+"-bench"
        check(meta(slug)["id"]==uid and status(slug)==state)
    old="66ae40f6de1aff8f0da7176afd990b4b3c8194917038efb9a355a09e3842dd27"
    prev="private-bench/met23-p0-d06/"
    check(json.loads(read(out,prev+"cpu/claim.json",2048))["plan"]==old)
    oldslug="mathewzhou/met23-p0-cpu-d06-"+old[:10]+"-bench"
    check(meta(oldslug)["id"]==154449154 and status(oldslug)=="ERROR")
    try:read(out,prev+"gpu/claim.json",2048)
    except out[0].exceptions.NoSuchKey:pass
    else:raise RuntimeError("reconcile previous GPU first")
    pins={r:e["MET23_D07_"+r.upper()+"_SHA256"] for r in ("cpu","gpu")}
    plans={r:plan(src,pins[r],r,e["NOVO_SOURCE_SHA"]) for r in pins}
    check(plans["cpu"]["source"]==plans["gpu"]["source"])
    if e["MODE"]=="validate":
        quota(api)
        for r in pins:
            print("MET23_NATIVE_READY",r,len(grants(*src,r)))
        return
    for role,pin in pins.items():
        if time.monotonic()>deadline:
            raise TimeoutError()
        d=plans[role]
        slug="mathewzhou/met23-p0-"+role+"-d07-"+pin[:10]+"-bench"
        key=BASE+role+"/claim.json"
        try:
            claim=json.loads(read(out,key,2048))
        except out[0].exceptions.NoSuchKey:
            check(e["MODE"]=="benchmark")
            quota(api)
            inputs=grants(*src,role)
            quota(api)
            check(time.monotonic()+450<deadline)
            dispatch.publish(e,api,src,out,role,pin,d,inputs)
            claim=json.loads(read(out,key,2048))
        check(claim["plan"]==pin)
        previous=None
        while time.monotonic()<deadline:
            state=status(slug)
            if state!=previous:
                print("MET23_EVENT",role,state,flush=True)
                previous=state
            if state=="ERROR":
                check(meta(slug)["dockerImage"].endswith("@sha256:"+IMAGE[role]))
                logs=api.kernels_logs(slug+"/1")
                for v in re.findall(r"MET23_NATIVE (?:detail [a-zA-Z_-]{1,20}|location [0-9.]{5,12})",logs):
                    print(v,flush=True)
            if state=="COMPLETE":
                break
            check(state in ("QUEUED","RUNNING","PENDING"))
            time.sleep(15)
        else:
            raise TimeoutError()
        ident=meta(slug)
        check(ident["dockerImage"].endswith("@sha256:"+IMAGE[role]))
        logs=api.kernels_logs(slug+"/1")
        key="private-bench/met23-p0-"+role+"/"+pin+"/result.tar"
        proof=json.loads(read(out,key+".receipt",2048))
        check(proof["plan"]==pin and "MET23_PHASE child_recover" in logs and
              "P0 output "+proof["sha256"] in logs)
        body=read(out,key,1_500_000_000)
        check(sha(body)==proof["sha256"] and meta(slug)["id"]==ident["id"])
        print("MET23_VERIFIED_BYTES",role,proof["sha256"],flush=True)
        check_result(body,role,d["source"])
        from .restore import inspect
        metrics,_=inspect(body,proof,pin,d["source"],"sha256:"+IMAGE[role],role)
        if role=="gpu":check("MET23_REMOTE "+proof["sha256"] in logs)
        # Numeric summaries only, omit unknown keys and identifiers.
        def numeric(v):
            if isinstance(v,dict):return all(numeric(t) for t in v.values())
            if isinstance(v,list):return all(numeric(t) for t in v)
            return type(v) in (float,int)
        check(numeric(metrics))
        print("MET23_METRICS",role,json.dumps(metrics,allow_nan=False),flush=True)
        del body
        print("MET23_GATE",role,"passed",flush=True)


if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        raise RuntimeError("P0 native gate stopped: "+type(exc).__name__) from None
