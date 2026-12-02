"""Scoped private Kaggle bridge, activated only by verified propagation freeze."""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import time

from kaggle.api.kaggle_api_extended import KaggleApi

from cloud.storage import connect
from experiments.lesionlocator_benchmark.baseline import save_once
from experiments.lesionlocator_benchmark.orchestrate import cli, has, publish_input
from .decision_collect import aggregate
from .decision_input import PSTAR_SOURCE, assemble, propagation
from .provenance_report import report
from .reference import CONFIG_SHA, read_private
from .resume import read_optional, root


def push(folder, source, dataset, kernel, digest, seconds):
    directory = folder/"gpu"
    directory.mkdir()
    original = Path(__file__).with_name("decision_bootstrap.py").read_text()
    (directory/"main.py").write_text(f"SOURCE_SHA={source!r}\nEXPECTED_PACKAGE={digest!r}\nMODE='gpu'\n"+original)
    (directory/"kernel-metadata.json").write_text(json.dumps({
        "id":kernel,"title":kernel.split("/")[1].replace("-"," "),"code_file":"main.py","language":"python",
        "kernel_type":"script","is_private":True,"enable_gpu":True,"enable_internet":True,
        "dataset_sources":[dataset],"competition_sources":[],"kernel_sources":[]}))
    result = cli("kernels","push","-p",str(directory),"-t",str(seconds),"--accelerator","NvidiaTeslaT4")
    if "version" not in result.stdout.lower():
        raise RuntimeError("Unverified Kaggle acknowledgement; retain the pending submission record")
    print(json.dumps({"event":"submitted","kernel":kernel,"session_limit_seconds":seconds}),flush=True)


def quota_value(api):
    quota = api.quota_view()
    q = quota.gpu_quota
    return {"refresh":str(quota.quota_refresh_time),"used":q.time_used.total_seconds(),
            "reserved":q.time_reserved.total_seconds(),"total":q.total_time_allowed.total_seconds(),
            "paid_enabled":q.is_pay_to_scale_enabled}


def activate(client,bucket,campaign,api,source):
    quota = quota_value(api)
    if quota["paid_enabled"]:
        raise PermissionError("Free-only accelerator policy")
    available = int(quota["total"]-quota["used"]-quota["reserved"])
    if available <= 0:
        raise PermissionError("No authorized free quota in the current provider period")
    save_once(client,bucket,f"{campaign}/authorization.json",
              {**quota,"source_sha":source,"config_sha256":CONFIG_SHA,"max_budget_seconds":available})
    print(json.dumps({"event":"free_inference_allowance_registered", "available_provider_seconds":available}),flush=True)


def prior_sessions(client,bucket,campaign, api):
    results = []
    for page in client.get_paginator("list_objects_v2").paginate(Bucket=bucket,Prefix=campaign+"/submission-"):
        for item in page.get("Contents",()):
            record, _ = read_private(client,bucket,item["Key"])
            status = api.kernels_status(record["kernel"]).status.name
            results.append((record,status))
            print(json.dumps({"event":"provider_status","kernel":record["kernel"],"status":status}),flush=True)
    return results


def main():
    source, mode = os.environ["NOVO_SOURCE_SHA"], os.environ["MODE"]
    if mode not in {"benchmark","recover","collect"}:
        raise PermissionError("Only authorized inference, recovery and collection are supported")
    canonical, input_bucket = connect()
    writer, bucket = connect(output=True)
    if (input_bucket,bucket) != ("novo-nordisk-pbl","novo-nordisk-pbl-outputs"):
        raise ValueError("Expected existing private project buckets")
    limited = root(source)+"/E3"
    if has(writer,bucket,f"{limited}/campaign-terminal.json"):
        return
    api = KaggleApi()
    api.authenticate()
    authorization_source = "8675d4587e5bebdf6b07c46e5f3836233b1d77d3"
    auth = f"{root(authorization_source)}/E3/authorization.json"
    if mode=="benchmark":
        if os.environ.get("FREE_RESOURCE_AUTHORIZED") != "true":
            raise PermissionError("Explicit free GPU inference approval required")
        if not has(writer,bucket,auth):
            raise PermissionError("The already approved provider-budget receipt must be preserved")
    if not has(writer,bucket,auth):
        return
    authorization, _ = read_private(writer,bucket,auth)
    if (authorization["source_sha"],authorization["config_sha256"]) != (authorization_source,CONFIG_SHA):
        raise ValueError("Budget authorization does not match this immutable source")
    if not has(writer,bucket,f"{root(PSTAR_SOURCE)}/E2/PROPAGATION_FREEZE.json"):
        print(json.dumps({"event":"await_verified_propagation_freeze"}))
        return
    freeze, freeze_sha = propagation(writer,bucket)
    previous_namespace = root(authorization_source)+"/E3/"
    if any("/submission-" in obj["Key"] for page in writer.get_paginator("list_objects_v2").paginate(
            Bucket=bucket,Prefix=previous_namespace) for obj in page.get("Contents",())):
        raise ValueError("The former controlled source already submitted a GPU job")
    campaign = f"{limited}/{freeze_sha}"
    sessions = prior_sessions(writer,bucket,campaign,api)
    output = None
    if has(writer,bucket,campaign+"/DIAGNOSTIC_SUBSET_FREEZE.json"):
        saved = read_optional(writer,bucket,campaign+"/complete.json")
        output = saved[0] if saved is not None else aggregate(writer,bucket,campaign,source,freeze_sha)
    active = [(job,status) for job,status in sessions if status not in {"COMPLETE","ERROR","CANCEL_ACKNOWLEDGED"}]
    if output is not None:
        if active:
            return
        quota = quota_value(api)
        report(writer,bucket,campaign,freeze,output,authorization,quota,sessions)
        save_once(writer,bucket,limited+"/campaign-terminal.json",
                  {"complete":True,"source_sha":source,"freeze_sha256":freeze_sha,"terminal_kernels":len(sessions)})
        return
    if active or mode == "collect":
        return
    for record,status in sessions:
        if status=="ERROR" or (status=="CANCEL_ACKNOWLEDGED" and time.time() < record["expires"]-240
                               and time.time() < record["submitted_at"] + record["session_seconds"] - 120):
            print(json.dumps({"event":"technical_failure_preserve_outputs","status":status}),flush=True)
            return
    q = quota_value(api)
    if q["paid_enabled"] or q["refresh"] != authorization["refresh"]:
        print(json.dumps({"event":"authorized_free_quota_window_ended"}),flush=True)
        return
    current = min(q["total"]-q["used"]-q["reserved"],
                  authorization["max_budget_seconds"]-max(0, q["used"]-authorization["used"]))
    seconds = min(43200, int(os.environ["GPU_SESSION_SECONDS"]), int(current//2)-300)
    if seconds < 1200:
        print(json.dumps({"event":"free_quota_insufficient","provider_seconds_remaining":current}),flush=True)
        return
    dataset, base = os.environ["DATASET"], os.environ["KERNEL"]
    if not dataset.endswith("-decision-input") or not base.endswith("-decision"):
        raise PermissionError("Expected isolated decision-study resource names")
    run = os.environ["GITHUB_RUN_ID"]
    permit = campaign+f"/submission-{run}.json"
    if has(writer,bucket,permit):
        return
    with tempfile.TemporaryDirectory(prefix="ll-decision-dispatch-") as directory:
        work = Path(directory)
        package = assemble(work,canonical,input_bucket,writer,bucket,campaign,source,freeze,freeze_sha,seconds)
        if not package["formal"]:
            raise ValueError("Formal archives exist without a complete independent collection")
        digest = publish_input(work,package,api,dataset)
        kernel = base+"-"+run
        save_once(writer,bucket,permit,{"kernel":kernel,"package_sha256":digest,"expires":package["expires"],
                                      "session_seconds":seconds,"submitted_at":time.time()})
        push(work,source,dataset,kernel,digest,seconds)


if __name__ == "__main__":
    main()
