"""Read back completed Kaggle E3 masks, telemetry and verified denominator records."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tarfile
import tempfile

import numpy as np

from cloud.storage import verify
from experiments.lesionlocator_benchmark.baseline import save_once
from experiments.lesionlocator_benchmark.final_report import union
from experiments.lesionlocator_benchmark.orchestrate import has
from .propagation_summary import boot
from .reference import CONFIG, CONFIG_SHA, read_private
from .resume import inventory, root


def collect_archive(client, bucket, key):
    with client.get_object(Bucket=bucket,Key=key+".receipt.json")["Body"] as body:
        manifest = json.load(body)
    with tempfile.TemporaryFile() as blob:
        verify(client,bucket,key,manifest["sha256"],blob)
        if blob.tell() != manifest["bytes"]:
            raise ValueError("Archive length differs from receipt")
        blob.seek(0)
        with tarfile.open(fileobj=blob, mode="r:gz") as bundle:
            result = json.load(bundle.extractfile("report.json"))
    return result, manifest


def recover(client,bucket,campaign,source,index,freeze_sha,subset_sha):
    marker = f"{campaign}/verified/patient-{index:02}.json"
    key = f"{campaign}/formal/unit-{index:02}.tar.gz"
    if not has(client,bucket,key+".receipt.json"):
        return None
    _, inv = inventory(client,bucket,"validation",index)
    if has(client,bucket,marker):
        saved, _ = read_private(client,bucket,marker)
        record = saved["report"]
    else:
        record, receipt = collect_archive(client,bucket,key)
        save_once(client,bucket,marker,{"report": record,"archive":receipt})
    checks = (record["source_sha"],record["config_sha256"],record["freeze_sha256"],
              record["index"],record["lineage"]["inventory"],record["lineage"]["subset"])
    if checks != (source,CONFIG_SHA,freeze_sha,index,inv,subset_sha):
        raise ValueError("Formal archive provenance or diagnostic subset identity")
    return record


def result_set(patients):
    formal = defaultdict(list)
    proxy = defaultdict(list)
    counts = Counter()
    for p in patients:
        for arm in range(3):
            formal[f"U{arm}"].append([r["arms"][arm] for r in p["pairs"]])
        for name in ("strict","extended_only"):
            values = [list(r["arms"][i]["dice"] for i in range(3)) for pair in p["pairs"] for r in pair["proxy"][name]]
            if values:
                proxy[name].append(values)
        counts.update(r[f"status"] for pair in p["pairs"] for item in pair["instance_status"] for r in item["arms"])
    references = {}
    for tag, values in proxy.items():
        means = np.asarray([np.mean(patient,axis=0) for patient in values])
        references[tag] = {"patients":len(values),"references":sum(map(len,values)),
                           "patient_macro":means.mean(axis=0).tolist(),
                           "deltas": {arm:boot((means[:,b]-means[:,a]).tolist())
                                      for arm,a,b in (("geometry",0,1),("unet",1,2),("total",0,2))}}
    return {"patients":len(patients),"exams":sum(p["exams"] for p in patients),
            "pairs":sum(len(p["pairs"]) for p in patients),"formal_union":{k:union(v) for k,v in formal.items()},
            "references":references,"instance_condition_status":counts}


def aggregate(client,bucket,campaign,source,freeze_sha):
    diag, subset_sha = read_private(client,bucket,f"{campaign}/DIAGNOSTIC_SUBSET_FREEZE.json")
    smoke_key = f"{campaign}/smoke.tar.gz"
    if not has(client,bucket,smoke_key+".receipt.json"):
        return None
    smoke_marker=f"{campaign}/smoke-independent.json"
    if has(client,bucket,smoke_marker):
        smoke, _ = read_private(client,bucket,smoke_marker)
    else:
        smoke, readback = collect_archive(client,bucket,smoke_key)
        smoke["archive_sha256"] = readback["sha256"]
        save_once(client,bucket,smoke_marker,smoke)
    if (smoke["source_sha"],smoke["freeze_sha256"],smoke["config_sha256"]) != (source, freeze_sha, CONFIG_SHA):
        raise ValueError("Equivalence evidence identity mismatch")
    with ThreadPoolExecutor(max_workers=4) as pool:
        result = list(pool.map(lambda i: recover(client,bucket,campaign,source,i,freeze_sha,subset_sha),range(45)))
    patients=[p for p in result if p is not None]
    print(json.dumps({"event":"e3_collection","verified_patients":len(patients),"expected":45}),flush=True)
    if len(patients) != 45:
        return None
    all_cases=result_set(patients)
    common=result_set([p for p in patients if p["common"]])
    if (all_cases["patients"],all_cases["exams"],all_cases["pairs"],common["patients"],common["pairs"]) != (45,159,114,38,98):
        raise ValueError("E3 cohort coverage")
    if all_cases["references"]["strict"]["references"] != 335 or all_cases["references"]["extended_only"]["references"] != 18:
        raise ValueError("E3 reference coverage")
    conditions=defaultdict(list)
    for p in patients:
        for pair in p["pairs"]:
            for row in pair["diagnostics"]:
                for run in row["conditions"]:
                    conditions[(row["reference_group"],run["condition"])].append(run)
    def measure(entries):
        return {"total":len(entries),"scored":sum("target" in r for r in entries),
                "nonempty":sum(r.get("target",{}).get("prediction_voxels",0)>0 for r in entries),
                **{k:(float(np.mean(v)) if v else None) for k,v in {
                    "mean_target_dice":[r["target"]["dice"] for r in entries if r.get("target",{}).get("dice") is not None],
                    "mean_controlled_gain":[r["controlled_gain"] for r in entries if r.get("controlled_gain") is not None],
                    "mean_raw_gain":[r["raw_gain"] for r in entries if r.get("raw_gain") is not None],
                    "mean_input_dice":[r["input"]["dice"] for r in entries if r.get("input",{}).get("dice") is not None],
                    "mean_passthrough_dice":[r["passthrough"]["dice"] for r in entries if r.get("passthrough",{}).get("dice") is not None]}.items()}}
    counts = Counter(p["device"] for p in patients)
    if len(counts) != 2:
        raise ValueError("Both resident T4 workers must produce formal outputs")
    outcome = {"source_sha":source,"freeze_sha256":freeze_sha,"config_sha256":CONFIG_SHA,
               "subset_sha256":subset_sha,"complete":True,"smoke":smoke["equivalence"],"all":all_cases,
               "common":common,"diagnostic_conditions":{f"{k[0]}/{k[1]}":measure(v) for k,v in conditions.items()},
               "resources":{"patients_per_worker":counts,
                   "max_cuda_allocated_bytes":max(p["max_cuda_allocated_bytes"] for p in patients),
                   "max_cuda_reserved_bytes":max(p["max_cuda_reserved_bytes"] for p in patients),
                   "max_rss_bytes":max(p["peak_sample_rss_bytes"] for p in patients),
                   "worker_seconds":sum(p["seconds"] for p in patients),
                   "cuda_forwards":sum(p["forwards"] for p in patients)}}
    save_once(client,bucket,f"{campaign}/complete.json",outcome)
    print(json.dumps(outcome,allow_nan=False),flush=True)
    return outcome
