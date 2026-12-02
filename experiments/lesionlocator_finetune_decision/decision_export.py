"""Export private figures and aggregate statistics from terminal E3 receipts."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os

import numpy as np

from cloud.storage import connect
from experiments.lesionlocator_benchmark.baseline import save_once
from .decision_figures import archive, volume_band
from .reference import CONFIG_SHA, read_private
from .resume import root
from .closeout_metrics import supplemental

GPU_SOURCE = "0d15c4738bba0c316f21244a11c099e40ec5d3f2"
PROPAGATION_SOURCE = "ccb85caeb932699aaac889385d1c6d88c9fb6c44"


def summarize(results):
    sizes = Counter()
    response = defaultdict(list)
    workers = {}
    utilization = defaultdict(list)
    for p in results:
        device = p["device"]
        worker = workers.setdefault(device, Counter())
        worker.update(patients=1, pairs=len(p["pairs"]), seconds=p["seconds"],
                      download_seconds=p["download_seconds"], preprocessing_seconds=p["preprocessing_seconds"],
                      forwards=p["forwards"])
        utilization[device].extend(r["utilization_pct"] for r in p["gpu_telemetry"])
        for pair in p["pairs"]:
            for item in pair["instance_status"]:
                unet = item["arms"][1]
                worker["patch_and_inference_seconds"] += unet["patch_and_inference_seconds"]
                worker["native_export_and_compression_seconds"] += unet["native_export_and_compression_seconds"]
            for group, refs in pair["proxy"].items():
                for lesion in refs:
                    band = volume_band(lesion["target_volume_mm3"])
                    for index, r in enumerate(lesion["arms"]):
                        sizes[f"{group}/{band}/U{index}/proxies"] += 1
                        sizes[f"{group}/{band}/U{index}/overlaps"] += r["intersection"] > 0
            for diagnostic in pair["diagnostics"]:
                group = diagnostic["reference_group"]
                sizes[f"{group}/diagnostic_instances"] += 1
                for r in diagnostic["conditions"]:
                    if r.get("target", {}).get("dice") is not None:
                        response[f"{group}/{r['condition']}"].append(r["target"]["dice"])
    summary = {}
    for name, values in workers.items():
        samples = utilization[name]
        summary[name] = {**values, "utilization_samples":len(samples),
                         "median_utilization_pct":float(np.median(samples)) if samples else None,
                         "p95_utilization_pct":float(np.percentile(samples, 95)) if samples else None,
                         "pairs_per_worker_hour":values["pairs"]*3600/values["seconds"]}
    return {"workers":summary,"counts":sizes,
            "diagnostic_scores":{name:{"n":len(vals),"mean_dice":float(np.mean(vals)),
                                        "median_dice":float(np.median(vals))}
                                 for name, vals in response.items()}}


def run():
    client, bucket = connect(output=True)
    if bucket != "novo-nordisk-pbl-outputs":
        raise ValueError("Expected private output storage")
    namespace = root(GPU_SOURCE) + "/E3"
    terminal, terminal_sha = read_private(client,bucket,namespace+"/campaign-terminal.json")
    if (terminal["source_sha"], terminal["complete"]) != (GPU_SOURCE,True):
        raise ValueError("E3 must be terminal before analysis")
    freeze, seal = read_private(client,bucket,root(PROPAGATION_SOURCE)+"/E2/PROPAGATION_FREEZE.json")
    if seal != terminal["freeze_sha256"] or freeze["config_sha256"] != CONFIG_SHA:
        raise ValueError("Propagation identity differs from completed E3")
    campaign = namespace+"/"+seal
    complete, completion_sha = read_private(client,bucket,campaign+"/complete.json")
    if not complete["complete"] or complete["freeze_sha256"] != seal or complete["source_sha"] != GPU_SOURCE:
        raise ValueError("Unexpected formal receipt")
    subset, subset_sha = read_private(client,bucket,campaign+"/DIAGNOSTIC_SUBSET_FREEZE.json")
    if subset_sha != complete["subset_sha256"] or (subset["size"], subset["strict"], subset["extended_only"]) != (48,32,16):
        raise ValueError("Unexpected frozen diagnostic coverage")
    with ThreadPoolExecutor(max_workers=4) as pool:
        reports = list(pool.map(lambda index: read_private(client,bucket,f"{campaign}/verified/patient-{index:02}.json")[0]["report"],
                                range(45)))
    if [r["index"] for r in reports] != list(range(45)) or sum(len(r["pairs"]) for r in reports) != 114:
        raise ValueError("Unexpected formal record coverage")
    evidence = summarize(reports)
    if (evidence["counts"]["strict/diagnostic_instances"], evidence["counts"]["extended_only/diagnostic_instances"]) != (32,16):
        raise ValueError("Incomplete diagnostic evaluation")
    figures = archive(client,bucket,campaign)
    evidence.update(supplemental(client, bucket, campaign, reports))
    result = {**evidence,"complete":True,"source_sha":os.environ["NOVO_SOURCE_SHA"],
              "formal":complete,"terminal_sha256":terminal_sha,"e3_aggregate_sha256":completion_sha,"diagnostic_sha256":subset_sha,
              "figures":[{"basename":f["key"].rsplit("/",1)[-1],"sha256":f["sha256"],"bytes":f["bytes"]} for f in figures]}
    save_once(client,bucket,campaign+"/reports/final-aggregate-export.json",result)
    print(json.dumps(result,allow_nan=False))


if __name__ == "__main__":
    run()
