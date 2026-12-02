"""Paired comparisons with archived adapted TrackNet and private diagnostic plots."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cloud.storage import put_once, verify
from experiments.lesionlocator_benchmark.final_report import union
from .geometry_stage import ADAPTED_SOURCE
from .propagation_summary import boot
from .reference import CONFIG


def historical(client, bucket, patient):
    index = patient["index"]
    key = ("novo-nordisk/experiments/lesionlocator/adapted/"
           f"{CONFIG['plans_sha256']}/{ADAPTED_SOURCE}/formal/unit-{index:02}.tar.gz")
    with client.get_object(Bucket=bucket, Key=key + ".receipt.json")["Body"] as body:
        receipt = json.load(body)
    with TemporaryFile() as archive:
        verify(client, bucket, key, receipt["sha256"], archive)
        if archive.tell() != receipt["bytes"]:
            raise ValueError("Adapted comparator archive size mismatch")
        archive.seek(0)
        with tarfile.open(fileobj=archive, mode="r:gz") as bundle:
            record = json.load(bundle.extractfile("report.json"))
    if (record["index"], record["source_sha"], record["plans_sha256"]) != (index, ADAPTED_SOURCE, CONFIG["plans_sha256"]):
        raise ValueError("Adapted comparator lineage mismatch")
    if len(patient["pairs"]) != len(record["pairs"]):
        raise ValueError("Adapted comparator pair count mismatch")
    return record


def comparison(items):
    stats = defaultdict(list)
    deltas = defaultdict(list)
    for patient, record in items:
        values = defaultdict(list)
        for new, previous in zip(patient["pairs"], record["pairs"], strict=True):
            l0, warp, final = previous["L0"], previous["L1"]["warp_union"], previous["L1"]["union"]
            if not np.isclose(l0["dice"], new["arms"][0]["dice"], rtol=0, atol=1e-12):
                raise ValueError("Archived L0 and formal U0 Dice mismatch")
            ar = previous["L2"]
            for name, row in (("L1-Warp", warp), ("L1-Final", final),
                              ("L2", final if ar.get("shared_initial_l1_output") else ar["union"])):
                values[name].append(row)
            u0, u1, u2 = [row["dice"] for row in new["arms"]]
            for name, value in (("geometry_union", u1-u0), ("network_union", u2-u1),
                                ("total_union", u2-u0), ("bypass_union", u2-final["dice"])):
                values[name].append(value)
            final_proxies = {row["id"]: row["final"] for row in previous["L1"]["instances"]}
            for instance in new["proxy"]["strict"]:
                proxy = final_proxies[instance["history_instance"]]
                if proxy["reference_proxy_id"] != instance["target_instance"] or proxy["reference_proxy"] is None:
                    raise ValueError("Historical Strict comparator identity mismatch")
                values["bypass_strict"].append(instance["arms"][2]["dice"] - proxy["reference_proxy"]["dice"])
        for name in ("L1-Warp", "L1-Final", "L2"):
            stats[name].append(values[name])
        for name, values_for_patient in values.items():
            if name not in stats and values_for_patient:
                deltas[name].append(float(np.mean(values_for_patient)))
    return {"historical_union":{name:union(rows) for name,rows in stats.items()},
            "paired_macro_contrasts":{name:boot(v) for name,v in deltas.items()}}


def diagnostic_plot(client, bucket, campaign, reports):
    measures = defaultdict(list)
    for report in reports:
        for pair in report["pairs"]:
            for diagnostic in pair["diagnostics"]:
                scores = {r["condition"]: r.get("target",{}).get("dice") for r in diagnostic["conditions"]}
                for key, value in scores.items():
                    if scores.get("U2-control") is not None and value is not None:
                        measures[diagnostic["reference_group"], key].append((scores["U2-control"],value))
    with TemporaryDirectory() as work:
        fig, axes = plt.subplots(2,2,figsize=(10,7),layout="constrained")
        result = {}
        for i, group in enumerate(("strict","extended_only")):
            for j, (title, keys) in enumerate((
                ("Physical shift response", ["U2-control", *[f"U6-Prompt-shift-{d}" for d in (2,5,10)]]),
                ("Paired perturbations", ["U6-Prompt-null","U6-MRI-null","U6-Same-scan"]))):
                ax=axes[i,j]
                series=[]
                for key in keys:
                    pairs=measures[group,key]
                    a=np.asarray(pairs)
                    result[f"{group}/{key}"]={"n":len(pairs), "paired_control":float(a[:,0].mean()) if len(a) else None,
                                             "condition":float(a[:,1].mean()) if len(a) else None}
                    series.append(a[:,1].mean() if len(a) else np.nan)
                    if j==1 and len(a):
                        pos=keys.index(key)
                        ax.scatter([pos-.13,pos+.13],a.mean(axis=0),s=38)
                        for x,y in a:
                            ax.plot([pos-.13,pos+.13],[x,y],c="gray",alpha=.17,lw=.6)
                if j==0:
                    ax.plot([0,2,5,10],series,marker="o")
                    ax.set_xlabel("Prompt shift (mm)")
                else:
                    ax.set_xticks(range(3),["Prompt-null","MRI-null","Same-scan"])
                    ax.set_xlabel("Control at left, diagnostic at right")
                ax.set(title=f"{group} · {title}",ylabel="Dice",ylim=(-.02,1.02))
        path=Path(work)/"prompt-dependence.png"
        fig.savefig(path,dpi=160)
        plt.close(fig)
        figure=put_once(client,bucket,campaign+"/reports/"+path.name,path)
    return {"paired_diagnostics":result, "dependence_figure":{k:v for k,v in figure.items() if k!="key"}}


def supplemental(client, bucket, campaign, reports):
    expected = {f"{campaign}/formal/unit-{i:02}.tar.gz{suffix}" for i in range(45) for suffix in ("",".receipt.json")}
    actual = {obj["Key"] for page in client.get_paginator("list_objects_v2").paginate(
        Bucket=bucket,Prefix=campaign+"/formal/") for obj in page.get("Contents",())}
    if expected != actual:
        raise ValueError(f"Formal archive inventory differs: {len(expected-actual)} missing, {len(actual-expected)} unexpected")
    checks=[]
    for i in range(45):
        from .reference import read_private
        marker, _ = read_private(client,bucket,f"{campaign}/verified/patient-{i:02}.json")
        checks.append(marker["archive"]["sha256"])
    if len(set(checks)) != 45:
        raise ValueError("Duplicate archive hashes")
    with ThreadPoolExecutor(max_workers=4) as workers:
        history=list(workers.map(lambda p:historical(client,bucket,p), reports))
    full=list(zip(reports,history,strict=True))
    return {"archive_inventory":{"committed":45,"orphaned":0,"remaining":0,"unique_sha256":45},
            "comparators":{"all":comparison(full),"common":comparison([r for r in full if r[0]["common"]])},
            **diagnostic_plot(client,bucket,campaign,reports)}
