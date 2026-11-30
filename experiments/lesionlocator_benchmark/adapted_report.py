"""Recover adapted and original results on a common frozen patient inventory."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os

from .baseline import save_once
from .final_report import BASELINE, CHECKPOINT, GPU, L0_CONFIG, MANIFEST, ROOT, aggregate, read, recover
from .orchestrate import archive_key, campaign_prefix, has


def report(client,bucket,source,active,require_complete=False):
    prefix=campaign_prefix(source,active)
    original=f"{ROOT}/tracking/{GPU}/{CHECKPOINT}"
    config_id=sha256(json.dumps(L0_CONFIG,sort_keys=True).encode()).hexdigest()
    roster=[read(client,bucket,f"{ROOT}/{MANIFEST}/{BASELINE}/{config_id}/patient-{i:02}.json")
            for i in range(45)]

    def slots(namespace,mode):
        found=[]
        for i in range(45):
            key=archive_key(namespace,mode,i)
            committed=has(client,bucket,key+".receipt.json")
            if committed != has(client,bucket,key):
                raise ValueError("Reciprocal archive and receipt required")
            if committed:
                found.append(i)
        return found

    def read_set(namespace,mode,ids,sha):
        with ThreadPoolExecutor(max_workers=4) as pool:
            results=list(pool.map(lambda i: recover(client,bucket,archive_key(namespace,mode,i),
                                                     roster,i,mode,sha),ids))
        for rec, _, _ in results:
            if rec["campaign"]!=namespace or (sha==source and rec["plans_sha256"]!=active["plans_sha256"]):
                raise ValueError("Recovered archive identity differs")
        return dict(zip(ids,results,strict=True))

    formal_ids=slots(prefix,"formal")
    smoke_ids=slots(prefix,"smoke")
    original_ids=slots(original,"formal")
    formal=read_set(prefix,"formal",formal_ids,source)
    smoke=read_set(prefix,"smoke",smoke_ids,source)
    paired=sorted(set(formal_ids)&set(original_ids))
    base=read_set(original,"formal",paired,GPU)
    result=dict(event="adapted_verified_results",source=source,plans_sha256=active["plans_sha256"],
                all=aggregate(list(formal.values()),"formal"),
                smoke=aggregate(list(smoke.values()),"smoke"),
                paired_original=aggregate(list(base.values()),"formal"),
                paired_adapted=aggregate([formal[i] for i in paired],"formal"),
                remaining_patients=45-len(formal))
    if require_complete and (result["all"]["patients"],result["all"]["exams"],result["all"]["pairs"])!=(45,159,114):
        raise ValueError("Incomplete frozen adapted evaluation")
    if result["paired_original"]["pairs"]!=result["paired_adapted"]["pairs"]:
        raise ValueError("Pair coverage disagreement")
    save_once(client,bucket,prefix+f"/reports/{os.environ['GITHUB_RUN_ID']}.json",result)
    print(json.dumps(result,allow_nan=False),flush=True)
