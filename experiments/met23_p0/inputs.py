"""Resolve the fixed TRAIN sample in memory, without logging identifiers."""
import concurrent.futures
import hashlib
import json
import re

ROOT = "novo-nordisk/"
RUN = ROOT+"experiments/metseg-longitudinal/met23-p0-20261223T193006-031c45/"
RAW = ROOT+"datasets/ucsd-bmets/v1/"
ARCHIVE = ROOT+"archive/metseg-longitudinal/"
ARCH = ARCHIVE+"assets/met23-kaile-20261224/"
MAPS = ROOT+"experiments/metseg-longitudinal/met001-f0-20261222T040103-94976a/d04/maps-"
SEL = "d62563af0aedc2e5be138e2f5c3a9001b5cc7184b1c21ca082b5d15411211a2c"
VIS = "040ec6c523d5beae43a30b64fede2bee226e1a08e8c14b2cca8043b01b9c39f4"
REG = "6c70b70357352a2be74ee6d47b8996c833690854faddb93309828d907576f792"
MP = "b9fd3a090f9cc707529aaa5f1ee06892d3483872ae694c2b46cc4807cb05ce71"
HR = "aa52a2aabbcc78ba9fc8763825e22fe7a7f5c18104b747f341a525a8c3c6679c"


def check(ok):
    if not ok:
        raise ValueError("P0 data identity")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def selected(selection, visits, role):
    check(role in ("cpu","gpu") and set(selection)=={"A","B","common"})
    check(all(len(x)==len(set(x))==8 for x in selection.values()))
    check(not set(selection["A"]) & set(selection["B"]+selection["common"]))
    ids=set(selection["A"]+selection["B"]+(selection["common"] if role=="cpu" else []))
    rows={v["exam_id"]:v for v in visits if v["exam_id"] in ids}
    check(set(rows)==ids)
    for v in rows.values():
        for path in [v["segmentation"]]+[v["modalities"][k] for k in ("t1n","t1c","t2","t2f")]:
            check(re.fullmatch(r"[A-Za-z0-9_./-]+\.nii\.gz",path) and not path.startswith("/") and ".." not in path)
            yield digest(path.encode()), RAW+"raw/"+path


def grants(c,bucket,role):
    files={}
    def load(key,h):
        r=c.get_object(Bucket=bucket,Key=key)
        check(r["ContentLength"]<6_000_000)
        data=r["Body"].read()
        check(digest(data)==h)
        return data
    def add(name,key,h,size=None):
        check(name not in files and re.fullmatch("[a-zA-Z0-9_-]+",name))
        head=c.head_object(Bucket=bucket,Key=key)
        check(not size or head["ContentLength"]==size)
        if not h:
            h=head["Metadata"]["sha256"]
        check(re.fullmatch("[a-f0-9]{64}",h))
        files[name]=dict(sha=h,size=head["ContentLength"],
            url=c.generate_presigned_url("get_object",Params=dict(Bucket=bucket,Key=key),ExpiresIn=14400))
    sk=RUN+"cpu-01/selection"
    vk=RAW+"manifests/"+VIS+"/visits.jsonl"
    choices=json.loads(load(sk,SEL))
    visits=list(map(json.loads,load(vk,VIS).splitlines()))
    reg=json.loads(load(ARCH+"manifests/"+REG+".json",REG))
    check(reg["bucket"]==bucket and [a["role"] for a in reg["assets"]]==["scratch","original","resenc_m","long"])
    for a in reg["assets"]:
        check(a["key"]==ARCH+"private/"+a["role"]+"/"+a["sha256"])
        add(a["role"],a["key"],a["sha256"],a["bytes"])
    hr,=[o["Key"] for pg in c.get_paginator("list_objects_v2").paginate(Bucket=bucket,Prefix=ARCHIVE)
         for o in pg.get("Contents",[]) if o["Key"].endswith("anatomy_pretrain_epoch15.pth") and o["Size"]==119338061]
    add("hrnet",hr,HR,119338061)
    add("selection",sk,SEL)
    add("visits",vk,VIS)
    add("maps",MAPS+MP,MP,72239187)
    raw=dict(selected(choices,visits,role))
    check(80<=len(raw)<=120)
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda item:add(*item,None),raw.items()))
    return files
