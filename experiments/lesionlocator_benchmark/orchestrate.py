"""Trusted control plane for private LesionLocator inference and independent readback."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
import time
from zipfile import ZipFile

from botocore.exceptions import ClientError
from kaggle.api.kaggle_api_extended import KaggleApi
from cloud.storage import DATASET, connect
from research.dataset import Dataset
from .aggregate import Diagnostics
from .assets import MEMBERS, PREFIX as ASSETS
from .baseline import CONFIG, MANIFEST_KEY, MANIFEST_SHA, PREFIX, SPLIT, save_once, sequences

L0_SOURCE = "3eeb0c747927a8931ada80643fe3e83dd80245ba"
LEASE_SECONDS = 24*3600
GEOMETRY_SOURCE = "1574ebb51fb5ca148d1fd985821c81b95bf76548"
BASELINE_GPU = "9fff1e41eb6a22000c6fd04984dbced6e05ae96f"


def read(client, bucket, key):
    response = client.get_object(Bucket=bucket, Key=key)
    with response["Body"] as body:
        data = body.read()
    if sha256(data).hexdigest() != response["Metadata"].get("sha256"):
        raise ValueError("Private receipt digest mismatch")
    return json.loads(data)


def has(client, bucket, key):
    try:
        client.head_object(Bucket=bucket, Key=key)
    except ClientError as ex:
        if ex.response["ResponseMetadata"]["HTTPStatusCode"] == 404:
            return False
        raise
    return True


def get_grant(client, bucket, key):
    head = client.head_object(Bucket=bucket, Key=key)
    digest = head["Metadata"]["sha256"]
    return dict(url=client.generate_presigned_url("get_object",
                Params=dict(Bucket=bucket, Key=key), ExpiresIn=LEASE_SECONDS),
                sha256=digest, suffix=".nii.gz" if key.endswith(".gz") else ".nii")


def grant_output(writer, bucket, key):
    def sign(method, path, extra):
        return writer.generate_presigned_url(method,
                Params=dict(Bucket=bucket, Key=path, **extra), ExpiresIn=LEASE_SECONDS)
    tag = {"IfNoneMatch": "*"}
    return dict(put=sign("put_object", key, tag), get=sign("get_object", key, {}),
                receipt=sign("put_object", key+".receipt.json", tag))


def archive_key(prefix, mode, index):
    return f"{prefix}/{mode}/unit-{index:02}.tar.gz"


def campaign_prefix(source, active):
    return f"{PREFIX}/adapted/{active['plans_sha256']}/{source}"


def assemble(root, reader, canonical, writer, output, source, active, seconds):
    path = root/"canonical.jsonl"
    reader.download_file(canonical, MANIFEST_KEY, str(path))
    data = Dataset(path, SPLIT, root/"cache", partition="validation")
    groups = list(sequences(data.visits).values())
    if (len(groups), sum(map(len, groups)), sum(len(g)-1 for g in groups)) != (45, 159, 114):
        raise ValueError("Unexpected validation inventory")
    prefix = campaign_prefix(source, active)
    l0_config = sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest()
    l0_dir = f"{PREFIX}/{MANIFEST_SHA}/{L0_SOURCE}/{l0_config}"
    expires = int(time.time()+LEASE_SECONDS-300)

    def item(order, visits):
        l0 = f"{l0_dir}/patient-{order:02}.json"
        baseline = read(writer, output, l0)
        if baseline["source_sha"] != L0_SOURCE or baseline["manifest_sha256"] != MANIFEST_SHA:
            raise ValueError("Unexpected accepted L0 provenance")
        info = baseline["visit_geometry"][0]["instances"]
        group = []
        for row in visits:
            keys = (row["modalities"]["t1c"], row["segmentation"])
            entry = {f: get_grant(reader, canonical, f"{DATASET}/raw/{p}")
                     for f,p in zip(("image","seg"),keys)}
            group.append(dict(exam=row["exam_id"], **entry))
        cost = sum(len(v["instances"]) for v in baseline["visit_geometry"][:-1])
        cost += max(len(visits)-2, 0)*len(info)
        return dict(index=order, visits=group, l0=get_grant(writer, output, l0),cost=cost), info

    with ThreadPoolExecutor(max_workers=8) as pool:
        prepared = list(pool.map(lambda x: item(*x), enumerate(groups)))
    tiny = min((min(r["volume_mm3"] for r in info), i)
               for i, (_, info) in enumerate(prepared) if info)[1]
    multi = next(i for i, (_, info) in enumerate(prepared) if len(info) > 1 and i != tiny)
    pilot = [tiny, multi]
    original_prefix=f"{PREFIX}/tracking/{BASELINE_GPU}/{active['checkpoint_sha256']}"
    paired=[i for i in range(45) if has(writer,output,archive_key(original_prefix,"formal",i)+".receipt.json")]
    if len(paired)!=38:
        raise ValueError("Unexpected original paired inventory")
    order=sorted(range(45),key=lambda i:(i not in paired,-prepared[i][0]["cost"],i))

    def jobs(mode, indices):
        available = []
        for index in indices:
            key = archive_key(prefix, mode, index)
            if has(writer, output, key+".receipt.json"):
                continue
            if has(writer, output, key):
                raise ValueError("Partial private commit requires independent recovery before resumption")
            work = dict(prepared[index][0], output=grant_output(writer, output, key))
            available.append(work)
        return available

    materials = {name.split("/", 1)[1]: get_grant(writer, output, f"{ASSETS}/{name}")
                 for name in MEMBERS}
    materials["plans.json"]=get_grant(writer,output,active["adapted_key"])
    for path, field in (("dataset.json","dataset_sha256"), ("plans.json","plans_sha256"),
                        ("fold_0/checkpoint_final.pth", "checkpoint_sha256")):
        if materials[path]["sha256"] != active[field]:
            raise ValueError("Asset grant identity differs from inspected configuration")
    package = dict(campaign=prefix, source_sha=source, expires=expires, session_seconds=seconds,
                   assets=materials, runtime=active, smoke=jobs("smoke", pilot),
                   geometry=[], formal=jobs("formal", order),
                   pilot_size=len(pilot), evaluation_partition="validation")
    return package


def cli(*args, acceptable=()):
    call = subprocess.run(["kaggle",*args], capture_output=True, text=True)
    if call.returncode and not any(msg.lower() in (call.stdout+call.stderr).lower() for msg in acceptable):
        raise RuntimeError(f"Kaggle {args[0]} {args[1]} failed ({call.returncode})")
    return call


def publish_input(root, package, api, dataset):
    folder = root/"private-input"
    folder.mkdir()
    body = json.dumps(package, separators=(",", ":"), sort_keys=True).encode()
    digest = sha256(body).hexdigest()
    (folder/"lesionlocator.json").write_bytes(body)
    (folder/"dataset-metadata.json").write_text(json.dumps(dict(
        id=dataset, title="Novo LesionLocator private execution grants",
        licenses=[{"name":"other"}], isPrivate=True)))
    matches = api.dataset_list(mine=True, search=dataset.split("/")[1])
    absent = not any(d.ref == dataset for d in matches)
    if absent:
        cli("datasets","create","-q","-p",str(folder))
    else:
        cli("datasets","version","-q","-p",str(folder),"-m","Immutable LesionLocator package "+digest[:12])
    recovery = root/"independent-input"
    recovery.mkdir()
    for _ in range(36):
        try:
            api.dataset_download_files(dataset, path=str(recovery), force=True, quiet=True)
            with ZipFile(next(recovery.glob("*.zip"))) as archive:
                if sha256(archive.read("lesionlocator.json")).hexdigest() == digest:
                    print(json.dumps(dict(event="private_kaggle_input_readback", sha256=digest,
                                          expires_utc=package["expires"])), flush=True)
                    return digest
        except Exception:
            pass
        time.sleep(10)
    raise RuntimeError("Exact private Kaggle input did not become readable")


def submit(root, source, dataset, kernel, digest, mode, seconds):
    folder = root/mode
    folder.mkdir()
    code = Path(__file__).with_name("kaggle_bootstrap.py").read_text()
    exact = f"SOURCE_SHA={source!r}\nEXPECTED_PACKAGE={digest!r}\nMODE={mode!r}\n"
    (folder/"main.py").write_text(exact+code)
    (folder/"kernel-metadata.json").write_text(json.dumps(dict(
        id=kernel, title=kernel.split("/")[-1].replace("-"," "), code_file="main.py",
        language="python", kernel_type="script", is_private=True, enable_gpu=mode=="gpu",
        enable_internet=True, dataset_sources=[dataset], competition_sources=[], kernel_sources=[])))
    args = ["kernels","push","-p",str(folder),"-t",str(seconds)]
    if mode == "gpu":
        args += ["--accelerator","NvidiaTeslaT4"]
    result = cli(*args)
    if "version" not in result.stdout.lower():
        raise RuntimeError("Kaggle submission acknowledgement missing; verify before retry")
    print(json.dumps(dict(event="submission_acknowledged", mode=mode, kernel=kernel)), flush=True)


def collect(client, output, prefix, source):
    aggregates = {}
    for mode in ("smoke", "geometry", "formal"):
        diagnostics = Diagnostics()
        stats = dict(patients=0, exams=0, pairs=0, seconds=0., l1_dice_sum=0.,
                     l0_dice_sum=0., warp_dice_sum=0., normalized_visits=0, instances=0,
                     preprocessing_secs=0., peak_vram=0, peak_ram=0,
                     registration_seconds=0., unet_seconds=0., export_seconds=0., read_seconds=0.)
        for i in range(45):
            key = archive_key(prefix, mode, i)
            if not has(client, output, key+".receipt.json"):
                continue
            with client.get_object(Bucket=output, Key=key+".receipt.json")["Body"] as body:
                receipt = json.load(body)
            with tempfile.TemporaryFile() as archive:
                client.download_fileobj(output, key, archive)
                if os.fstat(archive.fileno()).st_size != receipt["bytes"]:
                    raise ValueError("Recovered archive byte count mismatch")
                archive.seek(0)
                if file_digest(archive, "sha256").hexdigest() != receipt["sha256"]:
                    raise ValueError("Independent archive checksum mismatch")
                archive.seek(0)
                with tarfile.open(fileobj=archive, mode="r:gz") as files:
                    report = json.load(files.extractfile("report.json"))
                    for item in files.getmembers():
                        if item.name.endswith("/trace.json"):
                            t = json.load(files.extractfile(item))
                            m = t["resources"]
                            stats["peak_ram"] = max(m["observed_rss_bytes"], stats["peak_ram"])
                            stats["peak_vram"] = max(m["peak_cuda_allocated_bytes"], stats["peak_vram"])
                            stats["preprocessing_secs"] += sum(p["seconds"] for p in t.get("T1", []))
                            stats["registration_seconds"] += t.get("cuda_seconds", {}).get("registration", 0.)
                            stats["unet_seconds"] += t.get("cuda_seconds", {}).get("unet", 0.)
                            stats["export_seconds"] += t.get("native_export_seconds", 0.)
            if report["source_sha"] != source or report["campaign"] != prefix or report["index"] != i:
                raise ValueError("Recovered result provenance mismatch")
            diagnostics.add(report)
            stats["patients"] += 1
            stats["exams"] += report["exams"]
            stats["pairs"] += len(report["pairs"])
            stats["seconds"] += report["total_seconds"]
            stats["read_seconds"] += report["io_seconds"]
            stats["normalized_visits"] += len(report["normalization"])
            for pair in report["pairs"]:
                stats["l0_dice_sum"] += pair["L0"]["dice"]
                if "L1" in pair:
                    l1 = pair["L1"]
                    stats["l1_dice_sum"] += l1["union"]["dice"]
                    stats["warp_dice_sum"] += l1["warp_union"]["dice"]
                    stats["instances"] += len(l1["instances"])
        aggregates[mode] = dict(stats, diagnostics=diagnostics.result())
    print(json.dumps(dict(event="independent_archive_readback", source=source, results=aggregates)), flush=True)
    if os.getenv("GITHUB_RUN_ID"):
        save_once(client, output, prefix+f"/reports/collector-{os.environ['GITHUB_RUN_ID']}.json", aggregates)


def main():
    source, mode = os.environ["NOVO_SOURCE_SHA"], os.environ["MODE"]
    reader, canonical = connect()
    writer, output = connect(output=True)
    if (canonical, output) != ("novo-nordisk-pbl","novo-nordisk-pbl-outputs"):
        raise PermissionError("Expected project buckets")
    freeze_path=Path(__file__).resolve().parents[1]/"lesionlocator_adaptation"/"FREEZE.json"
    freeze=json.loads(freeze_path.read_text())
    active=read(writer,output,ASSETS+"/runtime.json")
    if (freeze["model_sha256"],freeze["dataset_sha256"])!=(active["checkpoint_sha256"],active["dataset_sha256"]):
        raise ValueError("Official asset identity differs from the freeze")
    n1="1af312b491abd49183e53f356af655dd06b45bc470978cdf5ba30c6c2840d4db"
    key=f"novo-nordisk/experiments/lesionlocator-bmets/adaptation/v1/spatial/{n1}/combined-{freeze['plans_sha256']}.json"
    plans=read(writer,output,key)
    conf=plans["configurations"][freeze["configuration"]]
    intensity=plans["foreground_intensity_properties_per_channel"]["0"]
    if conf["spacing"] != freeze["spacing"] or any(intensity[k]!=v for k,v in freeze["intensity"].items()):
        raise ValueError("Runtime plans disagree with the combined freeze")
    active.update(adaptation=freeze, plans_sha256=freeze["plans_sha256"], adapted_key=key,
                  foreground_intensity_properties_per_channel=plans["foreground_intensity_properties_per_channel"])
    prefix=campaign_prefix(source,active)
    if mode=="collect":
        from .adapted_report import report
        report(writer,output,source,active)
        return
    if mode not in ("benchmark","recover"):
        raise ValueError("Expected adapted inference or recovery")
    api=KaggleApi()
    api.authenticate()
    dataset,base=os.environ["DATASET"],os.environ["KERNEL"]
    if not base.endswith("-bmets") or not dataset.endswith("-bmets-input"):
        raise PermissionError("Expected dedicated adapted resources")
    activation_key=prefix+"/authorization.json"
    if mode=="benchmark":
        if os.environ["FREE_RESOURCE_AUTHORIZED"]!="true":
            raise PermissionError("Expected explicit free inference authorization")
        if has(writer,output,activation_key):
            raise ValueError("Adapted campaign already authorized")
        initial=api.quota_view()
        q=initial.gpu_quota
        budget=int((q.total_time_allowed-q.time_used-q.time_reserved).total_seconds())
        authorization=dict(refresh=str(initial.quota_refresh_time), budget=budget, initial_used=q.time_used.total_seconds())
        save_once(writer,output,activation_key,authorization)
    elif not has(writer,output,activation_key):
        return
    if has(writer,output,prefix+"/complete.json"):
        return
    authorization=read(writer,output,activation_key)
    submissions=writer.list_objects_v2(Bucket=output,Prefix=prefix+"/submission-").get("Contents",[])
    for item in submissions:
        record=read(writer,output,item["Key"])
        status=api.kernels_status(record["kernel"]).status.name
        print(json.dumps(dict(event="provider_status",kernel=record["kernel"],status=status)),flush=True)
        if status not in ("COMPLETE","CANCEL_ACKNOWLEDGED","ERROR"):
            return
        if status=="ERROR":
            print("Technical failure requires investigation before resuming.")
            return
        if status=="CANCEL_ACKNOWLEDGED" and time.time()<record["submitted_at"]+record["session_seconds"]-120:
            print("Cancellation before the configured limit; preserving outputs.")
            return
    if all(has(writer,output,archive_key(prefix,"formal",i)+".receipt.json") for i in range(45)):
        from .adapted_report import report
        report(writer,output,source,active,require_complete=True)
        save_once(writer,output,prefix+"/complete.json",dict(source=source,patients=45,pairs=114))
        return
    quota=api.quota_view()
    q=quota.gpu_quota
    if str(quota.quota_refresh_time)!=authorization["refresh"] or q.is_pay_to_scale_enabled:
        return
    available=min((q.total_time_allowed-q.time_used-q.time_reserved).total_seconds(),
                 authorization["budget"]-(q.time_used.total_seconds()-authorization["initial_used"]))
    seconds=min(43200,int(os.environ["GPU_SESSION_SECONDS"]),int(available//2)-300)
    if seconds<1200:
        print("Free quota cannot cover another session.")
        return
    with tempfile.TemporaryDirectory(prefix="novo-ll-adapted-") as d:
        root=Path(d)
        package=assemble(root,reader,canonical,writer,output,source,active,seconds)
        if not package["formal"]:
            if not has(writer,output,prefix+"/complete.json"):
                from .adapted_report import report
                report(writer,output,source,active,require_complete=True)
                save_once(writer,output,prefix+"/complete.json",dict(source=source,patients=45,pairs=114))
            return
        run=os.environ["GITHUB_RUN_ID"]
        permit=prefix+f"/submission-{run}.json"
        if has(writer,output,permit):
            return
        digest=publish_input(root,package,api,dataset)
        kernel=base+f"-{run}"
        save_once(writer,output,permit,dict(kernel=kernel,package_sha256=digest,expires=package["expires"],session_seconds=seconds,submitted_at=time.time()))
        submit(root,source,dataset,kernel,digest,"gpu",seconds)


if __name__=="__main__":
    main()
