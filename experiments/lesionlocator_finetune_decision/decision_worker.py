"""Credential-free private Kaggle execution for the frozen Conditional U-Net."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import tempfile
from threading import Event, Thread
import time

from experiments.lesionlocator_benchmark.kaggle_worker import fetch, publish, sample_device
from experiments.lesionlocator_benchmark.baseline import instances, json_scalar
from research.evaluate import evaluate
from research.geometry import mask_geometry
from .conditional import official_roi, preprocess_followup
from .registration import warp
from .unet_assets import frozen_unet
from .unet_protocol import compare, diagnostics, equivalence, prepare_prompt, run_one


def data_path(grant, folder, name):
    path = folder/(name+grant["suffix"])
    fetch(grant, path)
    return path


def read_labels(path, ref):
    import nibabel as nib
    import numpy as np

    image = nib.load(path)
    mask_geometry(image, ref, "study-native-target")
    return instances(np.asarray(image.dataobj))


def data_for(job, folder):
    transfers = {}
    for i, row in enumerate(job["visits"]):
        for field in ("image", "seg"):
            transfers[(i,field)] = (row[field], folder, f"{i}-{field}")
    with ThreadPoolExecutor(max_workers=3) as pool:
        items = list(pool.map(lambda args: data_path(*args), transfers.values()))
    return dict(zip(transfers, items, strict=True))


def study_case(job, package, shared, device, directory, smoke=False):
    import nibabel as nib
    import numpy as np
    import psutil
    import torch

    started = time.monotonic()
    patient, out, staged = directory/"patient.json", directory/"out", directory/"inp"
    out.mkdir()
    staged.mkdir()
    fetch(job["inventory"], patient)
    record = json.loads(patient.read_text())
    lineage = {field: job[field]["sha256"] for field in ("inventory", "references", "diagnostics")}
    for field in ("references", "diagnostics"):
        fetch(job[field], staged/f"{field}.json")
    reference = json.loads((staged/"references.json").read_text())
    if not smoke and reference["patient_inventory_sha256"] != lineage["inventory"]:
        raise ValueError("Diagnostic roster does not share the native private inventory")
    diagnostic = json.loads((staged/"diagnostics.json").read_text())
    if diagnostic["subset_sha256"] != package["subset_sha256"]:
        raise ValueError("Unexpected diagnostic subset checksum")
    lineage["subset"] = package["subset_sha256"]
    candidate = None
    if "candidate" in job:
        fetch(job["candidate"], staged/"candidate.json")
        candidate = json.loads((staged/"candidate.json").read_text())
        if candidate["candidate_sha256"] != package["candidate_sha256"]:
            raise ValueError("P* candidate parameters differ from frozen acquisition")
    downloads = data_for(job, staged)
    images_ready = time.monotonic()
    model, plans, config, dataset, labels = shared
    metrics, signal = [], {"forwards": 0, "preprocessing_seconds": 0., "peak_sample_rss_bytes": 0}
    previous, previous_gt = None, None
    if smoke:
        indices = job["smoke_pair"]
    else:
        indices = tuple(range(len(job["visits"])))
    for j in indices:
        row = job["visits"][j]
        ref = nib.load(downloads[j,"image"])
        begin = time.monotonic()
        prep = preprocess_followup(downloads[j, "image"], plans, config, dataset)
        signal["preprocessing_seconds"] += time.monotonic()-begin
        if previous is None:
            previous = (ref, prep)
            previous_gt = read_labels(downloads[j,"seg"], ref)
            continue
        old_ref, old_prep = previous
        if smoke:
            mask = previous_gt == job["smoke_instance"]
            result = equivalence(package["weights_directory"], package["adaptation"], old_prep, prep,
                prepare_prompt(mask, old_ref, old_prep, plans, config), model, labels, device)
            return {"equivalence": result, "coverage": {"pairs": 1}, "source_sha": package["source_sha"],
                    "config_sha256": package["config_sha256"], "freeze_sha256": package["freeze_sha256"]}
        historical, current = job["visits"][j-1]["exam"], row["exam"]
        metadata = record["pairs"][j-1]
        matching = reference["references"][j-1]
        if (historical, current) != (metadata["historical"], metadata["followup"]) or (
                historical, current) != (matching["historical"], matching["followup"]):
            raise ValueError("Study pair does not match frozen inventory")
        inputs = record["visits"][j-1]["instances"]
        predictions = []
        unions = [np.zeros(ref.shape, dtype=bool) for _ in range(3)]
        archive = out/f"pair-{j}"
        archive.mkdir()
        transformed = ({r["instance"]: np.asarray(r["matrix"]) for r in candidate["pairs"][j-1]["instances"]}
                       if candidate is not None else {})
        # The actual follow-up annotation is loaded only after all formal forwards.
        for item in inputs:
            ident = item["instance"]
            old_mask = previous_gt == ident
            mapped = warp(old_mask.astype(np.uint8), old_ref.affine, ref.affine, ref.shape,
                          transformed[ident] if candidate is not None else np.eye(4)) > 0
            prompt = prepare_prompt(mapped, ref, prep, plans, config)
            unit = archive/f"prompt-{ident}"
            unit.mkdir()
            predictions.append({"historical_id": ident, "prompt_voxels": int(mapped.sum()), "arms": []})
            unions[0] |= mapped
            np.savez_compressed(unit/"U0.npz", native_mask=np.packbits(mapped.ravel()), native_shape=mapped.shape)
            for arm in (1,2):
                result, info = run_one(prep, prompt, model, plans, config, labels, ref.shape,
                                       unit/f"U{arm}.npz", device=device, passthrough=arm==1)
                unions[arm] |= result
                if info["status"] == "computed" and arm == 2:
                    signal["forwards"] += 1
                    if signal["forwards"] == 1:
                        print(json.dumps({"event":"formal_cuda_forward","device":str(device),
                                          "timestamp":time.time()}), flush=True)
                predictions[-1]["arms"].append({"status": info["status"], "voxels": int(result.sum()), **info})
        target = read_labels(downloads[j,"seg"], ref)
        target_mask = target > 0
        union_stats = [evaluate(mask, target_mask, ref.affine) for mask in unions]
        diag_results = []
        references = {"strict": matching["strict"], "extended_only": matching["extended_only"]["95"]}
        proxy_metrics = {k: [] for k in references}
        for group, ids in references.items():
            for a,b,*_ in ids:
                target_one = target == b
                scores = []
                for arm in range(3):
                    p = archive/f"prompt-{a}"/f"U{arm}.npz"
                    if p.exists():
                        with np.load(p, allow_pickle=False) as payload:
                            raw = np.unpackbits(payload["native_mask"], count=int(np.prod(ref.shape))).reshape(ref.shape)
                    else:
                        # No result file only when the actual work prompt was empty.
                        if predictions[a-1]["arms"][arm-1]["status"] != "empty_work_prompt":
                            raise ValueError("Expected formal per-instance result")
                        raw = np.zeros(ref.shape, dtype=bool)
                    scores.append(compare(raw > 0, target_one, ref.affine))
                proxy_metrics[group].append({"history_instance":a,"target_instance":b,"arms":scores,
                    "target_volume_mm3":record["visits"][j]["instances"][b-1]["volume_mm3"]})
        for item in diagnostic["rows"]:
            if (item["historical"], item["followup"]) != (historical, current):
                continue
            a,b = item["historical_id"], item["followup_id"]
            old_mask, truth = previous_gt == a, target == b
            fixed = official_roi(torch.from_numpy(prepare_prompt(truth, ref, prep, plans, config)))
            if fixed is None:
                # Preserve a deterministic native GT-center ROI when the lesion
                # disappears in working-space label resampling.
                from .unet_protocol import spatial_map
                inv = np.linalg.inv(spatial_map(ref, prep, plans))
                world = nib.affines.apply_affine(ref.affine, np.argwhere(truth).mean(axis=0))
                center = np.rint(nib.affines.apply_affine(inv, world)).astype(int)
                seed = np.zeros(tuple(prep.image.shape[1:]), dtype=np.uint8)
                seed[tuple(np.clip(center,0,np.asarray(seed.shape)-1))] = 1
                fixed = official_roi(torch.from_numpy(seed))
            native = archive/f"prompt-{a}"/"U0.npz"
            with np.load(native,allow_pickle=False) as f:
                control = np.unpackbits(f["native_mask"],count=int(np.prod(ref.shape))).reshape(ref.shape) > 0
            folder = archive/f"diagnostic-{a}-{b}"
            folder.mkdir()
            transforms = (control, np.asarray(item["r4"]), np.asarray(item["r7"]))
            scored = diagnostics(item, (old_ref,old_prep,old_mask), (ref,prep,truth), fixed, transforms,
                                  model, plans, config, labels, folder, device)
            diag_results.append({"reference_group":item["reference_group"], "index":item["stable_id"],
                                 "volume_mm3":item["current_volume_mm3"], "conditions":scored})
        signal["peak_sample_rss_bytes"] = max(signal["peak_sample_rss_bytes"], psutil.Process().memory_info().rss)
        metrics.append({"arms":union_stats, "instance_status":predictions,
                        "proxy":proxy_metrics, "diagnostics":diag_results})
        (archive/"space.json").write_text(json.dumps({"properties":prep.properties, "native_affine":ref.affine.tolist()},
                                                      default=lambda value: value.tolist(), allow_nan=False))
        previous, previous_gt = (ref, prep), target
    return {"source_sha": package["source_sha"], "config_sha256": package["config_sha256"],
            "freeze_sha256": package["freeze_sha256"], "index":job["index"], "pairs":metrics,
            "exams":len(job["visits"]), "common":job["common"], "lineage":lineage,
            "seconds":time.monotonic()-started, "download_seconds":images_ready-started, **signal}


def main():
    import torch
    package = json.loads(Path(sys.argv[1]).read_text())
    device = torch.device("cuda:"+sys.argv[3])
    weights = Path(sys.argv[4])
    package["weights_directory"] = str(weights)
    if torch.cuda.device_count() != 2 or any("T4" not in torch.cuda.get_device_name(i) for i in range(2)):
        raise ValueError("Expected free dual-T4 GPU")
    deadline = min(time.time()+package["session_seconds"]-240, package["expires"]-240)
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    print(json.dumps({"event":"gpu_allocated","device":str(device),"count":2}),flush=True)
    resident = frozen_unet(weights, device)
    signal = weights.parent/"equivalence-pass"
    if package["smoke"] and device.index == 0:
        with tempfile.TemporaryDirectory(dir="/kaggle/working") as folder:
            path = Path(folder)
            details = study_case(package["smoke"][0], package, resident, device, path, smoke=True)
            (path/"out"/"report.json").write_text(json.dumps(details))
            digest = publish(path/"out", package["smoke"][0]["output"])
            signal.touch()
            print(json.dumps({"event":"equivalence_pass", "archive_sha256":digest,
                              **details["equivalence"]}), flush=True)
    elif package["smoke"]:
        while not signal.exists():
            if time.time()+240 >= deadline:
                raise TimeoutError("Equivalence receipt unavailable")
            time.sleep(2)
    claims = weights.parent/"claims"
    claims.mkdir(exist_ok=True)
    for job in package["formal"]:
        if time.time()+240 >= deadline:
            break
        try:
            (claims/str(job["index"])).touch(exist_ok=False)
        except FileExistsError:
            continue
        sample, stop = [], Event()
        monitor = Thread(target=sample_device, args=(device, stop, sample), daemon=True)
        monitor.start()
        torch.cuda.reset_peak_memory_stats(device)
        with tempfile.TemporaryDirectory(dir="/kaggle/working") as folder:
            path = Path(folder)
            try:
                report = study_case(job,package,resident,device,path)
            finally:
                stop.set()
                monitor.join(timeout=15)
            report.update(device=str(device), gpu_telemetry=sample,
                max_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),
                max_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device))
            (path/"out"/"report.json").write_text(json.dumps(report,default=json_scalar,allow_nan=False))
            archive = publish(path/"out",job["output"])
            print(json.dumps({"event":"formal_readback", "device":str(device), "pairs":len(report["pairs"]),
                              "forwards":report["forwards"], "seconds":report["seconds"], "sha256":archive}),flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        import traceback
        for frame in traceback.extract_tb(exc.__traceback__):
            print(f"{Path(frame.filename).name}:{frame.lineno} in {frame.name}", file=sys.stderr)
        print(type(exc).__name__, file=sys.stderr)
        sys.exit(1)
