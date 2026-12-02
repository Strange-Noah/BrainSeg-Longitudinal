"""Compute physical identity controls and pair them with archived adapted Warp."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

from cloud.storage import connect, verify
from experiments.lesionlocator_benchmark import assets, baseline
from experiments.lesionlocator_benchmark.final_report import BASELINE, L0_CONFIG, ROOT
from research.dataset import Dataset
from .reference import CONFIG, CONFIG_SHA, prefix, read_private

ADAPTED_SOURCE = "b80e4babeaae14dfcdab5f3a5370d8d6fe51ef29"
ADAPTED_INTENSITY = "1af312b491abd49183e53f356af655dd06b45bc470978cdf5ba30c6c2840d4db"
ASSET_ROOT = "novo-nordisk/experiments/lesionlocator-bmets/adaptation/v1/spatial"


def warp_rows(archive, index, shape, affine, truth, references, roster):
    import nibabel as nib
    import numpy as np

    directory = f"pair-{index}/L1/"
    windows, result = None, {}
    lookup = {item.name: item for item in archive.getmembers() if item.name.startswith(directory)}
    for instance in roster:
        prefix = directory + f"component-{instance}/"
        trace_member = lookup.get(prefix + "trace.json")
        if trace_member is not None:
            trace = json.load(archive.extractfile(trace_member))
            if "T2" in trace:
                present = (trace["T2"]["history"], trace["T2"]["followup"])
                if windows is not None and windows != present:
                    raise ValueError("Paired Warp windows are not constant across historical prompts")
                windows = present
        mask_member = lookup.get(prefix + "warp.nii.gz")
        if mask_member is None:
            result[instance] = {"status": "no_archived_warp", "reference": {}}
            continue
        with tempfile.NamedTemporaryFile(suffix=".nii.gz") as path:
            path.write(archive.extractfile(mask_member).read())
            path.flush()
            native = nib.load(path.name)
            if native.shape != tuple(shape) or not np.allclose(native.affine, affine, atol=1e-4, rtol=0):
                raise ValueError("Archived Warp native geometry mismatch")
            mask = np.asarray(native.dataobj) > 0
        n = int(mask.sum())
        row = {"status": "nonempty" if n else "empty", "voxels": n, "reference": {}}
        for label, pairs in references.items():
            targets = [b for a,b,*_ in pairs if a == instance]
            if targets:
                label_mask = truth == targets[0]
                row["reference"][label] = 2 * int(np.count_nonzero(mask & label_mask)) / (n + int(label_mask.sum()))
        result[instance] = row
    return windows, result


def worker(folder):
    import nibabel as nib
    import numpy as np
    import torch
    from lesionlocator.utilities.plans_handling.plans_handler import PlansManager
    from research.geometry import mask_geometry
    from .geometry_controls import run_pair, score_arms

    torch.set_num_threads(2)
    manifest = json.loads((folder/"job.json").read_text())
    plans = PlansManager(json.loads((folder/"plans.json").read_text()))
    config = plans.get_configuration("3d_fullres")
    data = json.loads((folder/"dataset.json").read_text())
    if tuple(config.spacing) != tuple(CONFIG["work_spacing_mm"]):
        raise ValueError("Adapted spacing mismatch")
    packed = manifest["patient"]
    accepted = manifest["baseline"]
    visits = []
    for row, files in zip(packed["visits"], manifest["staged"], strict=True):
        ref, seg = map(nib.load, files)
        mask_geometry(seg, ref, row["exam"])
        visits.append((ref, baseline.instances(np.asarray(seg.dataobj)), files[0]))
    results = []
    with tarfile.open(folder/"previous-warp.tar.gz", "r:gz") as archive:
        report = json.load(archive.extractfile("report.json"))
        if report["source_sha"] != ADAPTED_SOURCE or report["plans_sha256"] != CONFIG["plans_sha256"]:
            raise ValueError("Archived adapted Warp provenance mismatch")
        for j, (old, new) in enumerate(zip(visits[:-1], visits[1:]), start=1):
            old_image, old_labels, old_path = old
            new_image, new_labels, new_path = new
            pair = packed["pairs"][j-1]
            if accepted["direct_l0"][j-1]["followup"] != pair["followup"]:
                raise ValueError("Accepted native L0 pair mismatch")
            reference = {"strict": pair["strict"]}
            windows, learned = warp_rows(archive, j, new_image.shape, new_image.affine, new_labels,
                                         reference, range(1, int(old_labels.max()) + 1))
            arms, geometry = run_pair(plans, config, data, old_image, new_image, old_labels, new_labels,
                                      old_path, new_path, windows=windows)
            del arms["L0-Native"]  # The paired native L0 metrics come from the accepted archive.
            scores = score_arms(arms, new_labels, (old_labels, old_image.affine), new_image.affine, reference)
            scores["L0-Native"] = accepted["direct_l0"][j-1]
            results.append({"historical": pair["historical"], "followup": pair["followup"],
                            "controls": scores, "L1-Warp_instances": learned, "geometry": geometry})
    (folder/"result.json").write_text(json.dumps(results, default=baseline.json_scalar, allow_nan=False))


def run(first, stop, e0_source, select=None):
    source = os.environ["NOVO_SOURCE_SHA"]
    prepared = prefix(e0_source)
    out_key = prefix(source).removesuffix("/E0") + "/E2/geometry"
    reader, canonical = connect()
    writer, outputs = connect(output=True)
    if (canonical, outputs) != ("novo-nordisk-pbl", "novo-nordisk-pbl-outputs"):
        raise ValueError("Expected private project buckets")
    split_config = sha256(json.dumps(L0_CONFIG, sort_keys=True).encode()).hexdigest()
    baseline_root = f"{ROOT}/{CONFIG['manifest_sha256']}/{BASELINE}/{split_config}"
    plans_id = CONFIG["plans_sha256"]
    archive_root = f"{ROOT}/adapted/{plans_id}/{ADAPTED_SOURCE}/formal"
    with tempfile.TemporaryDirectory(prefix="lesion-geometry-once-") as directory:
        root = Path(directory)
        canonical_file = root/"manifest"
        reader.download_file(canonical, baseline.MANIFEST_KEY, str(canonical_file))
        ds = Dataset(canonical_file, baseline.SPLIT, root/"raw", partition="validation")
        with (root/"plans.json").open("xb") as path:
            verify(writer, outputs, f"{ASSET_ROOT}/{ADAPTED_INTENSITY}/combined-{plans_id}.json", plans_id, path)
        publication, _ = read_private(writer, outputs, assets.PREFIX+"/runtime.json")
        if publication["dataset_sha256"] != "ffd564559cce4b82338dd224683341528331a7944fb87888c62ff0a97b79f61d":
            raise ValueError("Official dataset definition differs from adapted freeze")
        with (root/"dataset.json").open("xb") as path:
            verify(writer, outputs, f"{assets.PREFIX}/{assets.MEMBERS[0]}", publication["dataset_sha256"], path)
        for i in range(first, stop) if select is None else select:
            patient, e0_digest = read_private(writer, outputs, f"{prepared}/validation/patient-{i:03}.json")
            accepted, _ = read_private(writer, outputs, f"{baseline_root}/patient-{i:02}.json")
            archive_key = f"{archive_root}/unit-{i:02}.tar.gz"
            receipt = writer.get_object(Bucket=outputs, Key=archive_key+".receipt.json")
            with receipt["Body"] as stream:
                metadata = json.load(stream)
            with (root/"previous-warp.tar.gz").open("wb") as path:
                verify(writer, outputs, archive_key, metadata["sha256"], path)
            files = [[str(ds.fetch(visit["source"][field])) for field in ("t1c_path", "labels_path")]
                     for visit in patient["visits"]]
            (root/"job.json").write_text(json.dumps({"patient": patient, "baseline": accepted, "staged": files}))
            clean = {"PATH": os.defpath, "HOME": directory, "CUDA_VISIBLE_DEVICES": "", "PYTHONNOUSERSITE": "1",
                     "PYTHONPATH": str(Path(__file__).resolve().parents[2])}
            subprocess.run([sys.executable, "-m", "experiments.lesionlocator_finetune_decision.geometry_stage",
                            "--worker", str(root)], cwd=root, env=clean, check=True, timeout=1200,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            result = json.loads((root/"result.json").read_text())
            baseline.save_once(writer, outputs, f"{out_key}/patient-{i:03}.json",
                               {"source_sha": source, "config_sha256": CONFIG_SHA, "e0_sha256": e0_digest,
                                "adapted_archive_sha256": metadata["sha256"], "pairs": result})
            for raw in ds.cache.iterdir():
                raw.unlink()
            print(json.dumps({"patient_index": i, "pairs": len(result), "r2_readback": True}), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--worker", type=Path)
    cli.add_argument("--first", type=int)
    cli.add_argument("--stop", type=int)
    cli.add_argument("--e0-source")
    args = cli.parse_args()
    if args.worker is not None:
        worker(args.worker)
    elif args.first is not None and args.stop is not None and 0 <= args.first < args.stop <= 45:
        run(args.first, args.stop, args.e0_source)
    else:
        cli.error("Expected bounded validation slot range")
