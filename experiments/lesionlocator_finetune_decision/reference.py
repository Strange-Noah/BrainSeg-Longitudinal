"""Native label-3 instance inventory and Train-only reference calibration."""
import argparse
import base64
from collections import Counter
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import tempfile
import zlib

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from cloud.storage import connect
from experiments.lesionlocator_benchmark import baseline
from research.dataset import Dataset

CONFIG_PATH = Path(__file__).with_name("CONFIG.json")
CONFIG = json.loads(CONFIG_PATH.read_text())
CONFIG_SHA = hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest()


def prefix(source):
    if not re.fullmatch("[0-9a-f]{40}", source):
        raise ValueError("Full source SHA required")
    return "/".join(("novo-nordisk/experiments/lesionlocator-finetune-decision",
                     CONFIG["manifest_sha256"], CONFIG["split_sha256"], source, CONFIG_SHA, "E0"))


def pack_visit(labels, rows, affine):
    for row, box in zip(rows, ndimage.find_objects(labels), strict=True):
        mask = labels[box] == row["instance"]
        packed = np.packbits(mask.ravel())
        row["mask_packbits_zlib_base64"] = base64.b64encode(zlib.compress(packed)).decode()
        corners = itertools.product(*[(axis.start - .5, axis.stop - .5) for axis in box])
        points = np.asarray(list(corners)) @ affine[:3, :3].T + affine[:3, 3]
        row["bbox_world_mm"] = [points.min(axis=0).tolist(), points.max(axis=0).tolist()]
        row["nearest"] = None
        others = [item for item in rows if item is not row]
        if others:
            center = np.asarray(row["centroid_mm"])
            nearest, distance = min(((item["instance"], float(np.linalg.norm(center-item["centroid_mm"])))
                                     for item in others), key=lambda item: (item[1], item[0]))
            row["nearest"] = {"instance": nearest, "centroid_distance_mm": distance}


def native_pair(old, new, old_labels, new_labels, old_image, new_image):
    same_grid = (old_labels.shape == new_labels.shape
                 and np.allclose(old_image.affine, new_image.affine, atol=1e-4, rtol=0))
    moved = baseline.propagate(old_labels, old_image.affine, new_image)
    overlaps = baseline.overlap_counts(moved, new_labels)
    native = baseline.overlap_counts(old_labels, new_labels) if same_grid else {}
    incoming = Counter(target for targets in native.values() for target in targets)
    moved_counts = np.bincount(moved.ravel(), minlength=len(old["instances"]) + 1)
    strict = [(int(a), int(b)) for a, targets in native.items() if len(targets) == 1
              for b in targets if incoming[b] == 1]
    return {"historical": old["exam"], "followup": new["exam"], "same_grid": same_grid,
            "strict": sorted(strict), "l0_overlap_voxels": overlaps,
            "l0_voxels": moved_counts[1:].tolist(),
            "ambiguous_historical": sorted(a for a, targets in native.items() if len(targets) > 1),
            "ambiguous_current": sorted(b for b, count in incoming.items() if count > 1)}


def patient_inventory(ds, group):
    prior = None
    visits, pairs = [], []
    for row in group:
        image, labels, warnings, origin = baseline.load_visit(ds, row)
        components = baseline.describe(labels, image.affine)
        pack_visit(labels, components, image.affine)
        visit = dict(exam=row["exam_id"], instances=components, affine=image.affine.tolist(),
                     shape=image.shape, spacing=image.header.get_zooms()[:3],
                     source=origin, warnings=warnings)
        if prior is not None:
            older, old_image, old_labels = prior
            pairs.append(native_pair(older, visit, old_labels, labels, old_image, image))
        visits.append(visit)
        prior = visit, image, labels
    return {"patient": group[0]["patient_id"], "visits": visits, "pairs": pairs}


def feature_grid(old, new, pair):
    a, b = old["instances"], new["instances"]
    values = np.zeros((len(a), len(b), 3), dtype=np.float64)
    for i, h in enumerate(a):
        overlaps = pair["l0_overlap_voxels"].get(str(i + 1), {})
        for j, t in enumerate(b):
            overlap = overlaps.get(str(j + 1), 0)
            union = pair["l0_voxels"][i] + t["voxels"] - overlap
            values[i, j] = (np.linalg.norm(np.subtract(h["centroid_mm"], t["centroid_mm"])),
                            abs(np.log(t["volume_mm3"] / h["volume_mm3"])),
                            1 - overlap / union)
    return values


def records(inventories):
    for record in inventories:
        by_exam = {row["exam"]: row for row in record["visits"]}
        for pair in record["pairs"]:
            yield pair, feature_grid(by_exam[pair["historical"]], by_exam[pair["followup"]], pair)


def calibration(train, masks):
    items = list(records(train))
    anchors = [values[a - 1, b - 1, :2] for pair, values in items for a, b in pair["strict"]]
    if not anchors:
        raise ValueError("Train has no Strict anchors")
    scales = np.maximum(np.percentile(anchors, CONFIG["primary_percentile"], axis=0),
                        [min(CONFIG["work_spacing_mm"]), 1e-6])
    output = {}
    for quantile in CONFIG["extended_percentiles"]:
        limits = np.percentile(anchors, quantile, axis=0)
        margins = []
        for pair, values in items:
            cost = (values * np.r_[1 / scales, 1]).mean(axis=2)
            eligible = (values[:, :, :2] <= limits).all(axis=2)
            for a, b in pair["strict"]:
                i, j = a - 1, b - 1
                if not eligible[i, j]:
                    continue
                row = np.flatnonzero(eligible[i] & (np.arange(cost.shape[1]) != j))
                col = np.flatnonzero(eligible[:, j] & (np.arange(cost.shape[0]) != i))
                if len(row) and len(col):
                    advantage = float(min(cost[i, row].min(), cost[col, j].min()) - cost[i, j])
                    if advantage > 0:
                        margins.append(advantage)
        # Ten strictly positive reciprocal margins give the 10th percentile at least one observed tail sample.
        output[str(quantile)] = {"limits": limits.tolist(), "scales": scales.tolist(),
                                "margin": float(np.percentile(margins, CONFIG["margin_percentile"]))
                                if len(margins) >= 10 else None,
                                "positive_anchor_margins": len(margins),
                                "strict_anchors": len(anchors), "train_patient_receipts": masks}
    return output


def extended(pair, values, freeze):
    margin = freeze["margin"]
    if margin is None:
        return []
    old_locked, new_locked = (set(v) for v in zip(*pair["strict"])) if pair["strict"] else (set(), set())
    old = [i for i in range(values.shape[0]) if i + 1 not in old_locked]
    new = [j for j in range(values.shape[1]) if j + 1 not in new_locked]
    if not old or not new:
        return []
    values = values[np.ix_(old, new)]
    valid = (values[:, :, :2] <= freeze["limits"]).all(axis=2)
    cost = (values * np.r_[1 / np.asarray(freeze["scales"]), 1]).mean(axis=2)
    candidate = np.full(cost.shape, np.inf)
    for i, j in zip(*np.nonzero(valid)):
        row = cost[i, valid[i] & (np.arange(len(new)) != j)]
        col = cost[valid[:, j] & (np.arange(len(old)) != i), j]
        if min(row.min(initial=np.inf), col.min(initial=np.inf)) - cost[i, j] >= margin:
            candidate[i, j] = cost[i, j]
    reject = np.full((len(old), len(old)), np.inf)
    np.fill_diagonal(reject, (1 + sum(np.divide(freeze["limits"], freeze["scales"]))) / 3 + 1)
    ii, jj = linear_sum_assignment(np.concatenate((candidate, reject), axis=1))
    return [(old[i] + 1, new[j] + 1, float(candidate[i, j])) for i, j in zip(ii, jj) if j < len(new)]


def read_private(client, bucket, key):
    response = client.get_object(Bucket=bucket, Key=key)
    with response["Body"] as body:
        raw = body.read()
    sha = hashlib.sha256(raw).hexdigest()
    if response["Metadata"].get("sha256") != sha:
        raise ValueError("Private reference checksum mismatch")
    return json.loads(raw), sha


def run(partition, first, stop):
    source = os.environ["NOVO_SOURCE_SHA"]
    root_key = prefix(source)
    reader, bucket = connect()
    writer, output = connect(output=True)
    if (bucket, output) != ("novo-nordisk-pbl", "novo-nordisk-pbl-outputs"):
        raise ValueError("Expected canonical input and private outputs")
    with tempfile.TemporaryDirectory(prefix="lesion-reference-") as directory:
        folder = Path(directory)
        manifest = folder / "manifest.jsonl"
        reader.download_file(bucket, baseline.MANIFEST_KEY, str(manifest))
        ds = Dataset(manifest, baseline.SPLIT, folder / "cache", partition=partition)
        patients = list(baseline.sequences(ds.visits).values())
        if [len(patients), len(ds.visits), sum(len(q) - 1 for q in patients)] != CONFIG["coverage"][partition]:
            raise ValueError("Incomplete partition")
        progress = Counter()
        for i in range(first, stop):
            key = f"{root_key}/{partition}/patient-{i:03}.json"
            try:
                record, _ = read_private(writer, output, key)
                if record["source"] != source or record["patient"] != patients[i][0]["patient_id"]:
                    raise ValueError("Resume identity mismatch")
            except writer.exceptions.NoSuchKey:
                record = patient_inventory(ds, patients[i])
                record.update(source=source, partition=partition, config_sha256=CONFIG_SHA)
                baseline.save_once(writer, output, key, record)
                for path in ds.cache.iterdir():
                    path.unlink()
            progress.update(patients=1, visits=len(record["visits"]), pairs=len(record["pairs"]),
                            strict=sum(len(pair["strict"]) for pair in record["pairs"]))
            print(json.dumps({"through_index": i, **progress, "r2_readback": True}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("partition", choices=CONFIG["coverage"])
    parser.add_argument("first", type=int)
    parser.add_argument("stop", type=int)
    args = parser.parse_args()
    if not 0 <= args.first < args.stop <= CONFIG["coverage"][args.partition][0]:
        parser.error("Expected a nonempty range within the selected partition")
    run(args.partition, args.first, args.stop)
