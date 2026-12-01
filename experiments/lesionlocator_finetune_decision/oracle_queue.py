"""Bounded independent E1 queue and aggregation from verified E0 receipts."""
import argparse
import json
import os
import time

from cloud.storage import connect
from experiments.lesionlocator_benchmark.baseline import save_once
from .oracle_stage import run, s2_design, summarize
from .reference import CONFIG, CONFIG_SHA, prefix, read_private


def listed(client, bucket, prefix):
    return {item["Key"] for page in client.get_paginator("list_objects_v2").paginate(
        Bucket=bucket, Prefix=prefix) for item in page.get("Contents", ())}


def wait_for(client, bucket, parent, required, wait_seconds):
    deadline = time.monotonic() + wait_seconds
    while True:
        missing = required - listed(client, bucket, parent)
        if not missing:
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Required receipts unavailable ({len(missing)})")
        time.sleep(min(60, max(1, deadline - time.monotonic())))


def batch(split, first, stop, refs, e0, wait):
    client, bucket = connect(output=True)
    base = prefix(e0)
    if split == "validation" and refs == "strict":
        required = {f"{base}/{split}/patient-{i:03}.json" for i in range(first, stop)}
    else:
        required = {f"{base}/summary.json"}
    wait_for(client, bucket, base + "/", required, wait)
    run(split, first, stop, e0, refs)


def aggregate(e0, pilot, wait):
    source = os.environ["NOVO_SOURCE_SHA"]
    client, bucket = connect(output=True)
    root = prefix(source).removesuffix("/E0")
    inventory = prefix(e0)
    wait_for(client, bucket, inventory + "/", {f"{inventory}/summary.json"}, wait)
    cohort = [read_private(client, bucket, f"{inventory}/train/patient-{i:03}.json")[0]
              for i in range(CONFIG["coverage"]["train"][0])]
    train_slots = sorted(s2_design(cohort))
    groups = {"train": train_slots, "validation": range(45)}
    queues = {}
    for split, slots in groups.items():
        for refs in ("strict", "extended_only"):
            queue = []
            for i in slots:
                revision = pilot if split == "validation" and refs == "strict" and i < 3 else source
                location = prefix(revision).removesuffix("/E0")
                key = f"{location}/E1/{split}/{refs}/patient-{i:03}.json"
                queue.append((revision, key))
            queues[f"{split}_{refs}"] = queue
    needed = {key for queue in queues.values() for _, key in queue}
    shared = root.split(f"/{source}/", 1)[0] + "/"
    wait_for(client, bucket, shared, needed, wait)
    results = {}
    for tag, items in queues.items():
        patients = []
        for revision, key in items:
            rec, _ = read_private(client, bucket, key)
            if (rec["source_sha"], rec["e0_source_sha"], rec["config_sha256"]) != (revision, e0, CONFIG_SHA):
                raise ValueError("Oracle output provenance differs from the queue")
            patients.append(rec)
        if len({row["patient"] for row in patients}) != len(items):
            raise ValueError("Oracle patient coverage contains a duplicate")
        pairs = sum(len(row["pairs"]) for row in patients)
        if pairs != (12 if tag.startswith("train") else 114):
            raise ValueError("Oracle pair denominator disagrees with frozen queue")
        results[tag] = {"patients": len(patients), "pairs": pairs,
                        **summarize(patients)}
    record = {"source_sha": source, "pilot_source_sha": pilot, "e0_source_sha": e0, "config_sha256": CONFIG_SHA,
              "complete": True, "groups": results}
    save_once(client, bucket, f"{root}/E1/summary.json", record)
    print(json.dumps(record, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    job = commands.add_parser("batch")
    job.add_argument("split", choices=("train", "validation"))
    job.add_argument("first", type=int)
    job.add_argument("stop", type=int)
    job.add_argument("refs", choices=("strict", "extended_only"))
    job.add_argument("e0")
    end = commands.add_parser("aggregate")
    end.add_argument("e0")
    end.add_argument("pilot")
    for command in (job, end):
        command.add_argument("--wait", type=int, default=0)
    a = parser.parse_args()
    if not 0 <= a.wait <= 1200:
        parser.error("Wait bounded to twenty minutes")
    if a.mode == "batch":
        if not 0 <= a.first < a.stop <= (12 if a.split == "train" else 45):
            parser.error("Invalid frozen queue range")
        batch(a.split, a.first, a.stop, a.refs, a.e0, a.wait)
    else:
        aggregate(a.e0, a.pilot, a.wait)
