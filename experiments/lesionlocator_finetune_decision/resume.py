"""Validate immutable study receipts and resume the incomplete CPU queues."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os

from cloud.storage import connect
from experiments.lesionlocator_benchmark.baseline import save_once
from .oracle_stage import patient_oracles, s2_design, summarize
from .reference import CONFIG, CONFIG_SHA, prefix, read_private

E0 = "4978e72b91712b19716fcaf91232c097807934b3"
E0_ASSESSMENT = "93da387d9d3e8a31f619399368a9259ebace1cdf"
E1_PILOT = E0_ASSESSMENT
E1_PRIOR = "34c667c610028e1ea24df3b908912500b5216897"
E2_PILOT = "79956c75ce3dbd3237ffb6c7d2eb4b3ce6e77b40"


def read_optional(client, bucket, key):
    try:
        return read_private(client, bucket, key)
    except client.exceptions.NoSuchKey:
        return None


def root(revision):
    return prefix(revision).removesuffix("/E0")


def read_e0(client, bucket):
    summary, digest = read_private(client, bucket, prefix(E0) + "/summary.json")
    if (summary["source_sha"], summary["assessment_source_sha"], summary["config_sha256"], summary["complete"]) != (
            E0, E0_ASSESSMENT, CONFIG_SHA, True):
        raise ValueError("Unexpected E0 summary identity")
    for split, coverage in CONFIG["coverage"].items():
        if [summary["summary"][split]["coverage"][i] for i in ("patients", "visits", "pairs")] != coverage:
            raise ValueError("Unexpected E0 coverage")
    if summary["historical_strict_consistency"]["common_identity_proxies"] != 234:
        raise ValueError("Unexpected historical Strict proxy denominator")
    return summary, digest


def inventory(client, bucket, split, index):
    record, digest = read_private(client, bucket, f"{prefix(E0)}/{split}/patient-{index:03}.json")
    if (record["source"], record["partition"], record["config_sha256"]) != (E0, split, CONFIG_SHA):
        raise ValueError("Unexpected E0 patient identity")
    return record, digest


def selection(client, bucket, split, first, stop):
    if split == "validation":
        return {i: None for i in range(first, stop)}
    if (first, stop) != (0, 12):
        raise ValueError("Expected the frozen 12-slot Train range")
    with ThreadPoolExecutor(max_workers=5) as workers:
        return s2_design(list(workers.map(lambda i: inventory(client, bucket, "train", i)[0], range(210))))


def oracle_key(revision, split, refs, index):
    return f"{root(revision)}/E1/{split}/{refs}/patient-{index:03}.json"


def prior_oracle(client, bucket, split, refs, index, patient, digest, only_pair, source=None):
    source = source or os.environ["NOVO_SOURCE_SHA"]
    revisions = [source, E1_PRIOR]
    if split == "validation" and refs == "strict" and index < 3:
        revisions.append(E1_PILOT)
    expected_pairs = patient["pairs"] if only_pair is None else [patient["pairs"][only_pair]]
    for revision in dict.fromkeys(revisions):
        item = read_optional(client, bucket, oracle_key(revision, split, refs, index))
        if item is None:
            continue
        receipt, sha = item
        if (receipt["source_sha"], receipt["e0_source_sha"], receipt["config_sha256"], receipt["patient_sha256"],
            receipt["patient"]) != (revision, E0, CONFIG_SHA, digest, patient["patient"]):
            raise ValueError("E1 receipt provenance disagreement")
        identity = lambda rows: [(p["historical"], p["followup"]) for p in rows]
        if identity(receipt["pairs"]) != identity(expected_pairs):
            raise ValueError("E1 pair coverage disagreement")
        # Verify the number and IDs against the accepted private reference set.
        if refs == "strict":
            targets = expected_pairs
        else:
            marker, _ = read_private(client, bucket, f"{prefix(E0)}/{split}/references-{index:03}.json")
            if marker["patient_inventory_sha256"] != digest:
                raise ValueError("E1 reference does not match inventory")
            targets = marker["references"] if only_pair is None else [marker["references"][only_pair]]
        for result, target in zip(receipt["pairs"], targets, strict=True):
            references = target["strict"] if refs == "strict" else target["extended_only"]["95"]
            found = [(r["historical_instance"], r["followup_instance"]) for r in result["results"]]
            if found != [(r[0], r[1]) for r in references] or result["reference_instances"] != len(found):
                raise ValueError("E1 lesion ID or denominator disagreement")
        return receipt, sha
    return None


def batch(client, bucket, split, refs, first, stop, execute=True):
    slots = selection(client, bucket, split, first, stop)
    count = Counter()
    source = os.environ["NOVO_SOURCE_SHA"]
    for i, only_pair in slots.items():
        record, digest = inventory(client, bucket, split, i)
        previous = prior_oracle(client, bucket, split, refs, i, record, digest, only_pair)
        if previous:
            count["reused"] += 1
            continue
        if not execute:
            count["pending"] += 1
            continue
        if refs == "strict":
            reference = record["pairs"]
        else:
            marker, _ = read_private(client, bucket, f"{prefix(E0)}/{split}/references-{i:03}.json")
            if marker["patient_inventory_sha256"] != digest:
                raise ValueError("E1 reference does not match inventory")
            reference = marker["references"]
        pairs = list(patient_oracles(record, reference, only_pair, refs))
        payload = {"source_sha": source, "e0_source_sha": E0, "config_sha256": CONFIG_SHA,
                   "patient_sha256": digest, "patient": record["patient"], "pairs": pairs}
        save_once(client, bucket, oracle_key(source, split, refs, i), payload)
        count["computed"] += 1
    return dict(count)


def geometry_existing(client, bucket, index, extra=None):
    source = os.environ["NOVO_SOURCE_SHA"]
    patient, digest = inventory(client, bucket, "validation", index)
    for revision in dict.fromkeys(filter(None, (source, extra, E2_PILOT))):
        item = read_optional(client, bucket, f"{root(revision)}/E2/geometry/patient-{index:03}.json")
        if item is None:
            continue
        receipt, sha = item
        if (receipt["source_sha"], receipt["config_sha256"], receipt["e0_sha256"]) != (revision, CONFIG_SHA, digest):
            raise ValueError("E2 receipt provenance disagreement")
        identities = lambda rows: [(p["historical"], p["followup"]) for p in rows]
        if identities(receipt["pairs"]) != identities(patient["pairs"]):
            raise ValueError("E2 pair identity disagreement")
        return receipt, sha
    return None


def geometry_batch(client, bucket, first, stop):
    from .geometry_stage import run

    missing = [i for i in range(first, stop) if geometry_existing(client, bucket, i) is None]
    if missing:
        run(first, stop, E0, select=missing)
    print(json.dumps({"E2_reused": stop - first - len(missing), "E2_computed": len(missing)}, sort_keys=True))


def aggregation(client, bucket):
    _, e0_sha = read_e0(client, bucket)
    source = os.environ["NOVO_SOURCE_SHA"]
    groups, lineage = {}, {}
    for split, stop in [("validation", 45), ("train", 12)]:
        slots = selection(client, bucket, split, 0, stop)
        for refs in ("strict", "extended_only"):
            patients = []
            key = f"{split}_{refs}"
            lineage[key] = []
            for i, only in slots.items():
                record, digest = inventory(client, bucket, split, i)
                got = prior_oracle(client, bucket, split, refs, i, record, digest, only)
                if got is None:
                    raise ValueError("E1 aggregation requires complete checksummed input")
                value, sha = got
                patients.append(value)
                lineage[key].append({"sha256": sha, "source_sha": value["source_sha"]})
            n = sum(len(row["pairs"]) for row in patients)
            if len({r["patient"] for r in patients}) != stop or n != (114 if split == "validation" else 12):
                raise ValueError("E1 cohort coverage mismatch")
            groups[key] = {"patients": stop, "pairs": n, **summarize(patients)}
    if groups["validation_strict"]["instances"] != 335 or groups["validation_extended_only"]["instances"] != 18:
        raise ValueError("E1 reference counts differ from verified E0")
    payload = {"source_sha": source, "config_sha256": CONFIG_SHA, "e0_summary_sha256": e0_sha,
               "complete": True, "groups": groups}
    save_once(client, bucket, root(source)+"/E1/summary.json", {**payload, "checked_sources": lineage})
    print(json.dumps(payload, allow_nan=False))


def audit(client, bucket):
    summary, digest = read_e0(client, bucket)
    work = {}
    for split, stop in (("train", 12), ("validation", 45)):
        for refs in ("strict", "extended_only"):
            work[f"{split}_{refs}"] = batch(client, bucket, split, refs, 0, stop, execute=False)
    work["geometry"] = {"reused": sum(geometry_existing(client, bucket, i) is not None for i in range(45))}
    result = {"e0_summary_sha256": digest, "e0_coverage": {
              name: item["coverage"] for name, item in summary["summary"].items()}, "E1_E2_coverage": work}
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("audit", "aggregate", "geometry", "batch"):
        child = commands.add_parser(action)
        if action == "batch":
            child.add_argument("split", choices=("train", "validation"))
            child.add_argument("reference", choices=("strict", "extended_only"))
        if action in {"batch", "geometry"}:
            child.add_argument("first", type=int)
            child.add_argument("stop", type=int)
    args = parser.parse_args()
    client, bucket = connect(output=True)
    if bucket != "novo-nordisk-pbl-outputs":
        raise ValueError("Expected private outputs bucket")
    read_e0(client, bucket)
    if args.action == "audit":
        audit(client, bucket)
    elif args.action == "aggregate":
        aggregation(client, bucket)
    elif args.action == "geometry":
        if not 0 <= args.first < args.stop <= 45:
            parser.error("Invalid Validation range")
        geometry_batch(client, bucket, args.first, args.stop)
    else:
        stop = 12 if args.split == "train" else 45
        if not 0 <= args.first < args.stop <= stop:
            parser.error("Invalid E1 queue bounds")
        print(json.dumps(batch(client, bucket, args.split, args.reference, args.first, args.stop)))
