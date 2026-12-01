"""Freeze Train-only reference rules and summarize the separately scored reference sets."""
from collections import Counter
import json
import os

from cloud.storage import connect
from experiments.lesionlocator_benchmark.baseline import save_once
from .reference import CONFIG, CONFIG_SHA, calibration, extended, prefix, read_private, records


def summarize(inventories, freezes):
    coverage = Counter()
    strata = Counter()
    for patient in inventories:
        by_exam = {visit["exam"]: visit for visit in patient["visits"]}
        coverage.update(patients=1, visits=len(by_exam), pairs=len(patient["pairs"]))
        strict_patient, strict_pairs = 0, 0
        primary_patient = 0
        for pair, grid in records([patient]):
            old = by_exam[pair["historical"]]["instances"]
            new = by_exam[pair["followup"]]["instances"]
            strict = pair["strict"]
            strict_patient += len(strict)
            strict_pairs += bool(strict)
            values = {q: extended(pair, grid, freeze) for q, freeze in freezes.items()}
            primary = values[str(CONFIG["primary_percentile"])]
            primary_patient += len(primary)
            coverage.update(historical_instances=len(old), target_instances=len(new),
                            gt_empty_followups=not new, strict=len(strict),
                            unresolved_historical=len(old) - len(strict) - len(primary),
                            unresolved_current=len(new) - len(strict) - len(primary),
                            native_overlap_ambiguous_historical=len(pair["ambiguous_historical"]),
                            native_overlap_ambiguous_current=len(pair["ambiguous_current"]))
            coverage.update({f"extended_only_p{q}": len(value) for q, value in values.items()})
            for name, anchors in (("strict", strict), ("extended_only", primary)):
                for a, b, *_ in anchors:
                    size = new[b - 1]["volume_mm3"]
                    group = "lt100" if size < 100 else "100_to_lt1000" if size < 1000 else "ge1000"
                    strata.update([f"{name}_{group}"])
                    if size <= 10:
                        strata.update([f"{name}_le10"])
                    if size < 27:
                        strata.update([f"{name}_lt27"])
                    ratio = size / old[a - 1]["volume_mm3"]
                    if ratio >= 2:
                        strata.update([f"{name}_volume_at_least_doubled"])
                    if ratio <= .5:
                        strata.update([f"{name}_volume_at_least_halved"])
        coverage.update(strict_patients=bool(strict_patient), strict_pairs=strict_pairs,
                        patients_with_extended_only=bool(primary_patient))
    return {"coverage": coverage, "matched_target_volume_strata": strata}


def run():
    source = os.environ["NOVO_SOURCE_SHA"]
    root = prefix(source)
    client, bucket = connect(output=True)
    if bucket != "novo-nordisk-pbl-outputs":
        raise ValueError("Expected private output bucket")
    inventories, hashes = {}, {}
    for split, (patients, visits, pairs) in CONFIG["coverage"].items():
        inventories[split], hashes[split] = [], []
        for index in range(patients):
            key = f"{root}/{split}/patient-{index:03}.json"
            record, sha = read_private(client, bucket, key)
            if (record["source"], record["partition"], record["config_sha256"]) != (source, split, CONFIG_SHA):
                raise ValueError("Inventory identity differs from freeze")
            inventories[split].append(record)
            hashes[split].append(sha)
        cohort = inventories[split]
        if len({r["patient"] for r in cohort}) != patients or sum(len(r["visits"]) for r in cohort) != visits or sum(
                len(r["pairs"]) for r in cohort) != pairs:
            raise ValueError("Incomplete or duplicated patient inventory")
    if {r["patient"] for r in inventories["train"]} & {r["patient"] for r in inventories["validation"]}:
        raise ValueError("Patient leakage")
    freezes = calibration(inventories["train"], hashes["train"])
    save_once(client, bucket, f"{root}/extended-freeze.json", freezes)
    for split, cohort in inventories.items():
        for index, patient in enumerate(cohort):
            refs = [{"historical": pair["historical"], "followup": pair["followup"],
                     "strict": pair["strict"], "extended_only": {q: extended(pair, grid, freeze)
                     for q, freeze in freezes.items()}} for pair, grid in records([patient])]
            save_once(client, bucket, f"{root}/{split}/references-{index:03}.json",
                      {"patient_inventory_sha256": hashes[split][index], "references": refs})
    receipt = {"source_sha": source, "config_sha256": CONFIG_SHA, "complete": True,
               "summary": {split: summarize(cohort, freezes) for split, cohort in inventories.items()}}
    save_once(client, bucket, f"{root}/summary.json", receipt)
    print(json.dumps(receipt, allow_nan=False))


if __name__ == "__main__":
    run()
