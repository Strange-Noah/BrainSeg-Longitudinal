"""Sharded execution and aggregation of the unchanged team validation CLI."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

from finetune_ucsd import METRICS, atomic_json, write_csv
from research.evaluate import patient_aggregates
from ucsd_bmets_metseg import ROOT, TEAM


def validation_shards(cases, patients_per_shard=5):
    by_patient = defaultdict(list)
    for case in cases:
        by_patient[case.patient_id].append(case)
    patients = sorted(by_patient)
    return [
        [case for patient in patients[i:i + patients_per_shard] for case in by_patient[patient]]
        for i in range(0, len(patients), patients_per_shard)
    ]


def visit_key(obj):
    return (obj["patient_id"], obj["exam_id"]) if isinstance(obj, dict) else (obj.patient_id, obj.exam_id)


def validate_report(report, cases):
    expected = {visit_key(c) for c in cases}
    actual = {visit_key(r) for r in report["visits"]}
    people = {r["patient_id"] for r in report["patients"]}
    if (report["task"] != "enhancing" or actual != expected
            or len(actual) != len(report["visits"]) or people != {pid for pid, _ in expected}
            or len(people) != len(report["patients"])):
        raise ValueError("The team evaluator output does not cover its assigned validation visits")
    return report


def run_team_shard(table, receipt, cases):
    if not receipt.is_file():
        temp = receipt.with_name(f".{receipt.stem}-{uuid4().hex[:8]}.json")
        cli = (
            "import runpy,sys; "
            "sys.path[:0]=sys.argv[1:3]; del sys.argv[1:3]; "
            "runpy.run_module('research.evaluate_files',run_name='__main__')"
        )
        proc = subprocess.run(
            [sys.executable, "-I", "-B", "-c", cli, str(TEAM), str(ROOT / ".deps"),
             str(table), str(temp), "--task", "enhancing"],
            capture_output=True, text=True,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        if proc.returncode:
            raise RuntimeError(f"Team evaluator failed for {table}: {proc.stderr.strip()}")
        validate_report(json.loads(temp.read_text(encoding="utf-8")), cases)
        temp.replace(receipt)
    return validate_report(json.loads(receipt.read_text(encoding="utf-8")), cases)


def metric_report(rows):
    import numpy as np

    patients = patient_aggregates(rows)
    means = {}
    for metric in METRICS:
        values = [row[metric] for row in patients if row[metric] is not None]
        means[metric] = float(np.mean(values)) if values else None
        means[metric + "_defined_patients"] = len(values)
    return {"task": "enhancing", "visits": rows, "patients": patients, "patient_macro": means}


class TeamEvaluation:
    """Run small patient-grouped evaluations while the GPU processes future visits."""

    def __init__(self, executor: ThreadPoolExecutor, output_by_arm, cases):
        self.executor = executor
        self.outputs = output_by_arm
        self.cases = cases
        self.shards = validation_shards(cases)
        self.futures = {name: {} for name in output_by_arm}
        self.reports = {}

    def enqueue(self, index):
        group = self.shards[index]
        if all(index in pending for pending in self.futures.values()):
            return
        base_rows = [{
            "patient_id": c.patient_id, "exam_id": c.exam_id,
            "truth": str(c.verified_path("seg")), "reference": str(c.paths["T1c"]),
        } for c in group]
        for name, root in self.outputs.items():
            rows = [
                {**r, "prediction": str(root / "predictions" / r["exam_id"] / "seg.nii.gz")}
                for r in base_rows
            ]
            if not all(Path(r["prediction"]).is_file() for r in rows):
                raise ValueError("The team evaluator requires complete native T1c exports")
            part = root / "evaluation_parts"
            part.mkdir(exist_ok=True)
            table = part / f"part_{index:02d}.csv"
            receipt = part / f"part_{index:02d}.json"
            if table.is_file():
                with table.open(encoding="utf-8", newline="") as stream:
                    if list(csv.DictReader(stream)) != rows:
                        raise ValueError(f"Wrong scan inputs in {table}")
            else:
                write_csv(table, rows)
            self.futures[name][index] = self.executor.submit(run_team_shard, table, receipt, group)

    def completed_jobs(self):
        return sum(job.done() for jobs in self.futures.values() for job in jobs.values())

    def total_jobs(self):
        return len(self.shards) * len(self.outputs)

    def finish(self, block=True):
        for name, path in self.outputs.items():
            if name in self.reports:
                continue
            output = path / "team_validation_metrics.json"
            if output.is_file():
                self.reports[name] = validate_report(
                    json.loads(output.read_text(encoding="utf-8")), self.cases,
                )
                continue
            pending = self.futures[name]
            if len(pending) != len(self.shards):
                if block:
                    raise RuntimeError(f"{name}: incomplete sharded validation queue")
                continue
            if not block and not all(p.done() for p in pending.values()):
                continue
            visits = [row for _, job in sorted(pending.items()) for row in job.result()["visits"]]
            report = validate_report(metric_report(sorted(visits, key=visit_key)), self.cases)
            atomic_json(output, report)
            self.reports[name] = report
        return self.reports
