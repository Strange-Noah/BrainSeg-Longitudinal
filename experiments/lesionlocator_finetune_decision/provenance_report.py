"""Produce aggregate decision-study reports after complete independent recovery."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from cloud.storage import put_once
from .decision_input import GEO_SOURCE
from .reference import read_private
from .resume import read_e0, root


def report(writer,bucket,campaign,freeze,output,auth,quota,sessions):
    e0, _ = read_e0(writer,bucket)
    e1, _ = read_private(writer,bucket,root(GEO_SOURCE)+"/E1/summary.json")
    e2, _ = read_private(writer,bucket,root(GEO_SOURCE)+"/E2/geometry-summary.json")
    formal = output["all"]["formal_union"]
    references = output["all"]["references"]["strict"]["deltas"]
    diagnostic = output["diagnostic_conditions"]
    strict = "strict/"
    values = {arm: diagnostic.get(strict+k,{}).get("mean_controlled_gain")
              for arm,k in (("position","U3"),("similarity","U4"),("exact","U5"))}
    direct, control, net = [formal[f"U{i}"] for i in range(3)]
    roi_net = references["unet"]
    if (roi_net["ci95"][0] > 0 and formal["U2"]["sensitivity"] >= formal["U0"]["sensitivity"]-.02
            and net["fp_per_pair"]-direct["fp_per_pair"] <= max(.5,direct["fp_per_pair"]*.10)):
        candidate = "Frozen Conditional U-Net remains a candidate without fine-tuning."
    elif any(x is not None and x >= .03 for x in (values["position"],values["similarity"])):
        candidate = "Assess prompt quality and consider light Conditional U-Net adaptation."
    elif all(x is not None and x < .03 for x in values.values()):
        candidate = "Only broader Conditional U-Net adaptation remains a plausible learning route, subject to identity supervision, licensing and memory."
    else:
        candidate = "Conditional U-Net training scope remains unresolved by the available evidence."
    used = quota["used"]-auth["used"] if quota["refresh"]==auth["refresh"] else None

    def section(heading,data):
        return "# "+heading+"\n\n```json\n"+json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+"\n```\n"

    notes = {
        "E0_REFERENCE_AUDIT.md":section("E0 Reference Audit",e0),
        "E1_REGISTRATION_POTENTIAL.md":section("E1 Registration Potential",e1),
        "E2_PROPAGATION_SELECTION.md":section("E2 Propagation Selection",{"geometry":e2,"freeze":freeze}),
        "E3_CONDITIONAL_UNET.md":section("E3 Conditional U-Net",output),
        "E4_FINETUNE_DECISION.md":("# E4 Fine-tuning decision evidence\n\n"
                                  +candidate+"\n\n"+section("Decision measurements",{
                                      "P*":freeze["method"],"controlled_diagnostic_gains":values,
                                      "ROI_matched_U2_minus_U1":roi_net,
                                      "U0":direct,"U1":control,"U2":net})),
        "ACCEPTANCE.md":section("Technical acceptance",{"smoke":output["smoke"],
                                                        "coverage":output["all"]["pairs"],
                                                        "exact_source_sha":output["source_sha"]}),
        "FINAL_SUMMARY.md":section("Final evidence",{"P*":freeze["method"],"candidate":candidate,
                                                    "E3_paired_macro_deltas":references,
                                                    "actual_provider_usage_delta_seconds":used}),
        "HANDOFF.md":section("Handoff",{"source":output["source_sha"],"verified_reports_prefix":campaign+"/reports/",
                                         "terminal_runs":[{"kernel":r["kernel"],"status":s} for r,s in sessions],
                                         "sealed_test": "unused","study_status":"complete"}),
    }
    with TemporaryDirectory(prefix="ll-decision-report-") as directory:
        for name, body in notes.items():
            path=Path(directory)/name
            path.write_text(body)
            put_once(writer,bucket,campaign+"/reports/"+name,path)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"],"a") as text:
            text.write(notes["FINAL_SUMMARY.md"])
