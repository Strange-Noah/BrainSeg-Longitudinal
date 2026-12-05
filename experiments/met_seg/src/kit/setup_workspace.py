"""Build the workspace layout the Met-Seg scripts expect, from the shared pieces (reproduction kit, 2026-12-05).

Inputs (none of them is modified):
  --repo      your clone of the team repository, on the branch that contains experiments/met_seg
  --weights   the downloaded private weights folder (metseg-hrnet25d-v3tri-kaile-20261205: *.pth, SHA256SUMS,
              private/sha256_manifest.tsv, reference/validation_fixed_config.csv)
  --data      folder holding the UCSD-BMETS-Longitudinal v1 release as delivered by TCIA:
              <data>/UCSD-BMETS-Longitudinal/BMETSxxxx_yy/*.nii.gz and <data>/metadata/*.tsv
  --split     protocol v1 patients.csv (team private storage; SHA-256 57f5af55...)
  --workspace new folder to create

Result (links where possible, so nothing large is copied):
  <ws>/BrainTumour-CNNViT-Segmentation -> --repo      (the scripts import research/ and cloud/ from this name)
  <ws>/tools/met_seg/                   copy of experiments/met_seg/src (refreshed on every run)
  <ws>/tools/met_seg/upstream/          JonOttesen/Met-Seg at 59e9fad + hrnet2d_runtime.patch (cloned here)
  <ws>/data/UCSD-BMETS-Longitudinal/full_download/{UCSD-BMETS-Longitudinal,metadata} -> --data/...
  <ws>/data/UCSD-BMETS-Longitudinal/full_download/sha256_audit/sha256_manifest.tsv  (input bytes are checked)
  <ws>/data/team_protocol/protocol_v1_patients.csv
  <ws>/outputs/met_seg/<run>/run_config.json + epoch_XX/checkpoint.pth   (SHA-256 checked)
  <ws>/outputs/anatomy_labels/fastsurfer_v2.6.1/manifest.csv  (empty; FastSurfer labels are used for training
                                                               negatives only, not for prediction)

    python setup_workspace.py --repo REPO --weights WEIGHTS --data DATA --split patients.csv --workspace WS
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

UPSTREAM_URL = "https://github.com/JonOttesen/Met-Seg.git"
UPSTREAM_COMMIT = "59e9fad69a8a250c682b0dcb8d390714fb7982a1"
SPLIT_SHA = "57f5af55141e16ecb0b85fdda63cc355175d9b35271126784eb22766698b36f0"
TEAM_DIR = "BrainTumour-CNNViT-Segmentation"  # name the scripts expect (the repository was renamed later)
RUNS = {  # weights file -> (run folder, epoch file), and config name -> run folder
    "axial_v3_epoch04.pth": ("v3_combined_070mm", "epoch_04/checkpoint.pth"),
    "axial_v3_epoch06.pth": ("v3_combined_070mm", "epoch_06/checkpoint.pth"),
    "coronal_v4_epoch08.pth": ("v4_z070_s5_e8_anatomy_coronal", "epoch_08/checkpoint.pth"),
    "sagittal_v4_epoch06.pth": ("v4_z070_s5_e6_anatomy_sagittal", "epoch_06/checkpoint.pth"),
    "anatomy_pretrain_epoch15.pth": ("anatomy_pretrain_v1", "epoch_15.pth"),
}
CONFIGS = {"axial_v3": "v3_combined_070mm", "coronal_v4": "v4_z070_s5_e8_anatomy_coronal",
           "sagittal_v4": "v4_z070_s5_e6_anatomy_sagittal", "anatomy_pretrain": "anatomy_pretrain_v1"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def link_dir(target, link):
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.exists():
        if link.resolve() != target.resolve():
            raise SystemExit(f"{link} exists and points elsewhere")
        return
    if os.name == "nt":  # a junction needs no admin rights
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, stdout=subprocess.DEVNULL)
    else:
        link.symlink_to(target, target_is_directory=True)


def place_file(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)  # same volume: no copy
    except OSError:
        shutil.copy2(src, dst)


def git(*args, cwd=None):
    subprocess.run(["git", *args], cwd=cwd, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("repo", "weights", "data", "split", "workspace"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    ap.add_argument("--upstream", type=Path, help="existing Met-Seg clone to copy instead of cloning from GitHub")
    a = ap.parse_args()
    repo, weights, data, ws = (p.resolve() for p in (a.repo, a.weights, a.data, a.workspace))
    src = repo / "experiments" / "met_seg" / "src"
    for p, what in ((src, "experiments/met_seg/src in --repo"), (data / "UCSD-BMETS-Longitudinal", "release folder"),
                    (data / "metadata", "metadata folder"), (weights / "SHA256SUMS", "SHA256SUMS in --weights"),
                    (weights / "private" / "sha256_manifest.tsv", "private/sha256_manifest.tsv in --weights")):
        if not p.exists():
            raise SystemExit(f"missing {what}: {p}")
    if sha256(a.split) != SPLIT_SHA:
        raise SystemExit("--split is not the frozen protocol v1 patients.csv")

    print("1/6 checking weights against SHA256SUMS")
    sums = dict(reversed(line.split()) for line in (weights / "SHA256SUMS").read_text().split("\n") if line.strip())
    for name in RUNS:
        if sha256(weights / name) != sums[name]:
            raise SystemExit(f"{name}: SHA-256 differs from SHA256SUMS (re-download it)")

    print("2/6 team repository and Met-Seg code")
    ws.mkdir(parents=True, exist_ok=True)
    link_dir(repo, ws / TEAM_DIR)
    tools = ws / "tools" / "met_seg"
    # refreshed on every run, so a workspace follows the checked-out branch (upstream/ and outputs are kept)
    shutil.copytree(src, tools, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))

    print("3/6 upstream Met-Seg at the pinned commit + compatibility patch")
    up = tools / "upstream"
    if not up.exists():
        if a.upstream:
            shutil.copytree(a.upstream, up)
        else:
            git("clone", "--quiet", UPSTREAM_URL, str(up))
        git("checkout", "--quiet", UPSTREAM_COMMIT, cwd=up)
        git("apply", str(tools / "hrnet2d_runtime.patch"), cwd=up)
    head = subprocess.check_output(["git", "-C", str(up), "rev-parse", "HEAD"], text=True).strip()
    if head != UPSTREAM_COMMIT:
        raise SystemExit(f"upstream is at {head}, expected {UPSTREAM_COMMIT}")

    print("4/6 data layout")
    full = ws / "data" / "UCSD-BMETS-Longitudinal" / "full_download"
    link_dir(data / "UCSD-BMETS-Longitudinal", full / "UCSD-BMETS-Longitudinal")
    link_dir(data / "metadata", full / "metadata")
    place_file(weights / "private" / "sha256_manifest.tsv", full / "sha256_audit" / "sha256_manifest.tsv")
    place_file(a.split.resolve(), ws / "data" / "team_protocol" / "protocol_v1_patients.csv")

    print("5/6 runs: configs and checkpoints")
    runs = ws / "outputs" / "met_seg"
    for cfg, run in CONFIGS.items():
        dst = runs / run / "run_config.json"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copy2(repo / "experiments" / "met_seg" / "configs" / f"{cfg}.run_config.json", dst)
    for name, (run, rel) in RUNS.items():
        place_file(weights / name, runs / run / rel)
    stub = ws / "outputs" / "anatomy_labels" / "fastsurfer_v2.6.1" / "manifest.csv"
    stub.parent.mkdir(parents=True, exist_ok=True)
    if not stub.exists():
        stub.write_text("patient_id,status,brain_coverage,native_file,native_sha256\n", encoding="utf-8")
    ref = weights / "reference" / "validation_fixed_config.csv"
    if ref.exists():
        place_file(ref, runs / "reproduction" / "validation_fixed_config.csv")

    print("6/6 import check")
    probe = ("import sys; sys.path.insert(0, sys.argv[1]); import tune_postprocess as tp; "
             "t, v = tp.protocol_cases(); print(f'protocol v1 loaded: {len(t)} train / {len(v)} validation visits')")
    subprocess.run([sys.executable, "-B", "-c", probe, str(tools)], check=True, cwd=tools)
    json.dump({"repo": str(repo), "weights": str(weights), "data": str(data), "upstream_commit": head},
              open(ws / "workspace.json", "w"), indent=2)
    print(f"\nworkspace ready: {ws}\nnext: see experiments/met_seg/REPRODUCE.md (run the commands inside {tools})")


if __name__ == "__main__":
    main()
