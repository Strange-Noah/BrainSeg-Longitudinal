"""One stage-1 member on one visit, for the predict(sample) adapter (reproduction kit, 2026-12-05).

Runs in its own process because the members use different working grids (axial 1.0 mm slices, views 0.7 mm), which
the training modules fix at import time. Uses the training code's own loader (V3 inputs: MR channels, Hessian
tube/blob, previous-visit T1c; the previous-visit label channel stays zero, as in validation) and the same TTA4
inference and native-grid mapping as ensemble_views.py infer. Writes the member's native-grid logits.

    python kit/member_worker.py JOB.json MEMBER OUT.npz      (MEMBER: v3 | cor | sag)
JOB.json: {"patient_id", "exam_id", "paths": {"T1","T1c","T2","FLAIR"}, "previous_t1c": path or null, "runs": dir}
"""
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
import tune_postprocess as tp  # noqa: E402
import numpy as np  # noqa: E402

MEMBERS = {"v3": ("v3_combined_070mm", (4, 6)), "cor": ("v4_z070_s5_e8_anatomy_coronal", (8,)),
           "sag": ("v4_z070_s5_e6_anatomy_sagittal", (6,))}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    job_path, member, out = sys.argv[1:4]
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    import torch
    import retrain_v4 as v4
    import retrain_view as rv
    import ucsd_bmets_metseg as base

    run = Path(job["runs"]) / MEMBERS[member][0]
    epochs = MEMBERS[member][1]
    cfg = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
    z = float(cfg["preprocessing"]["working_spacing_mm"][2])
    slices = int(cfg.get("v4", {}).get("slices", 5))
    view = cfg.get("view", {}).get("view", "axial")
    v2, v3 = v4.configure(SimpleNamespace(z=z, slices=slices, epochs=max(epochs), eval_epochs=tuple(epochs)))
    want = os.environ.get("METSEG_DEVICE", "auto")
    if want == "cpu" or not torch.cuda.is_available():
        device = torch.device("cpu")
    else:
        device = torch.device("cuda", int(os.environ.get("METSEG_GPU_INDEX", "0")))
        torch.cuda.set_device(device)
        if torch.cuda.get_device_capability(device)[0] < 8:  # native bfloat16 needs Ampere (sm_80) or newer
            raise SystemExit(f"{device} {torch.cuda.get_device_name(device)} has no native bfloat16; "
                             "set METSEG_DEVICE=cpu")
    v3.install(str(run / "anatomy_not_used_at_inference"), "original", "none", device)
    perm = rv.PERMS[view]
    inverse = tuple(int(i) for i in np.argsort(perm))
    if view != "axial":
        rv.install_view(view, v2)

    paths = {k: Path(v) for k, v in job["paths"].items()}
    case = base.Case(job["patient_id"], job["exam_id"], "validation", paths, {k: sha256(p) for k, p in paths.items()})
    previous = None
    if job.get("previous_t1c"):
        p = Path(job["previous_t1c"])
        previous = base.Case(job["patient_id"], job.get("previous_exam_id", "previous"), "validation",
                             {"T1c": p}, {"T1c": sha256(p)})
    v3.STATE["prior"], v3.STATE["anatomy"] = {case.exam_id: previous}, {}

    models = {}
    for e in epochs:
        model = v3.build_v3_model()
        state = torch.load(run / f"epoch_{e:02d}" / "checkpoint.pth", map_location="cpu", weights_only=True)
        model.load_state_dict(state["state_dict"], strict=True)
        model.deep_supervision = False
        models[f"m{e}"] = (model.to(device, memory_format=torch.channels_last).eval(), None)
    if device.type == "cuda":  # optional GPU duty cycle from <ws>/outputs/met_seg/gpu_duty.txt (sleeps only)
        from gpu_throttle import DutyController
        controller = DutyController(1.0, 8, 18)
        for model, _ in models.values():
            model.register_forward_hook(lambda *_: controller.pace())
    volume = v2.load_volume_v2(case)
    logits = tp.infer_logits(volume, models, device, tta_on=True)
    tta = [logits[f"m{e}_tta4"] for e in epochs]
    working = tta[0] if len(tta) == 1 else np.mean(tta, axis=0, dtype=np.float32)  # epoch ensemble = mean logit
    axial = working.transpose(inverse)  # view grid -> axial working grid (Z, X, Y)
    index = np.arange(1, axial.size + 1, dtype=np.float64).reshape(axial.shape)
    native = np.rint(tp.resample_xyz(np.moveaxis(index, 0, -1), volume.working_affine, volume.reference.shape,
                                     volume.reference.affine, order=0)).astype(np.int64)
    inside = np.flatnonzero(native)
    values = axial.ravel()[native.ravel()[inside] - 1]
    np.savez(out, shape=np.array(native.shape), pos=inside.astype(np.int64), logit=values.astype(np.float32),
             device=str(device))


if __name__ == "__main__":
    main()
