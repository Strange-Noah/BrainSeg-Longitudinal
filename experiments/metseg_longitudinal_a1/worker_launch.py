"""Import and stage verification for the admitted Phase I subprocess."""
from pathlib import Path
import re

# Only those fixed tokens and source locations can leave the subprocess log.
STAGES=('runtime-ready','imports-ready','weights-loaded','input-ready','first-forward','inference-complete')
MARKER='METSEG_PHASE:'
ERROR=re.compile(r'^(?:[\w.]+\.)?([A-Za-z]+(?:Error|Exception))(?::|$)')
FRAME=re.compile(r'^\s*File "([^"]+)", line (\d+), in ([\w<>]+)$')
SAFE_CAUSES={
    'No module named': 'dependency_missing',
    'CUDA out of memory': 'cuda_oom',
    'size mismatch': 'weight_shape_mismatch',
    'native BF16 requires Ampere': 'precision_incompatible',
    'historical mask must already be aligned': 'prior_geometry',
    'historical mask must be binary': 'prior_values',
    'Frozen dependency outside runtime': 'dependency_origin',
    'not on the patient grid': 'history_geometry',
}


def sanitized_failure(stderr, exit_code, stage):
    lines=stderr.splitlines()
    frames=[]
    for line in lines:
        if match:=FRAME.fullmatch(line):
            path,num,function=match.groups()
            name=Path(path).name
            if re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*\.py',name) and not name.startswith('_metseg_worker'):
                frames.append(f'{name}:{num} in {function}')
            else:
                frames.append(f'<worker>:{num} in {function}')
    kind=next((m.group(1) for line in reversed(lines) if (m:=ERROR.match(line))),None)
    return {'exit_code':exit_code,'last_stage':stage,'exception':kind,
            'stderr_categories':[key for msg,key in SAFE_CAUSES.items() if msg in stderr],
            'traceback':frames[-16:]}


def instrument(worker):
    header="""
def _metseg_stage(name, **data):
    print("METSEG_PHASE:"+json.dumps(dict(stage=name, **data), sort_keys=True),flush=True)
"""
    swaps=[
        ('MEMBERS = {',header+'\nMEMBERS = {'),
        ('    v2, v3 = v4.configure(SimpleNamespace(z=z, slices=slices, epochs=max(epochs), eval_epochs=tuple(epochs)))', '''    v2, v3 = v4.configure(SimpleNamespace(z=z, slices=slices, epochs=max(epochs), eval_epochs=tuple(epochs)))
    runtime=Path(os.environ["METSEG_RUNTIME_ROOT"])
    verified={}
    for name in ("tune_postprocess","research.evaluate","research.geometry","cloud.manifest",
                 "retrain_v4","retrain_view","ucsd_bmets_metseg","retrain_v3_combined","retrain_v2_finetuned",
                 "hessian_prior","verify_hrnet_w32","train_t2_smoke","finetune_from_anatomy","gpu_throttle"):
        import importlib
        path=Path(importlib.import_module(name).__file__).resolve()
        if not path.is_relative_to(runtime):
            raise RuntimeError("Frozen dependency outside runtime")
        verified[name]=path.relative_to(runtime).as_posix()
    from importlib.metadata import version
    _metseg_stage("imports-ready", modules=verified,
                  versions={n:version(n) for n in ("torch","numpy","scipy","nibabel","scikit-learn")})
'''),
        ('    if device.type == "cuda":  # optional', '''    model_modules={}
    for name,mod in tuple(sys.modules.items()):
        if name.startswith("m_seg.") and getattr(mod,"__file__",None):
            path=Path(mod.__file__).resolve()
            if not path.is_relative_to(runtime):
                raise RuntimeError("Frozen dependency outside runtime")
            model_modules[name]=path.relative_to(runtime).as_posix()
    if "m_seg.models.HRNet.hrnet" not in model_modules:
        raise RuntimeError("Frozen dependency outside runtime")
    _metseg_stage("weights-loaded", epochs=list(epochs), device=device.type, modules=model_modules)
    first_seen=False
    def receipt_hook(_model, _inputs, _output):
        nonlocal first_seen
        if not first_seen:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            first_seen=True
            _metseg_stage("first-forward", device=device.type)
    for model, _ in models.values():
        model.register_forward_hook(receipt_hook)
    if device.type == "cuda":  # optional'''),
        ('    dtype = {"fp32"', '''    prior_channel=volume.images[v3.PRIOR_MASK]
    _metseg_stage("input-ready", shape=list(volume.images.shape), prior=bool(job.get("previous_mask")),
                  working_prior_nonzero=int(np.count_nonzero(prior_channel)),
                  working_prior_voxel_mm3=float(abs(np.linalg.det(volume.working_affine[:3,:3]))))
    dtype = {"fp32"'''),
        ('\n\nif __name__ == "__main__":','\n    _metseg_stage("inference-complete")\n\nif __name__ == "__main__":'),
    ]
    for origin,replacement in swaps:
        if worker.count(origin)!=1:
            raise ValueError('Frozen instrumentation anchor differs')
        worker=worker.replace(origin,replacement)
    return worker
