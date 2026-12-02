"""Strict independent official Registration loading and parameter inventory."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from cloud.storage import connect, verify
from experiments.lesionlocator_benchmark import assets, baseline
from .reference import CONFIG, CONFIG_SHA
from .resume import root


def probe(target):
    import numpy as np
    from numpy._core.multiarray import scalar
    import torch
    from unigradicon import make_network

    torch.set_num_threads(2)
    approved = [scalar, np.dtype, np.dtypes.Float64DType, np.dtypes.Float32DType, np.dtypes.Int64DType]
    with torch.serialization.safe_globals(approved):
        stored = torch.load(target, map_location="cpu", weights_only=True, mmap=True)
    if stored["trainer_name"] != "LesionLocatorTrainerTrack":
        raise ValueError("Official tracker checkpoint expected")
    model = make_network([1,1,*CONFIG["registration_grid"]], include_last_step=True).cpu().eval()
    state = {k.removeprefix("reg_net."):v for k,v in stored["network_weights"].items()
             if k.startswith("reg_net.")}
    expected = model.state_dict()
    if expected.keys() != state.keys() or any((expected[k].shape,expected[k].dtype) != (v.shape,v.dtype)
                                              for k,v in state.items()):
        raise ValueError("Registration expected exact keys, shape and dtype")
    model.load_state_dict(state, strict=True)
    parameter_count = sum(t.numel() for t in model.parameters())
    parameter_bytes = sum(t.nbytes for t in model.parameters())
    buffers = list(model.named_buffers())
    return {"strict_load":True,"unique_parameters":parameter_count,"parameter_bytes":parameter_bytes,
            "unique_buffer_bytes":sum(t.nbytes for _,t in buffers),"registered_buffers":len(buffers),
            "grid":CONFIG["registration_grid"],"parameter_gradient_adamw_bytes":16*parameter_count}


def run():
    source = os.environ["NOVO_SOURCE_SHA"]
    client,bucket = connect(output=True)
    if bucket!="novo-nordisk-pbl-outputs":
        raise ValueError("Expected private output bucket")
    with tempfile.TemporaryDirectory(prefix="ll-registration-static-") as folder:
        path=Path(folder)/"checkpoint.pth"
        with path.open("xb") as out:
            verify(client,bucket,f"{assets.PREFIX}/{assets.MEMBERS[-1]}",CONFIG["checkpoint_sha256"],out)
        clean={"PATH":os.defpath,"HOME":folder,"CUDA_VISIBLE_DEVICES":"","PYTHONNOUSERSITE":"1",
               "PYTHONPATH":str(Path(__file__).resolve().parents[2])}
        result=subprocess.check_output([sys.executable,"-m","experiments.lesionlocator_finetune_decision.registration_static",
                                        str(path)],cwd=folder,env=clean,text=True,timeout=300)
    payload=json.loads(result)
    payload.update(source_sha=source,config_sha256=CONFIG_SHA,checkpoint_sha256=CONFIG["checkpoint_sha256"])
    baseline.save_once(client,bucket,root(source)+"/E4/strict-registration.json",payload)
    print(json.dumps(payload,allow_nan=False))


if __name__=="__main__":
    if len(sys.argv)==2:
        print(json.dumps(probe(Path(sys.argv[1])),allow_nan=False))
    else:
        run()
