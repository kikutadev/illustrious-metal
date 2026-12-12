#!/usr/bin/env python3
"""Qualify Tucker/LoCon factors against installed ComfyUI and real SDXL inference."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

p = argparse.ArgumentParser()
p.add_argument("comfy", type=Path)
p.add_argument("checkpoint", type=Path)
p.add_argument("binary", type=Path)
p.add_argument("ordinary", type=Path)
a = p.parse_args()
sys.argv = [sys.argv[0], "--cpu"]
sys.path[:0] = [str(a.comfy.resolve()), str(Path(__file__).resolve().parents[1])]
import comfy.options
comfy.options.enable_args_parsing()
from comfy import lora, sd
from comfyui_illustrious_metal import checkpoint, adapters

base_key = "model.diffusion_model.input_blocks.0.0.weight"
key = base_key.removeprefix("model.")
stem = "lora_unet_input_blocks_0_0"
with safe_open(a.checkpoint, framework="pt", device="cpu") as sf:
    weight = sf.get_tensor(base_key).clone()
o,c,kh,kw = weight.shape
rank = 3
def factor(shape, period, denominator):
    return ((torch.arange(int(np.prod(shape))) % period - period//2).float()/denominator).reshape(shape)
down = factor((rank,c,1,1),11,32).half()
mid = factor((rank,rank,kh,kw),13,32).bfloat16()
up = factor((o,rank,1,1),17,32)
weights = {stem+".lora_down.weight":down, stem+".lora_up.weight":up,
           stem+".lora_mid.weight":mid, stem+".alpha":torch.tensor(2.)}
expanded = torch.mm(down.float().transpose(0,1).flatten(1),
                    mid.float().transpose(0,1).flatten(1)).reshape(c,rank,kh,kw).transpose(0,1).contiguous()
ordinary = dict(weights)
del ordinary[stem+".lora_mid.weight"]
ordinary[stem+".lora_down.weight"] = expanded
model,clip,_ = checkpoint.load_native_checkpoint(str(a.checkpoint.resolve()),[str(a.binary.resolve())],[],None)
mapping = lora.model_lora_keys_unet(model.model,{})
reference = lora.load_lora(weights,mapping)[key]
clone,_ = sd.load_lora_for_models(model,clip,weights,.75,0.)
groups = clone.get_attachment("illustrious_native_loras")
assert len(groups)==1 and groups[0][0]==.75
assert all(torch.equal(groups[0][1][k],v) for k,v in weights.items())
assert not model.get_attachment("illustrious_native_loras")
for bad in (mid[:1], mid[:,:,:2], mid.int()):
    for strength in (.5,0.):
        try: sd.load_lora_for_models(model,clip,dict(weights,**{stem+".lora_mid.weight":bad}),strength,0.)
        except ValueError: pass
        else: raise AssertionError("invalid mid accepted")
print("PASS real ComfyUI standard LoCon mapping, export, zero/invalid validation and clone isolation",flush=True)
del model,clone,clip
import gc
gc.collect()
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    small=root/"base.safetensors"; locon=root/"locon.safetensors"; simple=root/"expanded.safetensors"
    save_file({base_key:weight},str(small))
    save_file(weights,str(locon));save_file(ordinary,str(simple))
    for strength in (.75,-.75,-.5,0.):
        target=root/f"merged-{strength}.safetensors"
        subprocess.run([str(a.binary),"merge-lora",str(small),str(locon),str(target),str(strength)],check=True,capture_output=True)
        got=load_file(str(target))[base_key]
        expected=reference.calculate_weight(weight.float().clone(),key,strength,1.,None,lambda v:v).half()
        exact=torch.equal(got,expected)
        if strength in (.75,-.75,0.):assert exact
        else:
            # Non-dyadic scale: fused Metal multiply-add vs Torch's separate
            # FP32 operations can round to adjacent FP16 values.
            lower=torch.nextafter(expected,torch.full_like(expected,-float('inf')))
            upper=torch.nextafter(expected,torch.full_like(expected,float('inf')))
            assert ((got>=lower)&(got<=upper)).all()
        print('reference strength',strength,'exact',exact,'max_abs',float((got.float()-expected.float()).abs().max()),flush=True)
        target.unlink()
    for bad in (mid[:1],mid[:,:,:2],mid.int()):
        bad_file=root/"bad.safetensors"
        save_file(dict(weights,**{stem+".lora_mid.weight":bad.contiguous()}),str(bad_file))
        assert subprocess.run([str(a.binary),"inspect-lora",str(small),str(bad_file)],capture_output=True).returncode!=0
    print("PASS Metal offline merge matches installed ComfyUI FP32 reference (exact dyadic, at most one FP16 ULP non-dyadic)",flush=True)
    rng=np.random.default_rng(128)
    x=rng.normal(0,.5,(1,16,16,4)).astype("<f4")
    ctx=rng.normal(0,.1,(1,77,2048)).astype("<f4")
    adm=rng.normal(0,.1,(1,2816)).astype("<f4")
    packet=json.dumps(dict(batch=1,width=16,height=16,tokens=77,timestep=500)).encode()+b"\n"+x.tobytes()+ctx.tobytes()+adm.tobytes()
    outputs=[]
    for variant in (locon,simple):
        flags=[]
        for path,strength in ((variant,.75),(a.ordinary,.25),(variant,-.5)):
            flags.extend(["--lora",str(path),"--lora-scale",str(strength),"--lora-clip-scale","0"])
        proc=subprocess.run([str(a.binary),"unet-server",str(a.checkpoint),*flags],input=packet,capture_output=True,check=True)
        assert proc.stdout.startswith(b"ready\n"),proc.stderr[-3000:]
        out=proc.stdout[6:]
        assert len(out)==x.nbytes and np.isfinite(np.frombuffer(out,"<f4")).all()
        outputs.append(out)
    assert outputs[0]==outputs[1]
    print("PASS actual checkpoint stacked LoCon/ordinary predictor exact",hashlib.sha256(outputs[0]).hexdigest(),flush=True)
