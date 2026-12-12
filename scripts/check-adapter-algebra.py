#!/usr/bin/env python3
"""Exercise new adapter algebra against installed ComfyUI and native inference.

Synthetic factors over real checkpoint tensors; no downloaded artwork or adapters.
"""
import argparse
import gc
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

p=argparse.ArgumentParser()
p.add_argument("comfy",type=Path)
p.add_argument("checkpoint",type=Path)
p.add_argument("binary",type=Path)
p.add_argument("ordinary",type=Path)
p.add_argument("--baseline",type=Path)
a=p.parse_args()
sys.argv=[sys.argv[0],"--cpu"]
sys.path[:0]=[str(a.comfy.resolve()),str(Path(__file__).resolve().parents[1])]
import comfy.options
comfy.options.enable_args_parsing()
from comfy import lora,sd
from comfyui_illustrious_metal import checkpoint

base_key="model.diffusion_model.input_blocks.0.0.weight"
key=base_key.removeprefix("model.")
stem="lora_unet_input_blocks_0_0"
with safe_open(a.checkpoint,framework="pt",device="cpu") as sf:
    weight=sf.get_tensor(base_key).clone()
o,c,h,w=weight.shape
i=c*h*w
def values(shape,period=13,den=128):
    return ((torch.arange(int(np.prod(shape)))%period-period//2).float()/den).reshape(shape)
def named(**factors):
    return {stem+"."+k:v for k,v in factors.items()}
down=values((3,c,h,w)).half()
up=values((o,3,1,1),17).bfloat16()
alpha=torch.tensor(3.)
pair={stem+".lora_down.weight":down,stem+".lora_up.weight":up,stem+".alpha":alpha}
dora_out=weight.float().flatten(1).norm(dim=1).reshape(o,1,1,1)*1.03
dora_in=weight.float().transpose(0,1).flatten(1).norm(dim=1).reshape(1,c,1,1)*.97
cases={
    "dora-output":dict(pair,**named(dora_scale=dora_out)),
    "dora-input":dict(pair,**named(dora_scale=dora_in)),
    "dora-zero-alpha":dict(pair,**named(dora_scale=dora_out,alpha=torch.tensor(0.))),
    "loha":named(hada_w1_a=values((o,3),7).half(),hada_w1_b=values((3,i),11).bfloat16(),
                 hada_w2_a=values((o,5),17),hada_w2_b=values((5,i),19),alpha=torch.tensor(3.)),
    "lokr":named(lokr_w1=values((o//16,c//2),11).half(),lokr_w2=values((16,2,h,w),13).bfloat16(),alpha=torch.tensor(2.)),
}
model,clip,_=checkpoint.load_native_checkpoint(str(a.checkpoint.resolve()),[str(a.binary.resolve())],[],None)
mapping=lora.model_lora_keys_unet(model.model,{})
refs={}
for name,factors in cases.items():
    refs[name]=lora.load_lora(factors,mapping)[key]
    active,_=sd.load_lora_for_models(model,clip,factors,.75,0.)
    group=active.get_attachment("illustrious_native_loras")[-1]
    assert group[0]==.75 and set(group[1])==set(factors)
    assert all(torch.equal(group[1][k],v) for k,v in factors.items())
    zero,_=sd.load_lora_for_models(active,clip,factors,0.,0.)
    assert len(zero.get_attachment("illustrious_native_loras"))==1
    assert not model.get_attachment("illustrious_native_loras")
    print("PASS Comfy mapping",name,flush=True)
bad_cases=[
    dict(cases["dora-output"],**named(dora_scale=torch.ones(1))),
    dict(cases["loha"],**named(hada_w2_b=values((4,i)))),
    dict(cases["lokr"],**named(lokr_w2=values((16,3,h,w)))),
    dict(cases["loha"],**named(hada_t1=torch.ones(1))),
    dict(cases["lokr"],**named(lokr_w1_a=torch.ones(1))),
]
for factors in bad_cases:
    for strength in (.5,0.):
        try:sd.load_lora_for_models(model,clip,factors,strength,0.)
        except (ValueError,KeyError):pass
        else:raise AssertionError("invalid adapter accepted by Comfy bridge")
del model,clip,active,zero
gc.collect()
binary=str(a.binary.resolve())
def command(*args,ok=True):
    proc=subprocess.run([binary,*map(str,args)],capture_output=True,text=True)
    assert (proc.returncode==0)==ok,proc.stderr[-3000:]
    return json.loads(proc.stdout) if ok else None
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp);small=root/"base.safetensors"
    save_file({base_key:weight},str(small))
    paths={}
    for name,factors in cases.items():
        path=root/(name+".safetensors");save_file(factors,str(path));paths[name]=path
        info=command("inspect-lora",small,path)
        assert info["formats"]=={name.split("-")[0]:1}
        for strength in (0.,.75,-.5,1.):
            output=root/"merged.safetensors"
            command("merge-lora",small,path,output,strength)
            got=load_file(str(output))[base_key];output.unlink()
            expected=refs[name].calculate_weight(weight.float().clone(),key,strength,1.,None,lambda v:v).half()
            assert torch.isfinite(got).all() and torch.isfinite(expected).all()
            # Reduction order differs between Metal and Torch. At tiny
            # cancellation values compare absolute error as well as relative.
            max_abs=(got.float()-expected.float()).abs().max().item()
            assert torch.allclose(got.float(),expected.float(),atol=2e-6,rtol=0.0011),(name,strength,max_abs)
            if strength==0.:assert torch.equal(got,weight)
            print("PASS reference",name,strength,"max_abs",max_abs,"exact",torch.equal(got,expected),flush=True)
    for j,factors in enumerate(bad_cases):
        path=root/f"bad-{j}.safetensors";save_file(factors,str(path))
        command("inspect-lora",small,path,ok=False)
    # Compare actual session folding with successive offline folds. Encode
    # the exact final weight difference as an ordinary rank-i adapter.
    stack=[("loha",.75),("dora-input",-.5),("lokr",.75),("dora-output",.5)]
    current=small
    for j,(name,strength) in enumerate(stack):
        out=root/f"stack-{j}.safetensors"
        command("merge-lora",current,paths[name],out,strength)
        current=out
    final=load_file(str(current))[base_key]
    delta=(final.float()-weight.float()).reshape(o,i).contiguous()
    equiv=root/"equiv.safetensors"
    save_file({stem+".lora_up.weight":delta,stem+".lora_down.weight":torch.eye(i)},str(equiv))
    out=root/"equiv-merged.safetensors"
    command("merge-lora",small,equiv,out,1.)
    assert torch.equal(load_file(str(out))[base_key],final)
    rng=np.random.default_rng(128)
    x=rng.normal(0,.5,(1,16,16,4)).astype("<f4")
    ctx=rng.normal(0,.1,(1,77,2048)).astype("<f4")
    adm=rng.normal(0,.1,(1,2816)).astype("<f4")
    packet=json.dumps(dict(batch=1,width=16,height=16,tokens=77,timestep=500)).encode()+b"\n"+x.tobytes()+ctx.tobytes()+adm.tobytes()
    def predict(engine,stack):
        flags=[]
        for path,strength in stack:
            flags.extend(["--lora",str(path),"--lora-scale",str(strength),"--lora-clip-scale","0"])
        proc=subprocess.run([str(engine),"unet-server",str(a.checkpoint),*flags],input=packet,capture_output=True,check=True)
        assert proc.stdout.startswith(b"ready\n"),proc.stderr[-3000:]
        out=proc.stdout[6:]
        assert len(out)==x.nbytes and np.isfinite(np.frombuffer(out,"<f4")).all()
        return out
    ordinary=[(a.ordinary,.25)]
    got=predict(binary,[(paths[n],s) for n,s in stack]+ordinary)
    expected=predict(binary,[(equiv,1.)]+ordinary)
    assert got==expected
    if a.baseline:assert expected==predict(a.baseline,[(equiv,1.)]+ordinary)
    print("PASS mixed ordered real checkpoint predictor",hashlib.sha256(got).hexdigest(),flush=True)
