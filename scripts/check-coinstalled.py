#!/usr/bin/env python3
"""Optional integration regression with all three separately installed native nodes."""
import argparse
import itertools
from pathlib import Path
import sys
import tempfile

p=argparse.ArgumentParser()
for name in ("comfy","sdxl","anima_repo","anima_checkpoint","p_image_repo","p_image_models"):
    p.add_argument(name,type=Path)
args=p.parse_args()
sys.argv=[sys.argv[0],"--cpu"]
sys.path[:0]=[str(x.resolve()) for x in (args.comfy,Path(__file__).resolve().parents[1],args.anima_repo,args.p_image_repo)]
import comfy.options
comfy.options.enable_args_parsing()
from comfy import lora,sd,model_patcher
from types import SimpleNamespace
import torch
from safetensors.torch import save_file,load_file
from comfyui_illustrious_metal import checkpoint,adapters as il
from comfyui_anima_metal import native_model as an_model,adapters as an
from comfyui_p_image_metal import native_model as pi_model,adapters as pi
original_keys,original_loader=lora.model_lora_keys_unet,sd.load_lora_for_models
models=[
    checkpoint.load_native_checkpoint(str(args.sdxl.resolve()),[str(Path(__file__).resolve().parents[1]/"target/release/illustrious-metal")],[],None)[0],
    an_model.load_model(str(args.anima_checkpoint.resolve()),()),
    pi_model.load_model("q4-fast",str(args.p_image_models.resolve()),()),
]
hooks=[(il.install_native_lora_keys,il.install_strict_loader),(an.install_keys,an.install_strict_loader),(pi.install_keys,pi.install_strict_loader)]
formats=il.PAIR_SUFFIXES
# Real ordinary Comfy MODEL: the hook must not modify its discovery or load.
class Ordinary(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.diffusion_model=torch.nn.Sequential(torch.nn.Linear(4,3,bias=False))
        self.model_config=SimpleNamespace(unet_config={})
ordinary=model_patcher.ModelPatcher(Ordinary(),torch.device("cpu"),torch.device("cpu"))
key="diffusion_model.0.weight"
stock_weights={"lora_unet_0.lora_down.weight":torch.ones(1,4),"lora_unet_0.lora_up.weight":torch.ones(3,1)}
for order in itertools.permutations(range(3)):
    lora.model_lora_keys_unet=original_keys
    sd.load_lora_for_models=original_loader
    for i in order:
        for install in hooks[i]:install()
    current=(lora.model_lora_keys_unet,sd.load_lora_for_models)
    for i in order:
        for install in hooks[i]:install()
    assert current==(lora.model_lora_keys_unet,sd.load_lora_for_models)
    assert lora.model_lora_keys_unet(ordinary.model,{})==original_keys(ordinary.model,{})
    clone,_=sd.load_lora_for_models(ordinary,None,stock_weights,.5,0)
    assert set(clone.patches)=={key} and not ordinary.patches
    for i,model in enumerate(models):
        m=model.model
        if i==0:
            shapes=m.native_weight_shapes
            aliases=lora.model_lora_keys_unet(m,{})
        elif i==1:
            shapes=m.anima_native_weight_shapes
            aliases=m.anima_native_aliases
        else:
            shapes={"diffusion_model."+k+".weight":v for k,v in m.p_image_native_targets.items()}
            aliases={k:"diffusion_model."+v+".weight" for k,v in m.p_image_native_aliases.items()}
        target=next(k for k,v in shapes.items() if len(v)==2)
        stem=next(k for k,v in aliases.items() if v==target)
        out_dim,in_dim=shapes[target]
        down=torch.arange(in_dim,dtype=torch.float32).reshape(1,in_dim)/max(1,in_dim)
        up=torch.ones(out_dim,1)
        for a,b in formats:
            factors={stem+a:down,stem+b:up,stem+".alpha":torch.tensor(1.)}
            active,_=sd.load_lora_for_models(model,None,factors,.25,0)
            attachment=(il,an,pi)[i]
            group=active.get_attachment("illustrious_native_loras" if i==0 else attachment.KEY)[-1]
            tensors=group[-1]
            assert len(tensors)==3
            assert torch.equal(next(v for k,v in tensors.items() if k.endswith(".lora_down.weight")),down)
            assert torch.equal(next(v for k,v in tensors.items() if k.endswith(".lora_up.weight")),up)
        # Same targets twice must append a distinct, ordered patch group.
        attachment_key="illustrious_native_loras" if i==0 else (an,pi)[i-1].KEY
        factors={stem+".lora_down.weight":down,stem+".lora_up.weight":up,stem+".alpha":torch.tensor(1.)}
        first,_=sd.load_lora_for_models(model,None,factors,.25,0)
        second,_=sd.load_lora_for_models(first,None,factors,-.5,0)
        zero,_=sd.load_lora_for_models(second,None,factors,0,0)
        assert not model.get_attachment(attachment_key)
        assert len(first.get_attachment(attachment_key))==1
        assert len(second.get_attachment(attachment_key))==len(zero.get_attachment(attachment_key))==2
        assert tuple(g[-2] for g in second.get_attachment(attachment_key))==(.25,-.5)
        for malformed in (torch.tensor(float("nan")),torch.ones(2),torch.tensor(1j)):
            try:sd.load_lora_for_models(second,None,dict(factors,**{stem+".alpha":malformed}),.25,0)
            except ValueError:pass
            else:raise AssertionError("malformed alpha accepted")
        assert len(second.get_attachment(attachment_key))==2
        bad={stem+".lora_down.weight":down,stem+".lora_up.weight":up,"unknown.alpha":torch.tensor(1.)}
        try:sd.load_lora_for_models(model,None,bad,.25,0)
        except ValueError:pass
        else:raise AssertionError("orphan tensor accepted")
    print("PASS hook order",order,"21 native factor spellings + ordered stacks + invalid alpha + ordinary MODEL",flush=True)
for module in (il,an,pi):
    source=torch.arange(12,dtype=torch.float32)
    independent=torch.ones(5)
    values={"a":source,"b":source[:6],"c":independent,"d":source.reshape(3,4).T}
    packed=module.export_tensors(values)
    assert packed["a"].data_ptr()==source.data_ptr()
    assert packed["c"].data_ptr()==independent.data_ptr()
    assert packed["b"].untyped_storage().data_ptr()!=source.untyped_storage().data_ptr()
    with tempfile.TemporaryDirectory() as root:
        path=Path(root)/"test.safetensors"
        save_file(packed,str(path))
        result=load_file(str(path))
        assert all(torch.equal(result[k],v) for k,v in values.items())
    print("PASS borrowed export",module.__name__,flush=True)
