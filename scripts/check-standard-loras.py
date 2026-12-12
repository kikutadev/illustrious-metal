#!/usr/bin/env python3
"""Complete ordinary SDXL LoRA mapping through real ComfyUI MODEL and CLIP."""
import argparse
from pathlib import Path
import sys
import gc
import torch
from safetensors.torch import load_file

p=argparse.ArgumentParser()
p.add_argument("comfy",type=Path)
p.add_argument("checkpoint",type=Path)
p.add_argument("files",type=Path,nargs="+")
a=p.parse_args()
sys.argv=[sys.argv[0],"--cpu"]
sys.path[:0]=[str(a.comfy.resolve()),str(Path(__file__).resolve().parents[1])]
import comfy.options
comfy.options.enable_args_parsing()
from comfy import sd,lora
from comfyui_illustrious_metal import checkpoint,adapters,render_client
model,clip,vae=checkpoint.load_native_checkpoint(str(a.checkpoint.resolve()),[str(Path(__file__).resolve().parents[1]/"target/release/illustrious-metal")],[],None)
unet=lora.model_lora_keys_unet(model.model,{})
text=lora.model_lora_keys_clip(clip.cond_stage_model,{})
for path in a.files:
    weights=load_file(str(path))
    canonical=adapters.normalize_adapter(weights,unet,text,True)
    assert len(canonical)==len(weights)
    expected=lora.load_lora(canonical,{**unet,**text})
    wanted_model={k for k in expected if isinstance(k,str) and k.startswith("diffusion_model.")}
    wanted_clip=set(expected)-wanted_model
    assert len(expected)==sum(k.endswith(".lora_down.weight") for k in canonical)
    active,active_clip=sd.load_lora_for_models(model,clip,weights,.5,.25)
    model_only,_=sd.load_lora_for_models(model,None,weights,.5,0.)
    groups=active.get_attachment("illustrious_native_loras") or ()
    groups2=model_only.get_attachment("illustrious_native_loras") or ()
    if wanted_model:
        assert len(groups)==1 and len(groups2)==1
        assert groups[0][0]==.5
        exported=groups[0][1]
        assert len(wanted_model)==sum(k.endswith(".lora_down.weight") for k in exported)
        assert set(exported)==set(groups2[0][1])
        for k in exported:assert torch.equal(exported[k],groups2[0][1][k])
    else:assert not groups and not groups2
    assert set(active_clip.patcher.patches)==wanted_clip
    assert not model.get_attachment("illustrious_native_loras") and not clip.patcher.patches
    try:sd.load_lora_for_models(model,clip,dict(weights,orphan=torch.ones(1)),.5,.25)
    except ValueError:pass
    else:raise AssertionError("orphan accepted")
    print(path.name,len(wanted_model),len(wanted_clip),len(weights),"complete, MODEL-only/CLIP isolated",flush=True)
    del weights,canonical,expected,active,active_clip,model_only,groups,groups2
    gc.collect()
