"""Comfy LoRA mapping and clone-local adapter serialization."""
import contextlib
import functools
import math
from pathlib import Path
import tempfile

import torch

from .native_diffusion import NativeDiffusion

def install_native_lora_keys():
    """Extend ComfyUI's key discovery for native MODELs only; don't create dummy weights."""
    from comfy import lora
    original=lora.model_lora_keys_unet
    if getattr(original,"_illustrious_native_keys",False):
        return
    @functools.wraps(original)
    def discover(model,key_map=None):
        result=original(model,{} if key_map is None else key_map)
        if isinstance(getattr(model,"diffusion_model",None),NativeDiffusion):
            def register(alias,target):
                if alias in result and result[alias]!=target:
                    raise ValueError("Conflicting native LoRA alias: "+alias)
                result[alias]=target
            for key in model.native_weight_shapes:
                stem=key[len("diffusion_model."):-len(".weight")]
                register("lora_unet_"+stem.replace(".","_"),key)
                register(key[:-len(".weight")],key)
            # Comfy's SDXL key map primarily exposes older processor aliases.
            # Accept ordinary modern PEFT/Diffusers paths on the native MODEL.
            for alias,target in list(result.items()):
                if not isinstance(target,str) or target not in model.native_weight_shapes:
                    continue
                if alias.startswith("unet.") or alias.startswith("diffusion_model."):
                    plain=alias.replace(".processor.",".")
                    if plain.endswith(".to_out"):
                        plain+=".0"
                    register(plain,target)
                    register("base_model.model."+plain,target)
                    if plain.startswith("unet."):
                        register("unet.base_model.model."+plain[len("unet."):],target)
                        register("base_model.model."+plain[len("unet."):],target)
        return result
    discover._illustrious_native_keys=True
    lora.model_lora_keys_unet=discover


# The same ordinary pair spellings supported by the native Rust planner.
PAIR_SUFFIXES=(
    (".lora_down.weight",".lora_up.weight"),
    (".lora_A.weight",".lora_B.weight"),
    (".lora_A.default.weight",".lora_B.default.weight"),
    (".lora_A",".lora_B"),
    (".lora.down.weight",".lora.up.weight"),
    ("_lora.down.weight","_lora.up.weight"),
    (".lora_linear_layer.down.weight",".lora_linear_layer.up.weight"),
)


def canonical_alias(stem,unet,clip):
    # Prefer actual Comfy aliases, including its original SDXL mapping.
    if stem in unet:return "model",stem,unet[stem]
    if stem in clip:return "clip",stem,clip[stem]
    normalized=stem.removeprefix("base_model.model.")
    for prefix,kind in (("unet.","lora_unet_"),("diffusion_model.","lora_unet_"),
                        ("text_encoder.","lora_te1_"),("text_encoder_2.","lora_te2_")):
        if normalized.startswith(prefix):
            rest=normalized[len(prefix):].removeprefix("base_model.model.").replace(".processor.",".")
            if kind=="lora_unet_" and rest.endswith(".to_out"):rest+=".0"
            normalized=kind+rest.replace(".","_")
            break
    else:
        if normalized.startswith(("down_blocks.","up_blocks.","mid_block.","conv_in","conv_out","time_embedding.","add_embedding.")):
            normalized="lora_unet_"+normalized.replace(".","_")
    if normalized in unet:return "model",normalized,unet[normalized]
    if normalized in clip:return "clip",normalized,clip[normalized]
    raise ValueError("Unmapped native SDXL LoRA target: "+stem)


def normalize_adapter(weights,unet,clip,include_clip):
    """Fail closed on incomplete/duplicate pairs, preserving the exact factors."""
    used=set();destinations=set();out={}
    for key,value in weights.items():
        for down,up in PAIR_SUFFIXES:
            if not key.endswith(down):continue
            stem=key[:-len(down)]
            scope,alias,target=canonical_alias(stem,unet,clip)
            if not isinstance(target,str):
                raise ValueError("Unsupported sliced SDXL LoRA target: "+stem)
            destination=(scope,target)
            if destination in destinations:
                raise ValueError("Duplicate SDXL LoRA target: "+stem)
            destinations.add(destination)
            up_name=stem+up
            if up_name not in weights:raise ValueError("Missing SDXL LoRA up factor: "+stem)
            used.update((key,up_name))
            alpha=stem+".alpha"
            if alpha in weights:used.add(alpha)
            if scope=="model" or include_clip:
                out[alias+".lora_down.weight"]=value
                out[alias+".lora_up.weight"]=weights[up_name]
                if alpha in weights:out[alias+".alpha"]=weights[alpha]
            break
    if not destinations or used!=set(weights):
        raise ValueError("Unsupported or orphan SDXL LoRA tensors")
    return out


def install_strict_loader():
    from comfy import sd,lora as lora_api
    original=sd.load_lora_for_models
    if getattr(original,"_illustrious_native_strict",False):return
    @functools.wraps(original)
    def load(model,clip,lora,strength_model,strength_clip,*args,**kwargs):
        if model is not None and isinstance(getattr(model.model,"diffusion_model",None),NativeDiffusion):
            unet=lora_api.model_lora_keys_unet(model.model,{})
            text=(lora_api.model_lora_keys_clip(clip.cond_stage_model,{}) if clip is not None
                  else model.model.native_clip_aliases)
            lora=normalize_adapter(lora,unet,text,clip is not None)
        return original(model,clip,lora,strength_model,strength_clip,*args,**kwargs)
    load._illustrious_native_strict=True
    sd.load_lora_for_models=load


def collect_native_lora(patches, shapes, strength, strength_model):
    """Translate ComfyUI's ordinary low-rank patches without materializing UNet weights."""
    from comfy.weight_adapter.lora import LoRAAdapter
    if not math.isfinite(strength) or abs(strength)>3 or strength_model!=1:
        raise ValueError("Native LoRA requires finite strength in [-3,3] and unchanged base strength")
    tensors, accepted = {}, []
    for key, patch in patches.items():
        name = key if isinstance(key,str) else key[0]
        if not name.startswith("diffusion_model."):
            continue  # CLIP is applied independently by ComfyUI.
        if not isinstance(key,str) or name not in shapes:
            raise ValueError(f"Unsupported native MODEL patch target: {name}")
        accepted.append(key)
        if strength==0:
            continue
        if type(patch) is not LoRAAdapter:
            raise ValueError(f"Unsupported native MODEL adapter: {type(patch).__name__}")
        up, down, alpha, mid, dora, reshape = patch.weights
        if any(v is not None for v in (mid,dora,reshape)):
            raise ValueError("Native MODEL supports ordinary LoRA only, not mid/DoRA/reshape")
        base=shapes[name]
        if (len(base) not in (2,4) or up.ndim not in (2,len(base)) or down.ndim not in (2,len(base))
                or (tuple(down.shape[1:])!=base[1:] and not (down.ndim==2 and down.shape[1]==math.prod(base[1:])))
                or up.shape[0]!=base[0]
                or down.shape[0]<=0 or up.shape[1]!=down.shape[0]
                or any(v!=1 for v in up.shape[2:])):
            raise ValueError(f"Unsupported native LoRA shape for {name}")
        stem="lora_unet_"+name[len("diffusion_model."):-len(".weight")].replace(".","_")
        for suffix, value in ((".lora_up.weight",up),(".lora_down.weight",down)):
            if value.dtype not in (torch.float16,torch.bfloat16,torch.float32):
                raise ValueError("Unsupported native LoRA dtype")
            tensors[stem+suffix]=value.detach()
        if alpha is not None:
            if not math.isfinite(float(alpha)):
                raise ValueError("Nonfinite native LoRA alpha")
            tensors[stem+".alpha"]=torch.tensor(float(alpha),dtype=torch.float32)
    return accepted,tensors


@contextlib.contextmanager
def patched_command(command, patcher):
    """Serialize clone-local adapters only for the duration of sampling."""
    groups=patcher.get_attachment("illustrious_native_loras") or ()
    if not groups:
        yield command
        return
    from safetensors.torch import save_file
    with tempfile.TemporaryDirectory(prefix="illustrious-metal-loras-") as tmp:
        cmd=list(command)
        for i,(strength,tensors) in enumerate(groups):
            path=Path(tmp)/f"{i}.safetensors"
            save_file({k:v.cpu().contiguous().clone() for k,v in tensors.items()},str(path))
            cmd.extend(["--lora",str(path),"--lora-scale",str(strength),"--lora-clip-scale","0"])
        yield cmd


def apply_clip_loras(clip, loras):
    """Use ComfyUI's CLIP patches; native U-Net consumes the same adapter files."""
    from comfy import lora, utils
    key_map = lora.model_lora_keys_clip(clip.cond_stage_model, {})
    for path, model_strength, *strengths in loras or ():
        strength = strengths[0] if strengths and strengths[0] is not None else model_strength
        if not math.isfinite(strength) or abs(strength)>3:
            raise ValueError("CLIP LoRA strength must be finite and between -3 and 3")
        if strength == 0:
            continue
        tensors = utils.load_torch_file(str(path), safe_load=True)
        text = {}
        suffixes=(
            (".lora_A.default.weight",".lora_down.weight"),
            (".lora_B.default.weight",".lora_up.weight"),
            (".lora_A.weight",".lora_down.weight"),
            (".lora_B.weight",".lora_up.weight"),
            (".lora_A",".lora_down.weight"),
            (".lora_B",".lora_up.weight"),
            (".lora.down.weight",".lora_down.weight"),
            (".lora.up.weight",".lora_up.weight"),
            ("_lora.down.weight",".lora_down.weight"),
            ("_lora.up.weight",".lora_up.weight"),
            (".lora_linear_layer.down.weight",".lora_down.weight"),
            (".lora_linear_layer.up.weight",".lora_up.weight"),
            (".lora_down.weight",".lora_down.weight"),
            (".lora_up.weight",".lora_up.weight"),
            (".alpha",".alpha"),
        )
        for key, value in tensors.items():
            normalized = key.removeprefix("base_model.model.")
            dotted=normalized.startswith(("text_encoder.", "text_encoder_2."))
            if not dotted and not normalized.startswith(("lora_te1_","lora_te2_")):
                continue
            for suffix, canonical in suffixes:
                if normalized.endswith(suffix):
                    stem=normalized[:-len(suffix)]
                    if dotted:
                        prefix, _, rest=stem.partition(".")
                        rest=rest.removeprefix("base_model.model.")
                        stem=("lora_te1_" if prefix=="text_encoder" else "lora_te2_")+rest.replace(".","_")
                    normalized=stem+canonical
                    break
            else:
                raise ValueError("Unsupported CLIP LoRA tensor")
            if normalized in text:
                raise ValueError("Duplicate CLIP LoRA tensor")
            text[normalized]=value
        if not text:
            continue
        stems = {k.split(".", 1)[0] for k in text}
        if any(stem not in key_map for stem in stems):
            raise ValueError("Unsupported CLIP LoRA target")
        patches = lora.load_lora(text, key_map)
        if set(patches) != {key_map[stem] for stem in stems}:
            raise ValueError("Incomplete CLIP LoRA mapping")
        clip = clip.clone()
        if set(clip.add_patches(patches, strength)) != set(patches):
            raise ValueError("Incomplete CLIP LoRA application")
    return clip
