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
            if alpha in weights:
                value_alpha=weights[alpha]
                if (not isinstance(value_alpha,torch.Tensor) or value_alpha.numel()!=1
                        or value_alpha.is_complex() or not math.isfinite(float(value_alpha.item()))):
                    raise ValueError("Invalid SDXL LoRA alpha: "+stem)
                used.add(alpha)
            mid=stem+".lora_mid.weight"
            if mid in weights:
                if scope!="model":raise ValueError("LoCon mid is only supported for U-Net convolutions: "+stem)
                used.add(mid)
            if scope=="model" or include_clip:
                if mid in weights:out[alias+".lora_mid.weight"]=weights[mid]
                out[alias+".lora_down.weight"]=value
                out[alias+".lora_up.weight"]=weights[up_name]
                if alpha in weights:out[alias+".alpha"]=weights[alpha]
            break
    if not destinations or used!=set(weights):
        raise ValueError("Unsupported or orphan SDXL LoRA tensors")
    return out


def validate_text_factors(weights, clip, key_map, model_keys=()):
    """Validate ordinary CLIP matrix patches before Comfy's deferred weight merge."""
    stems=[k.removesuffix(".lora_down.weight") for k in weights
           if k.endswith(".lora_down.weight") and k.removesuffix(".lora_down.weight") not in model_keys]
    if not stems:
        return
    state=clip.cond_stage_model.state_dict()
    for stem in stems:
        target=key_map[stem]
        base=state.get(target)
        down=weights[stem+".lora_down.weight"]
        up=weights[stem+".lora_up.weight"]
        if (base is None or base.ndim!=2 or down.ndim!=2 or up.ndim!=2
                or down.shape[0]<=0 or down.shape[1]!=base.shape[1]
                or tuple(up.shape)!=(base.shape[0],down.shape[0])):
            raise ValueError("Unsupported native CLIP LoRA shape: "+stem)
        if any(v.dtype not in (torch.float16,torch.bfloat16,torch.float32) for v in (down,up)):
            raise ValueError("Unsupported native CLIP LoRA dtype: "+stem)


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
            if clip is not None:
                if not math.isfinite(strength_clip) or abs(strength_clip)>3:
                    raise ValueError("CLIP LoRA strength must be finite and between -3 and 3")
                validate_text_factors(lora,clip,text,unet)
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
        if type(patch) is not LoRAAdapter:
            raise ValueError(f"Unsupported native MODEL adapter: {type(patch).__name__}")
        up, down, alpha, mid, dora, reshape = patch.weights
        if dora is not None or reshape is not None:
            raise ValueError("Native MODEL does not support DoRA/reshape")
        base=shapes[name]
        if down.ndim<2 or up.ndim<2:
            raise ValueError(f"Unsupported native LoRA factor rank for {name}")
        if mid is not None:
            rank=down.shape[0]
            if (len(base)!=4 or tuple(mid.shape)!=(rank,rank,*base[2:])
                    or down.shape[1]!=base[1] or any(v!=1 for v in down.shape[2:])):
                raise ValueError(f"Unsupported native LoCon mid shape for {name}")
            down_matches=True
        else:
            down_matches=(tuple(down.shape[1:])==base[1:] or (down.ndim==2 and down.shape[1]==math.prod(base[1:])))
        if (len(base) not in (2,4) or up.ndim not in (2,len(base)) or down.ndim not in (2,len(base))
                or not down_matches
                or up.shape[0]!=base[0]
                or down.shape[0]<=0 or up.shape[1]!=down.shape[0]
                or any(v!=1 for v in up.shape[2:])):
            raise ValueError(f"Unsupported native LoRA shape for {name}")
        stem="lora_unet_"+name[len("diffusion_model."):-len(".weight")].replace(".","_")
        factors=[(".lora_up.weight",up),(".lora_down.weight",down)]
        if mid is not None:factors.append((".lora_mid.weight",mid))
        for suffix, value in factors:
            if value.dtype not in (torch.float16,torch.bfloat16,torch.float32):
                raise ValueError("Unsupported native LoRA dtype")
            if strength!=0:
                tensors[stem+suffix]=value.detach()
        if alpha is not None:
            if not math.isfinite(float(alpha)):
                raise ValueError("Nonfinite native LoRA alpha")
            if strength!=0:
                tensors[stem+".alpha"]=torch.tensor(float(alpha),dtype=torch.float32)
    return accepted,tensors


def export_tensors(tensors):
    """Borrow independent contiguous CPU factors; copy only aliased storage."""
    packed={};seen=set()
    for key,value in tensors.items():
        tensor=value.detach().cpu().contiguous()
        storage=tensor.untyped_storage().data_ptr()
        if storage in seen:
            tensor=tensor.clone()
        seen.add(tensor.untyped_storage().data_ptr())
        packed[key]=tensor
    return packed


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
            save_file(export_tensors(tensors),str(path))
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
        # Only text factors belong to this path. Use the same pair and
        # destination validation as the ordinary ComfyUI loader.
        text = {
            key: value for key, value in tensors.items()
            if key.removeprefix("base_model.model.").startswith(
                ("text_encoder.", "text_encoder_2.", "lora_te1_", "lora_te2_"))
        }
        if not text:
            continue
        text = normalize_adapter(text, {}, key_map, include_clip=True)
        validate_text_factors(text,clip,key_map)
        stems = {k.removesuffix(".lora_down.weight") for k in text
                 if k.endswith(".lora_down.weight")}
        patches = lora.load_lora(text, key_map)
        if set(patches) != {key_map[stem] for stem in stems}:
            raise ValueError("Incomplete CLIP LoRA mapping")
        clip = clip.clone()
        if set(clip.add_patches(patches, strength)) != set(patches):
            raise ValueError("Incomplete CLIP LoRA application")
    return clip
