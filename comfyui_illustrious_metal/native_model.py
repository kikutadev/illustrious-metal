"""Comfy MODEL integration: validate and scope native sampling wrappers."""
from pathlib import Path
from threading import Lock

import torch
import comfy.model_management as model_management

from .adapters import patched_command
from .control import check_control_models, control_overlay_command, reserve_control_lora_memory
from .native_diffusion import NativeDiffusion
from .predictor import Predictor


def _check_model(patcher, checkpoint, wrapped=False):
    from comfy import model_base
    if type(patcher.model) is not model_base.SDXL or patcher.model.model_type != model_base.ModelType.EPS:
        raise ValueError("Native MODEL requires an SDXL EPS base checkpoint")
    init = getattr(patcher,"cached_patcher_init",None)
    source = getattr(patcher.model,"native_checkpoint",None) or (init[1][0] if init and init[1] else None)
    if source is None or Path(source).resolve() != Path(checkpoint).resolve():
        raise ValueError("Native checkpoint must be the same standard CheckpointLoaderSimple file")
    for key in ("patches","hook_patches","weight_wrapper_patches"):
        if getattr(patcher,key,None):
            raise ValueError(f"Unsupported MODEL modifications: {key}. Apply U-Net LoRA through native LoRA nodes.")
    object_patches=getattr(patcher,"object_patches",{})
    if object_patches:
        from comfy.model_sampling import ModelSamplingDiscrete
        if set(object_patches)!={"model_sampling"} or not isinstance(
                object_patches["model_sampling"],ModelSamplingDiscrete):
            raise ValueError("Unsupported MODEL object patch; only discrete model_sampling is supported")
    if patcher.model_options.get("model_function_wrapper"):
        raise ValueError("Existing MODEL function wrapper is unsupported")
    options = patcher.model_options.get("transformer_options",{})
    if options.get("patches") or options.get("patches_replace"):
        raise ValueError("Existing transformer patches are unsupported")
    for table in (getattr(patcher,"wrappers",{}),options.get("wrappers",{})):
        for kind, groups in table.items():
            if groups and (not wrapped or kind not in ("outer_sample","diffusion_model") or set(groups)!={"illustrious_metal"}):
                raise ValueError("Other MODEL wrappers are unsupported")
    if getattr(patcher,"injections",{}) or getattr(patcher,"additional_models",{}):
        raise ValueError("Injected or additional MODELs are unsupported")


def source_identity(checkpoint, command):
    paths=[checkpoint,command[0]]
    paths.extend(command[i+1] for i,flag in enumerate(command[:-1]) if flag=="--lora")
    result=[]
    for path in paths:
        resolved=Path(path).resolve(strict=True)
        stat=resolved.stat()
        result.append((str(resolved),stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns))
    return tuple(result)


def wrap_model(model, checkpoint, command):
    from comfy.patcher_extension import WrappersMP
    _check_model(model,checkpoint)
    patched = model.clone()
    command = tuple(command)
    identity=source_identity(checkpoint,command)
    lock = Lock()
    active = None

    def outer(executor,*args,**kwargs):
        nonlocal active
        patcher=executor.class_obj.model_patcher
        _check_model(patcher,checkpoint,wrapped=True)
        if source_identity(checkpoint,command)!=identity:
            raise ValueError("Illustrious MODEL files changed; reload MODEL")
        if not lock.acquire(blocking=False):
            raise RuntimeError("Concurrent Illustrious Metal sampling is unsupported")
        try:
            with patched_command(command,patcher) as cmd:
                controls=check_control_models(executor.class_obj.conds,isinstance(patcher.model.diffusion_model,NativeDiffusion))
                with control_overlay_command(cmd,patcher.model,controls) as effective:
                    with reserve_control_lora_memory(controls,getattr(patcher.model,"native_control_shared_bytes",0)), Predictor(effective).session() as predictor:
                        active = predictor
                        return executor(*args,**kwargs)
        finally:
            active = None
            lock.release()

    def diffusion(executor,x,timesteps=None,context=None,y=None,control=None,transformer_options=None,**kwargs):
        if active is None:
            raise RuntimeError("Native diffusion requires an active sampling session")
        options = transformer_options or {}
        if options.get("patches") or options.get("patches_replace"):
            raise ValueError("Transformer patches are unsupported by native MODEL")
        if any(v is not None for v in kwargs.values()):
            raise ValueError(f"Unsupported native UNet arguments: {sorted(kwargs)}")
        if x.ndim!=4 or x.shape[1]!=4 or context is None or y is None:
            raise ValueError("Expected SDXL latent, context and ADM")
        b,c,h,w=x.shape
        if not 1<=b<=32 or not all(8<=s<=256 and s%4==0 for s in (h,w)):
            raise ValueError("Expected SDXL latent dimensions 8–256 divisible by four (64–2048 image pixels, multiples of 32)")
        if context.ndim!=3 or context.shape[0]!=b or context.shape[2]!=2048 or not 1<=context.shape[1]<=616 or tuple(y.shape)!=(b,2816) or timesteps.numel()!=b:
            raise ValueError("Invalid SDXL context, ADM or timestep")
        times=timesteps.detach().cpu().float().reshape(-1).tolist()
        parts=[]
        i=0
        while i<b:
            model_management.throw_exception_if_processing_interrupted()
            n=2 if i+1<b and times[i]==times[i+1] else 1
            # ComfyUI may broadcast residuals across a batch. Slice only
            # full-batch tensors, preserving singletons and pop order.
            chunk=None
            if control is not None:
                chunk={key:[v[i:i+n] if isinstance(v,torch.Tensor) and v.shape[0]==b else v for v in values]
                       for key,values in control.items()}
            parts.append(active.evaluate(x[i:i+n],times[i],context[i:i+n],y[i:i+n],chunk))
            i+=n
        model_management.throw_exception_if_processing_interrupted()
        return torch.cat(parts,dim=0)
    patched.add_wrapper_with_key(WrappersMP.OUTER_SAMPLE,"illustrious_metal",outer)
    patched.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL,"illustrious_metal",diffusion)
    return patched
