"""Experimental standard MODEL wrapper for the native SDXL epsilon predictor."""
import contextlib
import json
import math
import os
import select
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch
import comfy.model_management as model_management


class Predictor:
    def __init__(self, command):
        self.command = command
        self.child = None

    @contextlib.contextmanager
    def session(self):
        if self.child is not None:
            raise RuntimeError("Concurrent Illustrious Metal sampling is unsupported")
        with tempfile.TemporaryFile() as log:
            self.child = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, bufsize=0)
            try:
                if self._read(6) != b"ready\n":
                    raise RuntimeError("Native predictor startup failed")
                yield self
            except (BrokenPipeError, EOFError, RuntimeError) as exc:
                if self.child.poll() is not None:
                    log.seek(0)
                    raise RuntimeError(f"Native predictor failed: {log.read().decode(errors='replace')[-8192:]}") from exc
                raise
            finally:
                child, self.child = self.child, None
                if child.poll() is None:
                    try:
                        child.stdin.close()
                        child.wait(timeout=3)
                    except (BrokenPipeError, subprocess.TimeoutExpired):
                        child.terminate()
                        try:
                            child.wait(timeout=3)
                        except subprocess.TimeoutExpired:
                            child.kill()
                            child.wait()
                child.stdin.close()
                child.stdout.close()

    def _read(self, count):
        chunks = bytearray()
        fd = self.child.stdout.fileno()
        while len(chunks) < count:
            model_management.throw_exception_if_processing_interrupted()
            if select.select([fd],[],[],0.25)[0]:
                data = os.read(fd,min(count-len(chunks),65536))
                if not data:
                    raise EOFError("Native predictor closed stdout")
                chunks.extend(data)
        return chunks

    def _write(self, data):
        view = memoryview(data)
        fd = self.child.stdin.fileno()
        while view:
            model_management.throw_exception_if_processing_interrupted()
            if select.select([],[fd],[],0.25)[1]:
                view = view[os.write(fd,view[:65536]):]

    def evaluate(self, x, t, context, adm):
        child = self.child
        if child is None:
            raise RuntimeError("Native predictor must run within a sampling session")
        b,c,h,w = x.shape
        header = dict(batch=b,width=w,height=h,tokens=context.shape[1],timestep=float(t))
        self._write(json.dumps(header).encode()+b"\n")
        for a in (x.permute(0,2,3,1),context,adm):
            self._write(a.detach().cpu().float().contiguous().numpy().astype("<f4",copy=False).tobytes())
        data = self._read(b*h*w*4*4)
        if len(data) != b*h*w*4*4:
            raise EOFError("Incomplete native epsilon response")
        result = np.frombuffer(data,dtype="<f4").copy().reshape(b,h,w,4).transpose(0,3,1,2)
        if not np.isfinite(result).all():
            raise RuntimeError("Nonfinite native epsilon response")
        return torch.from_numpy(np.ascontiguousarray(result)).to(x.device)


def _check_model(patcher, checkpoint, wrapped=False):
    from comfy import model_base
    if type(patcher.model) is not model_base.SDXL or patcher.model.model_type != model_base.ModelType.EPS:
        raise ValueError("Native MODEL requires an SDXL EPS base checkpoint")
    init = getattr(patcher,"cached_patcher_init",None)
    source = getattr(patcher.model,"native_checkpoint",None) or (init[1][0] if init and init[1] else None)
    if source is None or Path(source).resolve() != Path(checkpoint).resolve():
        raise ValueError("Native checkpoint must be the same standard CheckpointLoaderSimple file")
    for key in ("patches","object_patches","hook_patches","weight_wrapper_patches"):
        if getattr(patcher,key,None):
            raise ValueError(f"Unsupported MODEL modifications: {key}. Apply U-Net LoRA through native LoRA nodes.")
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


def wrap_model(model, checkpoint, command):
    from comfy.patcher_extension import WrappersMP
    _check_model(model,checkpoint)
    patched = model.clone()
    predictor = Predictor(command)
    def outer(executor,*args,**kwargs):
        _check_model(executor.class_obj.model_patcher,checkpoint,wrapped=True)
        with predictor.session():
            return executor(*args,**kwargs)
    def diffusion(executor,x,timesteps=None,context=None,y=None,control=None,transformer_options=None,**kwargs):
        options = transformer_options or {}
        if control is not None or options.get("patches") or options.get("patches_replace"):
            raise ValueError("ControlNet and transformer patches are unsupported by native MODEL")
        if any(v is not None for v in kwargs.values()):
            raise ValueError(f"Unsupported native UNet arguments: {sorted(kwargs)}")
        if x.ndim!=4 or x.shape[1]!=4 or context is None or y is None:
            raise ValueError("Expected SDXL latent, context and ADM")
        b,c,h,w=x.shape
        if not 1<=b<=32 or not all(32<=s<=256 and s%4==0 for s in (h,w)):
            raise ValueError("Expected SDXL latent dimensions 32–256 divisible by four")
        if context.ndim!=3 or context.shape[0]!=b or context.shape[2]!=2048 or not 1<=context.shape[1]<=616 or tuple(y.shape)!=(b,2816) or timesteps.numel()!=b:
            raise ValueError("Invalid SDXL context, ADM or timestep")
        times=timesteps.detach().cpu().float().reshape(-1).tolist()
        parts=[]
        i=0
        while i<b:
            model_management.throw_exception_if_processing_interrupted()
            n=2 if i+1<b and times[i]==times[i+1] else 1
            parts.append(predictor.evaluate(x[i:i+n],times[i],context[i:i+n],y[i:i+n]))
            i+=n
        model_management.throw_exception_if_processing_interrupted()
        return torch.cat(parts,dim=0)
    patched.add_wrapper_with_key(WrappersMP.OUTER_SAMPLE,"illustrious_metal",outer)
    patched.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL,"illustrious_metal",diffusion)
    return patched


class NativeDiffusion(torch.nn.Module):
    """No torch UNet weights; only the native diffusion wrapper may execute."""
    dtype = torch.float16

    def forward(self, x, timesteps=None, context=None, y=None, control=None, transformer_options=None, **kwargs):
        from comfy.patcher_extension import WrapperExecutor, WrappersMP, get_all_wrappers
        options = transformer_options or {}
        def missing(*args, **kwargs):
            raise RuntimeError("Native diffusion wrapper missing")
        wrappers = get_all_wrappers(WrappersMP.DIFFUSION_MODEL, options)
        return WrapperExecutor.new_class_executor(missing,self,wrappers).execute(x,timesteps,context,y,control,options,**kwargs)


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
        text = {k: v for k, v in tensors.items() if k.startswith(("lora_te1_", "lora_te2_"))}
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


def load_native_checkpoint(checkpoint, command, embedding_directory, loras=None):
    from comfy import model_base, model_detection, supported_models, sd, model_patcher
    from safetensors import safe_open
    # Use meta tensors for diffusion shape detection, never materialize the
    # PyTorch U-Net storage even if ComfyUI is started with --disable-mmap.
    prefix = "model.diffusion_model."
    weights = {}
    with safe_open(checkpoint,framework="pt",device="cpu") as f:
        metadata = f.metadata()
        for name in f.keys():
            if name.startswith(prefix):
                info=f.get_slice(name)
                if info.get_dtype()!="F16":
                    raise ValueError("Native loader requires FP16 diffusion weights")
                weights[name]=torch.empty(info.get_shape(),dtype=torch.float16,device="meta")
            else:
                weights[name]=f.get_tensor(name)
    if model_detection.unet_prefix_from_state_dict(weights)!=prefix:
        raise ValueError("Native loader requires an original SDXL checkpoint layout")
    config = model_detection.model_config_from_unet(weights,prefix,metadata=metadata)
    if (type(config) is not supported_models.SDXL
            or config.quant_config is not None or config.unet_config.get("in_channels")!=4
            or config.model_type(weights,prefix)!=model_base.ModelType.EPS
            or any(v.dtype!=torch.float16 for k,v in weights.items() if k.startswith(prefix))):
        raise ValueError("Native loader requires an unquantized FP16 SDXL EPS base checkpoint")
    config.unet_config["disable_unet_model_creation"]=True
    device=model_management.get_torch_device()
    config.set_inference_dtype(torch.float16,None,device=device)
    model=config.get_model(weights,prefix,device=torch.device("cpu"))
    model.diffusion_model=NativeDiffusion()
    model.native_checkpoint=str(Path(checkpoint).resolve())
    class NativePatcher(model_patcher.ModelPatcher):
        def add_patches(self, patches, strength_patch=1.0, strength_model=1.0):
            if strength_patch!=0 or strength_model!=1:
                raise ValueError("Use native LoRA nodes for model strength; standard LoRA Loader supports CLIP strength only")
            return []
    patcher=NativePatcher(model,device,torch.device("cpu"))
    # Keep ordinary ComfyUI memory estimation for activations. No UNet parameter
    # bytes are counted or moved by the patcher.
    _,clip,vae,_=sd.load_state_dict_guess_config(weights,output_model=False,embedding_directory=embedding_directory,metadata=metadata)
    if clip is None or vae is None:
        raise ValueError("Checkpoint must include CLIP and VAE")
    del weights
    if sum(p.numel() for p in model.diffusion_model.parameters())!=0:
        raise RuntimeError("Native loader unexpectedly instantiated UNet weights")
    return wrap_model(patcher,checkpoint,command),apply_clip_loras(clip,loras),vae
