"""Experimental standard MODEL wrapper for the native SDXL epsilon predictor."""
import contextlib
import functools
import logging
import json
import math
import os
import select
from pathlib import Path
import subprocess
import tempfile
import uuid

import numpy as np
import torch
import comfy.model_management as model_management


def check_control_models(conds, native_only):
    if not native_only:
        return []
    from comfy.controlnet import ControlLora
    found={}
    for group in conds.values():
        for entry in group:
            control=entry.get("control")
            while control is not None:
                if isinstance(control,ControlLora):
                    found[id(control)]=control
                control=getattr(control,"previous_controlnet",None)
    return list(found.values())


@contextlib.contextmanager
def reserve_control_lora_memory(controls,shared_bytes):
    """Account for copied base weights in Comfy's sampling memory estimate."""
    originals=[]
    try:
        for control in controls:
            old=control.inference_memory_requirements
            existed="inference_memory_requirements" in vars(control)
            previous=vars(control).get("inference_memory_requirements")
            originals.append((control,existed,previous))
            control.inference_memory_requirements=lambda dtype, old=old:old(dtype)+shared_bytes
        yield
    finally:
        for control,existed,previous in reversed(originals):
            if existed:
                control.inference_memory_requirements=previous
            else:
                del control.inference_memory_requirements


def install_control_lora_source():
    """Let upstream ControlLoRA copy only its shared checkpoint tensors.

    The ordinary native MODEL stays weightless. The control network itself
    owns its MPS parameters; only its down/middle path is materialized.
    """
    from comfy.controlnet import ControlLora
    from safetensors import safe_open
    original=ControlLora.pre_run
    if getattr(original,"_illustrious_native_source",False):
        return

    @functools.wraps(original)
    def pre_run(control,model,percent_to_timestep_function):
        if not isinstance(model.diffusion_model,NativeDiffusion):
            return original(control,model,percent_to_timestep_function)
        prefix="model.diffusion_model."
        device=model_management.get_torch_device()
        with contextlib.ExitStack() as stack:
            f=stack.enter_context(safe_open(model.native_checkpoint,framework="pt",device="cpu"))
            overlay_path=getattr(model,"native_control_overlay",None)
            overlay=stack.enter_context(safe_open(overlay_path,framework="pt",device="cpu")) if overlay_path else None
            modified=set(overlay.keys()) if overlay is not None else set()
            class SharedWeights:
                def __iter__(self):
                    return (k[len(prefix):] for k in f.keys()
                            if k.startswith(prefix) and k[len(prefix):].startswith(
                                ("input_blocks.","middle_block.","time_embed.","label_emb.")))
                def __getitem__(self,key):
                    tensor=overlay.get_tensor(key) if key in modified else f.get_tensor(prefix+key)
                    return tensor.to(device=device,dtype=model.get_dtype())
                def state_dict(self):
                    return self

            class ControlSource:
                diffusion_model=SharedWeights()
                def __getattr__(self,key):
                    return getattr(model,key)

            return original(control,ControlSource(),percent_to_timestep_function)
    pre_run._illustrious_native_source=True
    ControlLora.pre_run=pre_run


@contextlib.contextmanager
def control_overlay_command(command,model,controls):
    if not controls or not any(arg=="--lora-scale" and float(command[i+1])!=0
                               for i,arg in enumerate(command)):
        yield command
        return
    with tempfile.TemporaryDirectory(prefix="illustrious-control-overlay-") as tmp:
        path=str(Path(tmp)/"shared.safetensors")
        previous=getattr(model,"native_control_overlay",None)
        model.native_control_overlay=path
        try:
            yield [*command,"--control-overlay",path]
        finally:
            if previous is None:
                del model.native_control_overlay
            else:
                model.native_control_overlay=previous


def control_entries(control, batch, height, width):
    """Map ComfyUI pop-order residuals to SDXL's block boundaries, without mutating lists."""
    if control is None:
        return [None]*19
    if not isinstance(control,dict) or set(control)-{"input","middle","output"}:
        raise ValueError("Unsupported SDXL control residual container")
    channels=(320,320,320,320,640,640,640,1280,1280)
    entries=[None]*19
    for name,offset,count in (("input",0,9),("middle",9,1),("output",10,9)):
        values=control.get(name,[])
        if not isinstance(values,(list,tuple)):
            raise ValueError(f"Unsupported SDXL control residual list: {name}")
        # ComfyUI's SDXL T2I adapter includes a leading unused None.
        # The reference U-Net pops only its actual block count.
        excess=max(0,len(values)-count)
        if any(v is not None for v in values[:excess]):
            raise ValueError(f"Unsupported SDXL control residual count: {name}")
        for i,tensor in enumerate(reversed(values[excess:])):
            if tensor is None:
                continue
            block=i if name=="input" else 8 if name=="middle" else 8-i
            scale=1 if block<3 else 2 if block<6 else 4
            shape=(batch,channels[block],height//scale,width//scale)
            if (not isinstance(tensor,torch.Tensor) or tensor.ndim!=4
                    or any(a not in (1,b) for a,b in zip(tensor.shape,shape))
                    or tensor.shape[1]!=shape[1] or not tensor.is_floating_point()):
                raise ValueError(f"Invalid SDXL {name} control residual {i}: expected broadcastable {shape}")
            entries[offset+i]=tensor.expand(shape)
    return entries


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
                if child.returncode==0:
                    log.seek(0)
                    diagnostics=log.read().decode(errors='replace').strip()
                    if diagnostics:
                        logging.info("Illustrious Metal predictor: %s",diagnostics[-8192:])

    def _read(self, count):
        chunks = bytearray(count)
        view = memoryview(chunks)
        fd = self.child.stdout.fileno()
        while view:
            model_management.throw_exception_if_processing_interrupted()
            if select.select([fd],[],[],0.25)[0]:
                n = os.readv(fd,[view[:65536]])
                if not n:
                    raise EOFError("Native predictor closed stdout")
                view=view[n:]
        return chunks

    def _write(self, data):
        view = memoryview(data)
        fd = self.child.stdin.fileno()
        while view:
            model_management.throw_exception_if_processing_interrupted()
            if select.select([],[fd],[],0.25)[1]:
                view = view[os.write(fd,view[:65536]):]

    def _write_tensor(self, tensor, half=False):
        # Keep the contiguous CPU array alive during the pipe write. Avoid
        # copying every large ControlNet residual again via ndarray.tobytes().
        cpu=tensor.detach().cpu()
        if half:
            if cpu.dtype!=torch.float16:
                raise ValueError("Half control wire requires FP16 input")
        else:
            cpu=cpu.float()
        array=cpu.contiguous().numpy().astype("<f2" if half else "<f4",copy=False)
        self._write(memoryview(array).cast("B"))

    def evaluate(self, x, t, context, adm, control=None):
        child = self.child
        if child is None:
            raise RuntimeError("Native predictor must run within a sampling session")
        b,c,h,w = x.shape
        header = dict(batch=b,width=w,height=h,tokens=context.shape[1],timestep=float(t))
        entries=control_entries(control,b,h,w)
        mask=sum(1<<i for i,value in enumerate(entries) if value is not None)
        half_mask=sum(1<<i for i,value in enumerate(entries)
                      if value is not None and value.dtype==torch.float16)
        if mask:
            header["control"]=mask
        if half_mask:
            header["control_half"]=half_mask
        self._write(json.dumps(header).encode()+b"\n")
        for a in (x.permute(0,2,3,1),context,adm):
            self._write_tensor(a)
        for i,value in enumerate(entries):
            if value is not None:
                self._write_tensor(value.permute(0,2,3,1),bool(half_mask & (1<<i)))
        data = self._read(b*h*w*4*4)
        if len(data) != b*h*w*4*4:
            raise EOFError("Incomplete native epsilon response")
        result = np.frombuffer(data,dtype="<f4").reshape(b,h,w,4).transpose(0,3,1,2)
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
            for key in model.native_weight_shapes:
                stem=key[len("diffusion_model."):-len(".weight")]
                result["lora_unet_"+stem.replace(".","_")]=key
                result[key[:-len(".weight")]]=key
            # Comfy's SDXL key map primarily exposes older processor aliases.
            # Accept ordinary modern PEFT/Diffusers paths on the native MODEL.
            for alias,target in list(result.items()):
                if not isinstance(target,str) or target not in model.native_weight_shapes:
                    continue
                if alias.startswith("unet.") or alias.startswith("diffusion_model."):
                    plain=alias.replace(".processor.",".")
                    if plain.endswith(".to_out"):
                        plain+=".0"
                    result[plain]=target
                    result["base_model.model."+plain]=target
                    if plain.startswith("unet."):
                        result["unet.base_model.model."+plain[len("unet."):]]=target
                        result["base_model.model."+plain[len("unet."):]]=target
        return result
    discover._illustrious_native_keys=True
    lora.model_lora_keys_unet=discover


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


def wrap_model(model, checkpoint, command):
    from comfy.patcher_extension import WrappersMP
    _check_model(model,checkpoint)
    patched = model.clone()
    predictor = Predictor(command)
    def outer(executor,*args,**kwargs):
        patcher=executor.class_obj.model_patcher
        _check_model(patcher,checkpoint,wrapped=True)
        if predictor.child is not None:
            raise RuntimeError("Concurrent Illustrious Metal sampling is unsupported")
        with patched_command(command,patcher) as cmd:
            controls=check_control_models(executor.class_obj.conds,isinstance(patcher.model.diffusion_model,NativeDiffusion))
            with control_overlay_command(cmd,patcher.model,controls) as effective:
                predictor.command=effective
                try:
                    with reserve_control_lora_memory(controls,getattr(patcher.model,"native_control_shared_bytes",0)), predictor.session():
                        return executor(*args,**kwargs)
                finally:
                    predictor.command=command
    def diffusion(executor,x,timesteps=None,context=None,y=None,control=None,transformer_options=None,**kwargs):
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
            parts.append(predictor.evaluate(x[i:i+n],times[i],context[i:i+n],y[i:i+n],chunk))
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
    model.native_weight_shapes={k[len("model."):]:tuple(v.shape) for k,v in weights.items()
                                if k.startswith(prefix) and k.endswith(".weight")}
    model.native_control_shared_bytes=sum(v.numel()*v.element_size() for k,v in weights.items()
        if k.startswith(prefix) and k[len(prefix):].startswith(("input_blocks.","middle_block.","time_embed.","label_emb.")))
    install_native_lora_keys()
    install_control_lora_source()
    class NativePatcher(model_patcher.ModelPatcher):
        def clone_has_same_weights(self, clone, *args, **kwargs):
            if (self.get_attachment("illustrious_native_loras") or
                    clone.get_attachment("illustrious_native_loras")):
                if self.patches_uuid!=clone.patches_uuid:
                    return False
            return super().clone_has_same_weights(clone,*args,**kwargs)

        def add_patches(self, patches, strength_patch=1.0, strength_model=1.0):
            accepted,tensors=collect_native_lora(patches,self.model.native_weight_shapes,strength_patch,strength_model)
            if tensors:
                old=self.get_attachment("illustrious_native_loras") or ()
                self.set_attachments("illustrious_native_loras",old+((strength_patch,tensors),))
                self.patches_uuid=uuid.uuid4()
            return accepted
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
