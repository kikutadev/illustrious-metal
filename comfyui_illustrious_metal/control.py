"""ControlNet residual layout and scoped checkpoint-backed ControlLoRA sourcing."""
import contextlib
import functools
from pathlib import Path
import tempfile

import torch
import comfy.model_management as model_management

from .native_diffusion import NativeDiffusion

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
