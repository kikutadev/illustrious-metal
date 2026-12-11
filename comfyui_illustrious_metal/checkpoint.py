"""Inspect SDXL metadata and load CLIP/VAE without allocating a Torch U-Net."""
from pathlib import Path
import uuid

import torch
import comfy.model_management as model_management

from .adapters import install_native_lora_keys, install_strict_loader, collect_native_lora, apply_clip_loras
from .control import install_control_lora_source
from .native_diffusion import NativeDiffusion
from .native_model import wrap_model

def load_native_checkpoint(checkpoint, command, embedding_directory, loras=None, *, native_vae=False):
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
            elif not (native_vae and name.startswith("first_stage_model.")):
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
    _,clip,vae,_=sd.load_state_dict_guess_config(weights,output_model=False,output_vae=not native_vae,embedding_directory=embedding_directory,metadata=metadata)
    if native_vae:
        from .nodes import NativeVAE
        vae=NativeVAE(checkpoint)
    if clip is None or vae is None:
        raise ValueError("Checkpoint must include CLIP and VAE")
    from comfy import lora
    model.native_clip_aliases=lora.model_lora_keys_clip(clip.cond_stage_model,{})
    install_strict_loader()
    del weights
    if sum(p.numel() for p in model.diffusion_model.parameters())!=0:
        raise RuntimeError("Native loader unexpectedly instantiated UNet weights")
    return wrap_model(patcher,checkpoint,command),apply_clip_loras(clip,loras),vae
