"""ComfyUI node contracts and input adaptation."""
from pathlib import Path

import folder_paths
import numpy as np

from . import render_client
from .render_client import SDXL_LATENT_SCALE


def _files(kind):
    return [name for name in folder_paths.get_filename_list(kind)
            if name.lower().endswith(".safetensors")]


def _signature(path):
    stat = Path(path).stat()
    return (str(Path(path).resolve()), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


class IllustriousMetalLoRA:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "lora_name": (_files("loras"),),
            "strength": ("FLOAT", {"default": 0.8, "min": -3.0, "max": 3.0, "step": 0.05}),
        }, "optional": {"previous": ("ILLUSTRIOUS_METAL_LORAS",),
                        "strength_clip": ("FLOAT", {"default": 0.8, "min": -3.0, "max": 3.0, "step": 0.05})}}

    RETURN_TYPES = ("ILLUSTRIOUS_METAL_LORAS",)
    FUNCTION = "append"
    CATEGORY = "Illustrious Metal"

    @classmethod
    def IS_CHANGED(cls, lora_name, **kwargs):
        return _signature(folder_paths.get_full_path_or_raise("loras", lora_name))

    def append(self, lora_name, strength, previous=None, strength_clip=None):
        path = folder_paths.get_full_path_or_raise("loras", lora_name)
        spec = (path, strength) if strength_clip is None else (path, strength, strength_clip)
        return (tuple(previous or ()) + (spec,),)


class IllustriousMetalGenerate:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "checkpoint": (_files("checkpoints"),),
            "positive": ("STRING", {"multiline": True, "default": "masterpiece, best quality, adult woman, silver hair, blue eyes, gentle smile, clean lineart, soft afternoon light"}),
            "negative": ("STRING", {"multiline": True, "default": "worst quality, low quality, bad anatomy, bad hands, watermark, text"}),
            "width": ("INT", {"default": 1024, "min": 256, "max": 2048, "step": 32}),
            "height": ("INT", {"default": 1536, "min": 256, "max": 2048, "step": 32}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
            "steps": ("INT", {"default": 20, "min": 2, "max": 100}),
            "cfg": ("FLOAT", {"default": 6.0, "min": 1.0, "max": 30.0, "step": 0.1}),
            "sampler": (["dpmpp_2m", "euler", "euler_ancestral"],),
            "scheduler": (["karras", "normal", "ays", "trailing"],),
        }, "optional": {"loras": ("ILLUSTRIOUS_METAL_LORAS",)}}

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "metrics_json")
    FUNCTION = "generate"
    CATEGORY = "Illustrious Metal"

    @classmethod
    def IS_CHANGED(cls, checkpoint, **kwargs):
        binary, tokenizer = render_client._engine()
        return tuple(_signature(p) for p in (folder_paths.get_full_path_or_raise("checkpoints", checkpoint), binary, tokenizer / "vocab.json", tokenizer / "merges.txt"))

    generate = staticmethod(render_client.generate)


def _array(tensor):
    return tensor.detach().cpu().float().numpy()


def _conditioning_array(conditioning):
    if len(conditioning) != 1:
        raise ValueError("Only one global SDXL CONDITIONING entry is supported")
    tokens, meta = conditioning[0]
    allowed = {"pooled_output","width","height","crop_w","crop_h","target_width","target_height"}
    unknown = set(meta) - allowed
    if unknown:
        raise ValueError("Unsupported CONDITIONING metadata: "+", ".join(sorted(unknown)))
    ctx = _array(tokens)
    pooled = _array(meta["pooled_output"]) if meta.get("pooled_output") is not None else None
    if ctx.ndim != 3 or ctx.shape[0] != 1 or ctx.shape[2] != 2048 or not 77 <= ctx.shape[1] <= 8*77 or ctx.shape[1]%77:
        raise ValueError("Expected SDXL context [1,77*N,2048], N=1..8")
    if pooled is None or pooled.shape != (1,1280):
        raise ValueError("Expected SDXL pooled_output [1,1280]")
    w,h = meta.get("width",768),meta.get("height",768)
    sizes = (h,w,meta.get("crop_h",0),meta.get("crop_w",0),meta.get("target_height",h),meta.get("target_width",w))
    if any(type(v) is not int or not 0 <= v <= 16384 for v in sizes) or any(sizes[i] == 0 for i in (0,1,4,5)):
        raise ValueError("Invalid SDXL conditioning dimensions")
    arr = np.concatenate([ctx.ravel(),pooled.ravel()])
    if not np.isfinite(arr).all():
        raise ValueError("Nonfinite CONDITIONING")
    return arr,sizes


def _sdxl_schedule(sigmas):
    s = _array(sigmas)
    if s.ndim != 1 or not 3 <= s.size <= 101 or not np.isfinite(s).all():
        raise ValueError("Expected a finite 1-D SIGMAS tensor with 2–100 steps")
    if s[-1] != 0 or not (s[:-1] > s[1:]).all():
        raise ValueError("SIGMAS must strictly decrease to zero")
    betas = np.linspace(np.sqrt(0.00085), np.sqrt(0.012), 1000, dtype=np.float64)**2
    alpha = np.cumprod(1 - betas)
    train = np.sqrt((1 - alpha) / alpha).astype(np.float32)
    if s[0] > train[-1] * 1.001 or s[-2] < train[0] * 0.999:
        raise ValueError("SIGMAS outside the standard SDXL training range")
    times = np.abs(np.log(train[:, None]) - np.log(s[None, :-1])).argmin(axis=0)
    return {"sigmas": s.tolist(), "timesteps": times.tolist()}


class IllustriousMetalSample(IllustriousMetalGenerate):
    DECODE_IMAGE = True

    @classmethod
    def INPUT_TYPES(cls):
        inputs = super().INPUT_TYPES()
        required = inputs["required"]
        required.pop("width")
        required.pop("height")
        required["latent_image"] = ("LATENT",)
        inputs["optional"]["noise"] = ("NOISE",)
        inputs["optional"]["sigmas"] = ("SIGMAS",)
        return inputs

    RETURN_TYPES = ("IMAGE", "STRING", "LATENT")
    RETURN_NAMES = ("image", "metrics_json", "latent")
    FUNCTION = "sample"

    def sample(self, checkpoint, positive, negative, seed, steps, cfg, sampler,
               scheduler, latent_image, loras=None, noise=None, sigmas=None, conditions=None):
        samples = _array(latent_image["samples"])
        if samples.ndim != 4 or samples.shape[1] != 4 or not 1 <= samples.shape[0] <= 16:
            raise ValueError("Expected SDXL LATENT [B,4,H,W] with batch size 1–16")
        if "noise_mask" in latent_image or not np.isfinite(samples).all():
            raise ValueError("Expected a finite, unmasked LATENT")
        nonempty = np.any(samples != 0)
        height, width = samples.shape[2] * 8, samples.shape[3] * 8
        if min(width,height) < 256 or max(width,height) > 2048 or width % 32 or height % 32:
            raise ValueError("Expected dimensions 256–2048 divisible by 32")
        noise_array = None
        if noise is not None:
            if sampler == "euler_ancestral":
                raise ValueError("External NOISE currently requires a deterministic sampler")
            n = _array(noise.generate_noise(latent_image))
            if n.shape != samples.shape or not np.isfinite(n).all():
                raise ValueError("NOISE must match LATENT shape and be finite")
            noise_array = np.ascontiguousarray(n.transpose(0,2,3,1))
        schedule = None
        if sigmas is not None:
            schedule = _sdxl_schedule(sigmas)
            steps = len(schedule["timesteps"])
        if nonempty and schedule is None:
            raise ValueError("Nonempty LATENT requires explicit SIGMAS")
        clean = None
        if nonempty or (schedule is not None and schedule["sigmas"][0] < 14.61464 * 0.999):
            clean = np.ascontiguousarray(samples.transpose(0,2,3,1) * SDXL_LATENT_SCALE)
        if samples.shape[0] > 1:
            if conditions is not None:
                raise ValueError("External CONDITIONING currently supports single-image LATENT")
            if clean is not None:
                raise ValueError("Batch sampling currently requires empty LATENT and full denoise")
            result = render_client._batch_generate(checkpoint,positive,negative,width,height,seed,steps,cfg,sampler,scheduler,loras,samples.shape[0],noise_array,schedule,decode_image=self.DECODE_IMAGE)
        else:
            result = self.generate(checkpoint, positive, negative, width, height, seed,
                                   steps, cfg, sampler, scheduler, loras,
                                   noise_array=noise_array, explicit_schedule=schedule, return_latent=True, clean_latent=clean, decode_image=self.DECODE_IMAGE, conditions=conditions)
        return result if self.DECODE_IMAGE else (result[2],result[1])


class IllustriousMetalLatent(IllustriousMetalSample):
    DECODE_IMAGE = False
    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("latent", "metrics_json")


class IllustriousMetalConditionedSample(IllustriousMetalSample):
    DECODE_IMAGE = False
    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("latent", "metrics_json")
    FUNCTION = "sample_conditioned"

    @classmethod
    def INPUT_TYPES(cls):
        inputs = super().INPUT_TYPES()
        inputs["required"]["positive"] = ("CONDITIONING",)
        inputs["required"]["negative"] = ("CONDITIONING",)
        return inputs

    def sample_conditioned(self,checkpoint,positive,negative,seed,steps,cfg,sampler,scheduler,latent_image,loras=None,noise=None,sigmas=None):
        pos,ps = _conditioning_array(positive)
        neg,ns = _conditioning_array(negative)
        if ps != ns:
            raise ValueError("Positive and negative SDXL size metadata must match")
        for _,strength,*clip in loras or ():
            if (clip[0] if clip and clip[0] is not None else strength) != 0:
                raise ValueError("CLIP LoRA must be applied upstream; set native strength_clip to zero")
        return self.sample(checkpoint,"","",seed,steps,cfg,sampler,scheduler,latent_image,loras,noise,sigmas,conditions=(pos,neg,ps))


class IllustriousMetalEdit(IllustriousMetalGenerate):
    @classmethod
    def INPUT_TYPES(cls):
        inputs = super().INPUT_TYPES()
        required = inputs["required"]
        required.pop("width")
        required.pop("height")
        required["image"] = ("IMAGE",)
        required["denoise"] = ("FLOAT", {"default": 0.5, "min": 0.01, "max": 1.0, "step": 0.01})
        inputs["optional"]["mask"] = ("MASK",)
        return inputs

    FUNCTION = "edit"

    def edit(self, checkpoint, positive, negative, image, denoise, seed, steps,
             cfg, sampler, scheduler, loras=None, mask=None):
        if image.ndim != 4 or image.shape[0] != 1 or image.shape[-1] != 3:
            raise ValueError("Expected one RGB IMAGE [1,H,W,3]")
        height, width = image.shape[1:3]
        if min(width,height) < 256 or width % 32 or height % 32:
            raise ValueError("Resize the image to dimensions >=256 divisible by 32")
        return self.generate(checkpoint, positive, negative, width, height, seed,
                             steps, cfg, sampler, scheduler, loras,
                             init_image=image, mask=mask, denoise=denoise)


class NativeVAE:
    def __init__(self,checkpoint):
        self.checkpoint=str(checkpoint)
        self.signature=(_signature(checkpoint),_signature(render_client._binary()))

    def _call(self,tensor,encode):
        if self.signature!=(_signature(self.checkpoint),_signature(render_client._binary())):
            raise ValueError("Illustrious VAE files changed; reload checkpoint")
        return render_client.vae_io(self.checkpoint,tensor,encode)

    def encode(self,pixels):
        return self._call(pixels,True)

    def decode(self,samples):
        return self._call(samples,False)

    def encode_tiled(self,*args,**kwargs):
        raise ValueError("Use ordinary VAEEncode with native Illustrious VAE")

    def decode_tiled(self,*args,**kwargs):
        raise ValueError("Use ordinary VAEDecode with native Illustrious VAE")

    def temporal_compression_decode(self):
        return None

    def spacial_compression_decode(self):
        return 8


class IllustriousMetalVAELoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"checkpoint":(_files("checkpoints"),)}}
    RETURN_TYPES=("VAE",)
    FUNCTION="load"
    CATEGORY="Illustrious Metal"
    @classmethod
    def IS_CHANGED(cls,checkpoint,**kwargs):
        return (_signature(folder_paths.get_full_path_or_raise("checkpoints",checkpoint)),_signature(render_client._binary()))
    def load(self,checkpoint):
        return (NativeVAE(folder_paths.get_full_path_or_raise("checkpoints",checkpoint)),)


class IllustriousMetalCheckpoint:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"checkpoint":(_files("checkpoints"),)},
                "optional":{"loras":("ILLUSTRIOUS_METAL_LORAS",),
                            "resident_mib":("INT",{"default":0,"min":0,"max":8192,"step":512}),
                            "native_vae":("BOOLEAN",{"default":False}),
                            "prefetch_mib":("INT",{"default":0,"min":0,"max":2048,"step":64})}}
    RETURN_TYPES=("MODEL","CLIP","VAE")
    FUNCTION="load"
    CATEGORY="Illustrious Metal"

    @classmethod
    def IS_CHANGED(cls,checkpoint,**kwargs):
        binary = render_client._binary()
        return (_signature(binary),_signature(folder_paths.get_full_path_or_raise("checkpoints",checkpoint)))

    def load(self,checkpoint,loras=None,resident_mib=0,native_vae=False,prefetch_mib=0):
        from .checkpoint import load_native_checkpoint
        path=folder_paths.get_full_path_or_raise("checkpoints",checkpoint)
        return load_native_checkpoint(path,render_client._predictor_command(path,loras,apply_clip=True,resident_mib=resident_mib,prefetch_mib=prefetch_mib),folder_paths.get_folder_paths("embeddings"),loras,native_vae=native_vae)


class IllustriousMetalModel:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"model":("MODEL",),"checkpoint":(_files("checkpoints"),)},
                "optional":{"loras":("ILLUSTRIOUS_METAL_LORAS",)}}
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "wrap"
    CATEGORY = "Illustrious Metal"

    @classmethod
    def IS_CHANGED(cls, checkpoint, **kwargs):
        binary = render_client._binary()
        return (_signature(binary),_signature(folder_paths.get_full_path_or_raise("checkpoints",checkpoint)))

    def wrap(self,model,checkpoint,loras=None):
        from .native_model import wrap_model
        checkpoint = folder_paths.get_full_path_or_raise("checkpoints",checkpoint)
        return (wrap_model(model,checkpoint,render_client._predictor_command(checkpoint,loras)),)


