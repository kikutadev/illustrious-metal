"""ComfyUI nodes for the standalone native Illustrious Metal engine."""
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import folder_paths
import numpy as np
from PIL import Image
import torch
import comfy.model_management as model_management
from comfy.utils import ProgressBar

ROOT = Path(__file__).resolve().parent.parent


def _files(kind):
    return [name for name in folder_paths.get_filename_list(kind)
            if name.lower().endswith(".safetensors")]


def _engine():
    binary = Path(os.environ.get("ILLUSTRIOUS_METAL_BIN", ROOT / "target/release/illustrious-metal")).expanduser().resolve()
    tokenizer = Path(os.environ.get("ILLUSTRIOUS_METAL_TOKENIZER", ROOT / "assets/clip-tokenizer")).expanduser().resolve()
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise RuntimeError("Build illustrious-metal first or set ILLUSTRIOUS_METAL_BIN.")
    if not (tokenizer / "vocab.json").is_file() or not (tokenizer / "merges.txt").is_file():
        raise RuntimeError("Run scripts/fetch-tokenizer.sh or set ILLUSTRIOUS_METAL_TOKENIZER.")
    return binary, tokenizer


def _command(binary, tokenizer, checkpoint, profile, prefix, width, height,
             seed, steps, cfg, sampler, scheduler, loras):
    cmd = [str(binary), "render", str(checkpoint), str(profile), str(width),
           str(height), str(prefix), "--tokenizer", str(tokenizer), "--preset", "stream",
           "--direct-weight-read", "--steps", str(steps), "--cfg", str(cfg),
           "--seed", str(seed), "--sampler", sampler, "--scheduler", scheduler,
           "--vae-norm-fused", "--vae-residual-fused", "--vae-wg-up", "--vae-wg4",
           "--wg-aligned", "--latent-checkpoint-every", "0"]
    for path, strength, *clip in loras:
        cmd.extend(["--lora", str(path), "--lora-scale", str(strength)])
        if clip and clip[0] is not None:
            cmd.extend(["--lora-clip-scale", str(clip[0])])
    return cmd


def _run(cmd, log, steps=None, count=1):
    # Redirect both streams to a file so verbose native diagnostics cannot deadlock.
    # The renderer is an ordinary child process; cancellation never kills ComfyUI.
    with log.open("wb") as stream:
        child = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT)
        progress = ProgressBar(steps * count) if steps is not None else None
        completed = 0
        offset = 0
        pending = b""
        def update():
            nonlocal offset, pending, completed
            if progress is None:
                return
            with log.open("rb") as reader:
                reader.seek(offset)
                pending += reader.read()
                offset = reader.tell()
            lines = pending.split(b"\n")
            pending = lines.pop()
            for line in lines:
                match = re.match(rb"step (\d+)/(\d+) ", line)
                if match:
                    step, total = int(match[1]), int(match[2])
                    progress.update_absolute(completed + step, total * count)
                    if step == total:
                        completed += total
        try:
            while True:
                update()
                model_management.throw_exception_if_processing_interrupted()
                try:
                    status = child.wait(timeout=0.25)
                    update()
                    break
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
    if status:
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 8192))
            message = stream.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Illustrious Metal exited with status {status}:\n{message}")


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


def _image_png(tensor, path, mask=False):
    a = tensor.detach().cpu().numpy()
    if mask:
        if a.ndim == 3 and a.shape[0] == 1:
            a = a[0]
        if a.ndim != 2:
            raise ValueError("Expected a single MASK [H,W] or [1,H,W]")
    else:
        if a.ndim != 4 or a.shape[0] != 1 or a.shape[-1] != 3:
            raise ValueError("Expected one RGB IMAGE [1,H,W,3]")
        a = a[0]
    if not np.isfinite(a).all():
        raise ValueError("Image and mask must contain finite values")
    Image.fromarray(np.rint(np.clip(a, 0, 1) * 255).astype(np.uint8)).save(path)
    return (a.shape[1], a.shape[0])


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
        binary, tokenizer = _engine()
        return tuple(_signature(p) for p in (folder_paths.get_full_path_or_raise("checkpoints", checkpoint), binary, tokenizer / "vocab.json", tokenizer / "merges.txt"))

    def generate(self, checkpoint, positive, negative, width, height, seed, steps,
                 cfg, sampler, scheduler, loras=None, init_image=None, mask=None, denoise=1.0,
                 noise_array=None, explicit_schedule=None, return_latent=False, clean_latent=None, decode_image=True, conditions=None):
        binary, tokenizer = _engine()
        checkpoint = folder_paths.get_full_path_or_raise("checkpoints", checkpoint)
        # Release unused Comfy model caches before a separate Metal process allocates.
        # The node does not instantiate ComfyUI's MODEL or CLIP.
        model_management.unload_all_models()
        model_management.soft_empty_cache()
        with tempfile.TemporaryDirectory(prefix="illustrious-metal-") as tmp:
            root = Path(tmp)
            profile = root / "profile.json"
            profile.write_text(json.dumps({"prompt": positive, "negative_prompt": negative}), encoding="utf-8")
            prefix = root / "render"
            cmd = _command(binary, tokenizer, checkpoint, profile, prefix, width,
                           height, seed, steps, cfg, sampler, scheduler, loras or ())
            if init_image is not None:
                init_path = root / "init.png"
                if _image_png(init_image, init_path) != (width, height):
                    raise ValueError("Input image dimensions do not match render dimensions")
                cmd.extend(["--init-image", str(init_path), "--strength", str(denoise)])
                if mask is not None:
                    mask_path = root / "mask.png"
                    if _image_png(mask, mask_path, mask=True) != (width, height):
                        raise ValueError("Mask dimensions must match input image")
                    cmd.extend(["--mask", str(mask_path)])
            elif mask is not None:
                raise ValueError("Mask requires an input image")
            if noise_array is not None:
                noise_path = root / "noise.f32"
                noise_array.astype("<f4").tofile(noise_path)
                cmd.extend(["--initial-noise", str(noise_path)])
            if clean_latent is not None:
                clean_path = root / "clean.f32"
                clean_latent.astype("<f4").tofile(clean_path)
                cmd.extend(["--init-latent", str(clean_path), "--strength", "1"])
            if explicit_schedule is not None:
                schedule_path = root / "schedule.json"
                schedule_path.write_text(json.dumps(explicit_schedule), encoding="utf-8")
                cmd.extend(["--schedule", str(schedule_path)])
            if conditions is not None:
                pos, neg, sizes = conditions
                for data, flag, name in [(pos,"--conditioning","positive"),(neg,"--conditioning-negative","negative")]:
                    path = root / (name+".f32")
                    data.astype("<f4").tofile(path)
                    cmd.extend([flag,str(path)])
                cmd.extend(["--conditioning-size",",".join(map(str,sizes))])
            if not decode_image:
                if not return_latent:
                    raise ValueError("Latent-only output requires a LATENT return")
                cmd.append("--latent-only")
            _run(cmd, root / "render.log", steps)
            image_tensor = None
            if decode_image:
                with Image.open(prefix.with_suffix(".png")) as image:
                    if image.size != (width, height):
                        raise RuntimeError(f"Renderer returned {image.size}, expected {(width, height)}")
                    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
                image_tensor = torch.from_numpy(rgb).unsqueeze(0)
            metrics = prefix.with_suffix(".json").read_text(encoding="utf-8")
            # ComfyUI IMAGE is a CPU float32 tensor of shape [B,H,W,C].
            result = (image_tensor, metrics)
            if return_latent:
                raw = np.fromfile(root / "render-latent.f32", dtype="<f4")
                if raw.size != (width // 8) * (height // 8) * 4 or not np.isfinite(raw).all():
                    raise RuntimeError("Invalid native latent")
                samples = np.ascontiguousarray(raw.reshape(height // 8, width // 8, 4).transpose(2, 0, 1)[None] / np.float32(0.13025))
                return (*result, {"samples": torch.from_numpy(samples)})
            return result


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


def _batch_generate(checkpoint, positive, negative, width, height, seed, steps,
                    cfg, sampler, scheduler, loras, count, noise_array, schedule, decode_image=True):
    binary, tokenizer = _engine()
    checkpoint = folder_paths.get_full_path_or_raise("checkpoints", checkpoint)
    model_management.unload_all_models()
    model_management.soft_empty_cache()
    with tempfile.TemporaryDirectory(prefix="illustrious-metal-batch-") as tmp:
        root = Path(tmp)
        profile = root / "profile.json"
        profile.write_text(json.dumps({"prompt":positive,"negative_prompt":negative}), encoding="utf-8")
        jobs = []
        for i in range(count):
            prefix = root / f"render-{i}"
            job = dict(profile=str(profile),width=width,height=height,prefix=str(prefix),seed=(seed+i) % (2**64))
            if noise_array is not None:
                path = root / f"noise-{i}.f32"
                noise_array[i].astype("<f4").tofile(path)
                job["initial_noise"] = str(path)
            jobs.append(job)
        manifest = root / "jobs.json"
        manifest.write_text(json.dumps(jobs),encoding="utf-8")
        single = _command(binary,tokenizer,checkpoint,profile,root/"unused",width,height,seed,steps,cfg,sampler,scheduler,loras or ())
        cmd = [str(binary),"render-batch",str(checkpoint),str(manifest),*single[7:],"--reuse-text"]
        if schedule is not None:
            p = root / "schedule.json"
            p.write_text(json.dumps(schedule),encoding="utf-8")
            cmd.extend(["--schedule",str(p)])
        if not decode_image:
            cmd.append("--latent-only")
        _run(cmd,root/"render.log",steps,count)
        images, latents, metrics = [], [], []
        for job in jobs:
            prefix = Path(job["prefix"])
            if decode_image:
                with Image.open(prefix.with_suffix(".png")) as image:
                    if image.size != (width,height):
                        raise RuntimeError("Invalid batch image dimensions")
                    images.append(np.asarray(image.convert("RGB"),dtype=np.float32)/255)
            raw = np.fromfile(prefix.with_name(prefix.name+"-latent.f32"),dtype="<f4")
            if raw.size != width//8 * (height//8) * 4 or not np.isfinite(raw).all():
                raise RuntimeError("Invalid batch latent")
            latents.append(raw.reshape(height//8,width//8,4).transpose(2,0,1)/np.float32(0.13025))
            metrics.append(json.loads(prefix.with_suffix(".json").read_text()))
        return (torch.from_numpy(np.stack(images)) if decode_image else None,json.dumps(metrics),{"samples":torch.from_numpy(np.ascontiguousarray(np.stack(latents)))})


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
            clean = np.ascontiguousarray(samples.transpose(0,2,3,1) * np.float32(0.13025))
        if samples.shape[0] > 1:
            if conditions is not None:
                raise ValueError("External CONDITIONING currently supports single-image LATENT")
            if clean is not None:
                raise ValueError("Batch sampling currently requires empty LATENT and full denoise")
            result = _batch_generate(checkpoint,positive,negative,width,height,seed,steps,cfg,sampler,scheduler,loras,samples.shape[0],noise_array,schedule,decode_image=self.DECODE_IMAGE)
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


def _predictor_command(checkpoint,loras,apply_clip=False,resident_mib=0):
    binary,_ = _engine()
    if not isinstance(resident_mib,int) or not 0<=resident_mib<=8192:
        raise ValueError("resident_mib must be an integer in 0..8192")
    command=[str(binary),"unet-server",str(checkpoint)]
    if resident_mib:
        command.extend(["--resident-mib",str(resident_mib),"--kv-contexts","2","--weight-read-threads","2"])
    for path,strength,*clip in loras or ():
        if not apply_clip and (clip[0] if clip and clip[0] is not None else strength)!=0:
            raise ValueError("Apply CLIP LoRA upstream; native strength_clip must be zero")
        command.extend(["--lora",str(path),"--lora-scale",str(strength),"--lora-clip-scale","0"])
    return command


class IllustriousMetalCheckpoint:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"checkpoint":(_files("checkpoints"),)},
                "optional":{"loras":("ILLUSTRIOUS_METAL_LORAS",),
                            "resident_mib":("INT",{"default":0,"min":0,"max":8192,"step":512})}}
    RETURN_TYPES=("MODEL","CLIP","VAE")
    FUNCTION="load"
    CATEGORY="Illustrious Metal"

    @classmethod
    def IS_CHANGED(cls,checkpoint,**kwargs):
        binary,_ = _engine()
        return (_signature(binary),_signature(folder_paths.get_full_path_or_raise("checkpoints",checkpoint)))

    def load(self,checkpoint,loras=None,resident_mib=0):
        from .native_model import load_native_checkpoint
        path=folder_paths.get_full_path_or_raise("checkpoints",checkpoint)
        return load_native_checkpoint(path,_predictor_command(path,loras,apply_clip=True,resident_mib=resident_mib),folder_paths.get_folder_paths("embeddings"),loras)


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
        binary,_ = _engine()
        return (_signature(binary),_signature(folder_paths.get_full_path_or_raise("checkpoints",checkpoint)))

    def wrap(self,model,checkpoint,loras=None):
        from .native_model import wrap_model
        checkpoint = folder_paths.get_full_path_or_raise("checkpoints",checkpoint)
        return (wrap_model(model,checkpoint,_predictor_command(checkpoint,loras)),)


NODE_CLASS_MAPPINGS = {
    "IllustriousMetalCheckpoint": IllustriousMetalCheckpoint,
    "IllustriousMetalModel": IllustriousMetalModel,
    "IllustriousMetalLoRA": IllustriousMetalLoRA,
    "IllustriousMetalGenerate": IllustriousMetalGenerate,
    "IllustriousMetalEdit": IllustriousMetalEdit,
    "IllustriousMetalSample": IllustriousMetalSample,
    "IllustriousMetalLatent": IllustriousMetalLatent,
    "IllustriousMetalConditionedSample": IllustriousMetalConditionedSample,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "IllustriousMetalCheckpoint": "Illustrious Metal Checkpoint (Experimental)",
    "IllustriousMetalModel": "Illustrious Metal MODEL (Experimental)",
    "IllustriousMetalLoRA": "Illustrious Metal LoRA",
    "IllustriousMetalGenerate": "Illustrious Metal Generate",
    "IllustriousMetalEdit": "Illustrious Metal Edit",
    "IllustriousMetalSample": "Illustrious Metal Sample",
    "IllustriousMetalLatent": "Illustrious Metal Latent",
    "IllustriousMetalConditionedSample": "Illustrious Metal Conditioned Sample",
}
