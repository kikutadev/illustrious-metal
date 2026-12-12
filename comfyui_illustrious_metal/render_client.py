"""Native CLI execution, render files, output decoding and cancellation."""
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
SDXL_LATENT_SCALE = np.float32(0.13025)


def _binary():
    binary = Path(os.environ.get("ILLUSTRIOUS_METAL_BIN", ROOT / "target/release/illustrious-metal")).expanduser().resolve()
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise RuntimeError("Build illustrious-metal first or set ILLUSTRIOUS_METAL_BIN.")
    return binary


def _engine():
    binary = _binary()
    tokenizer = Path(os.environ.get("ILLUSTRIOUS_METAL_TOKENIZER", ROOT / "assets/clip-tokenizer")).expanduser().resolve()
    if not (tokenizer / "vocab.json").is_file() or not (tokenizer / "merges.txt").is_file():
        raise RuntimeError("Run scripts/fetch-tokenizer.sh or set ILLUSTRIOUS_METAL_TOKENIZER.")
    return binary, tokenizer


def _render_options(tokenizer, seed, steps, cfg, sampler, scheduler, loras):
    cmd = ["--tokenizer", str(tokenizer), "--preset", "stream",
           "--direct-weight-read", "--steps", str(steps), "--cfg", str(cfg),
           "--seed", str(seed), "--sampler", sampler, "--scheduler", scheduler,
           "--vae-norm-fused", "--vae-residual-fused", "--vae-wg-up", "--vae-wg4",
           "--wg-aligned", "--latent-checkpoint-every", "0"]
    for path, strength, *clip in loras:
        cmd.extend(["--lora", str(path), "--lora-scale", str(strength)])
        if clip and clip[0] is not None:
            cmd.extend(["--lora-clip-scale", str(clip[0])])
    return cmd


def _command(binary, tokenizer, checkpoint, profile, prefix, width, height,
             seed, steps, cfg, sampler, scheduler, loras):
    return [str(binary), "render", str(checkpoint), str(profile), str(width),
            str(height), str(prefix), *_render_options(tokenizer, seed, steps, cfg, sampler, scheduler, loras)]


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
                vae_match = re.fullmatch(rb"decoded (\d+)/(\d+)",line)
                if vae_match:
                    progress.update_absolute(int(vae_match[1]),int(vae_match[2]))
                    continue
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


def _read_rgb(prefix, width, height):
    with Image.open(prefix.with_suffix(".png")) as image:
        if image.size != (width, height):
            raise RuntimeError(f"Renderer returned {image.size}, expected {(width, height)}")
        return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0


def _read_latent(prefix, width, height):
    raw = np.fromfile(prefix.with_name(prefix.name+"-latent.f32"), dtype="<f4")
    if raw.size != width//8 * (height//8) * 4 or not np.isfinite(raw).all():
        raise RuntimeError("Invalid native latent")
    return np.ascontiguousarray(raw.reshape(height//8,width//8,4).transpose(2,0,1)/SDXL_LATENT_SCALE)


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
        cmd = [str(binary),"render-batch",str(checkpoint),str(manifest),
               *_render_options(tokenizer,seed,steps,cfg,sampler,scheduler,loras or ()),"--reuse-text"]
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
                images.append(_read_rgb(prefix,width,height))
            latents.append(_read_latent(prefix,width,height))
            metrics.append(json.loads(prefix.with_suffix(".json").read_text()))
        return (torch.from_numpy(np.stack(images)) if decode_image else None,json.dumps(metrics),{"samples":torch.from_numpy(np.ascontiguousarray(np.stack(latents)))})


def _predictor_command(checkpoint,loras,apply_clip=False,resident_mib=0,prefetch_mib=0):
    binary = _binary()
    if not isinstance(resident_mib,int) or not 0<=resident_mib<=8192:
        raise ValueError("resident_mib must be an integer in 0..8192")
    if not isinstance(prefetch_mib,int) or not 0<=prefetch_mib<=2048:
        raise ValueError("prefetch_mib must be an integer in 0..2048")
    command=[str(binary),"unet-server",str(checkpoint)]
    if resident_mib:
        command.extend(["--resident-mib",str(resident_mib),"--kv-contexts","2","--weight-read-threads","2"])
    if prefetch_mib:
        command.extend(["--weight-prefetch-mib",str(prefetch_mib)])
        if not resident_mib:command.extend(["--weight-read-threads","2"])
    for path,strength,*clip in loras or ():
        if not apply_clip and (clip[0] if clip and clip[0] is not None else strength)!=0:
            raise ValueError("Apply CLIP LoRA upstream; native strength_clip must be zero")
        command.extend(["--lora",str(path),"--lora-scale",str(strength),"--lora-clip-scale","0"])
    return command


def generate(checkpoint, positive, negative, width, height, seed, steps,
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
            image_tensor = torch.from_numpy(_read_rgb(prefix,width,height)).unsqueeze(0)
        metrics = prefix.with_suffix(".json").read_text(encoding="utf-8")
        # ComfyUI IMAGE is a CPU float32 tensor of shape [B,H,W,C].
        result = (image_tensor, metrics)
        if return_latent:
            samples = _read_latent(prefix,width,height)[None]
            return (*result, {"samples": torch.from_numpy(samples)})
        return result

def vae_io(checkpoint,tensor,encode):
    if not isinstance(tensor,torch.Tensor) or tensor.ndim!=4 or not tensor.is_floating_point():
        raise ValueError("Expected a floating point SDXL IMAGE or LATENT batch")
    if encode:
        count,h,w,c=tensor.shape
        if c!=3:raise ValueError("Expected RGB IMAGE")
        data=tensor
    else:
        count,c,h,w=tensor.shape
        if c!=4:raise ValueError("Expected four-channel SDXL LATENT")
        h,w=h*8,w*8
        data=tensor.permute(0,2,3,1)
    minimum=256 if encode else 64
    if not (1<=count<=32 and minimum<=h<=2048 and minimum<=w<=2048 and h%32==w%32==0 and count*h*w<=16*1024*1024):
        raise ValueError("Invalid SDXL VAE dimensions or batch")
    raw=data.detach().cpu().float().contiguous().numpy().astype("<f4",copy=False)
    if not np.isfinite(raw).all() or (encode and (raw.min()<0 or raw.max()>1)):
        raise ValueError("Invalid VAE input values")
    model_management.unload_all_models()
    model_management.soft_empty_cache()
    with tempfile.TemporaryDirectory(prefix="illustrious-vae-") as d:
        root=Path(d);source=root/"input.f32";output=root/"output.f32"
        raw.tofile(source)
        _run([str(_binary()),"vae-io",str(checkpoint),"encode" if encode else "decode",str(source),str(w),str(h),str(count),str(output)],root/"vae.log",steps=count)
        shape=(count,h//8,w//8,4) if encode else (count,h,w,3)
        if output.stat().st_size!=int(np.prod(shape))*4:
            raise RuntimeError("Invalid native VAE output size")
        result=np.fromfile(output,dtype="<f4").reshape(shape)
        if not np.isfinite(result).all() or (not encode and (result.min()<0 or result.max()>1)):
            raise RuntimeError("Invalid native VAE output values")
        return torch.from_numpy(np.ascontiguousarray(result.transpose(0,3,1,2) if encode else result))
