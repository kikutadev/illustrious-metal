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
    for path, strength in loras:
        cmd.extend(["--lora", str(path), "--lora-scale", str(strength)])
    return cmd


def _run(cmd, log, steps=None):
    # Redirect both streams to a file so verbose native diagnostics cannot deadlock.
    # The renderer is an ordinary child process; cancellation never kills ComfyUI.
    with log.open("wb") as stream:
        child = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT)
        progress = ProgressBar(steps) if steps is not None else None
        offset = 0
        pending = b""
        def update():
            nonlocal offset, pending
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
                    progress.update_absolute(int(match[1]), int(match[2]))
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
        }, "optional": {"previous": ("ILLUSTRIOUS_METAL_LORAS",)}}

    RETURN_TYPES = ("ILLUSTRIOUS_METAL_LORAS",)
    FUNCTION = "append"
    CATEGORY = "Illustrious Metal"

    @classmethod
    def IS_CHANGED(cls, lora_name, **kwargs):
        return _signature(folder_paths.get_full_path_or_raise("loras", lora_name))

    def append(self, lora_name, strength, previous=None):
        path = folder_paths.get_full_path_or_raise("loras", lora_name)
        return (tuple(previous or ()) + ((path, strength),),)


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
                 cfg, sampler, scheduler, loras=None, init_image=None, mask=None, denoise=1.0):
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
            _run(cmd, root / "render.log", steps)
            with Image.open(prefix.with_suffix(".png")) as image:
                if image.size != (width, height):
                    raise RuntimeError(f"Renderer returned {image.size}, expected {(width, height)}")
                rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
            metrics = prefix.with_suffix(".json").read_text(encoding="utf-8")
            # ComfyUI IMAGE is a CPU float32 tensor of shape [B,H,W,C].
            return (torch.from_numpy(rgb).unsqueeze(0), metrics)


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


NODE_CLASS_MAPPINGS = {
    "IllustriousMetalLoRA": IllustriousMetalLoRA,
    "IllustriousMetalGenerate": IllustriousMetalGenerate,
    "IllustriousMetalEdit": IllustriousMetalEdit,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "IllustriousMetalLoRA": "Illustrious Metal LoRA",
    "IllustriousMetalGenerate": "Illustrious Metal Generate",
    "IllustriousMetalEdit": "Illustrious Metal Edit",
}
