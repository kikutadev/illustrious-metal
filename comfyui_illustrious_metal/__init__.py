"""ComfyUI nodes for the standalone native Illustrious Metal engine."""
import json
import os
from pathlib import Path
import subprocess
import tempfile

import folder_paths
import numpy as np
from PIL import Image
import torch
import comfy.model_management as model_management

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


def _run(cmd, log):
    # Redirect both streams to a file so verbose native diagnostics cannot deadlock.
    # The renderer is an ordinary child process; cancellation never kills ComfyUI.
    with log.open("wb") as stream:
        child = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT)
        try:
            while True:
                model_management.throw_exception_if_processing_interrupted()
                try:
                    status = child.wait(timeout=0.25)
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

    def append(self, lora_name, strength, previous=None):
        path = folder_paths.get_full_path_or_raise("loras", lora_name)
        return (tuple(previous or ()) + ((path, strength),),)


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

    def generate(self, checkpoint, positive, negative, width, height, seed, steps,
                 cfg, sampler, scheduler, loras=None):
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
            _run(cmd, root / "render.log")
            with Image.open(prefix.with_suffix(".png")) as image:
                if image.size != (width, height):
                    raise RuntimeError(f"Renderer returned {image.size}, expected {(width, height)}")
                rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
            metrics = prefix.with_suffix(".json").read_text(encoding="utf-8")
            # ComfyUI IMAGE is a CPU float32 tensor of shape [B,H,W,C].
            return (torch.from_numpy(rgb).unsqueeze(0), metrics)


NODE_CLASS_MAPPINGS = {
    "IllustriousMetalLoRA": IllustriousMetalLoRA,
    "IllustriousMetalGenerate": IllustriousMetalGenerate,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "IllustriousMetalLoRA": "Illustrious Metal LoRA",
    "IllustriousMetalGenerate": "Illustrious Metal Generate",
}
