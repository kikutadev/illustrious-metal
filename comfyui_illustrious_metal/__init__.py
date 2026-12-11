"""ComfyUI entry point."""
from .nodes import (
    IllustriousMetalCheckpoint,
    IllustriousMetalVAELoader,
    IllustriousMetalModel,
    IllustriousMetalLoRA,
    IllustriousMetalGenerate,
    IllustriousMetalEdit,
    IllustriousMetalSample,
    IllustriousMetalLatent,
    IllustriousMetalConditionedSample,
)

NODE_CLASS_MAPPINGS = {
    "IllustriousMetalCheckpoint": IllustriousMetalCheckpoint,
    "IllustriousMetalVAELoader": IllustriousMetalVAELoader,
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
    "IllustriousMetalVAELoader": "Illustrious Metal VAE Loader",
    "IllustriousMetalModel": "Illustrious Metal MODEL (Experimental)",
    "IllustriousMetalLoRA": "Illustrious Metal LoRA",
    "IllustriousMetalGenerate": "Illustrious Metal Generate",
    "IllustriousMetalEdit": "Illustrious Metal Edit",
    "IllustriousMetalSample": "Illustrious Metal Sample",
    "IllustriousMetalLatent": "Illustrious Metal Latent",
    "IllustriousMetalConditionedSample": "Illustrious Metal Conditioned Sample",
}
