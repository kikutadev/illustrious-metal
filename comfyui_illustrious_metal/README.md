# ComfyUI integration (experimental)

The custom nodes invoke the standalone Rust/Metal renderer. They do not run SDXL through PyTorch or MPS; PyTorch is only used to return a ComfyUI IMAGE tensor. This is an initial whole-image bridge, **not** a drop-in replacement for ComfyUI's MODEL, CLIP, LATENT or KSampler nodes.

## Install

1. On Apple Silicon, build this repository with `cargo build --release --locked` and run `bash scripts/fetch-tokenizer.sh`.
2. Install [ComfyUI](https://github.com/Comfy-Org/ComfyUI) normally. From the Illustrious Metal repository root, link the node package to your existing ComfyUI installation:

   ```sh
   ln -s "$PWD/comfyui_illustrious_metal" /path/to/ComfyUI/custom_nodes/illustrious_metal
   ```

   The package finds the executable and tokenizer relative to the real repository directory. If copying instead of linking, set the environment variables `ILLUSTRIOUS_METAL_BIN` and `ILLUSTRIOUS_METAL_TOKENIZER` to absolute paths before starting ComfyUI.
3. Put your FP16 SDXL checkpoint in ComfyUI's `models/checkpoints` and compatible SDXL LoRAs in `models/loras` (or the corresponding configured extra model folders). Check model-specific license terms.
4. Restart ComfyUI. Load [generate.json](workflows/generate.json) into the workflow editor, select your actual checkpoint filename, and queue a generation. [generate-api.json](workflows/generate-api.json) is the API-format equivalent for use with `/prompt`.

## LoRA

Add one **Illustrious Metal LoRA** node per adapter. Connect its output to the next LoRA node's `previous` input, then connect the last output to **Illustrious Metal Generate**'s `loras` input. Enter trigger words in the positive prompt where the adapter requires them.

Conventional Kohya SDXL U-Net and CLIP-L/G adapters are supported; a single strength applies to the adapter's U-Net and text-encoder targets. LoHa, LoKr and other unsupported formats raise explicit errors. Use one generation node for all sampling/decoding, then wire its IMAGE output to ordinary Preview Image, Save Image, image scaling or other IMAGE-processing nodes. The second output contains native timing and memory metrics as JSON.

The renderer currently starts one process per request, uses the low-memory streaming preset and releases unused ComfyUI model caches before launching. Its temporary PNG, latent and logs are removed after completion or cancellation. Separate ComfyUI MODEL/CLIP/KSampler compatibility, live step previews, img2img/masks and independent U-Net/CLIP strengths are future work. Do not expect pixel-identical output to ComfyUI's samplers merely from the same seed.

## Validation

`python -m unittest discover -s comfyui_illustrious_metal/tests` tests adapter chaining, CLI argument mapping, IMAGE format, failure propagation and workflow shape with lightweight ComfyUI stubs. Real ComfyUI execution and real-adapter quality validation are tracked in the [roadmap](../docs/ROADMAP.md).
