# ComfyUI integration (native generation and editing)

The custom nodes invoke the standalone Rust/Metal renderer. They do not run SDXL through PyTorch or MPS; PyTorch is only used to return a ComfyUI IMAGE tensor. This is a whole-image bridge tested against real ComfyUI 0.37.0, **not** a drop-in replacement for ComfyUI's MODEL, CLIP, LATENT or KSampler nodes.

## Install

1. On Apple Silicon, build this repository with `cargo build --release --locked` and run `bash scripts/fetch-tokenizer.sh`.
2. Install [ComfyUI](https://github.com/Comfy-Org/ComfyUI) normally. From the Illustrious Metal repository root, link the node package to your existing ComfyUI installation:

   ```sh
   ln -s "$PWD/comfyui_illustrious_metal" /path/to/ComfyUI/custom_nodes/illustrious_metal
   ```

   The package finds the executable and tokenizer relative to the real repository directory. If copying instead of linking, set the environment variables `ILLUSTRIOUS_METAL_BIN` and `ILLUSTRIOUS_METAL_TOKENIZER` to absolute paths before starting ComfyUI.
3. Put your FP16 SDXL checkpoint in ComfyUI's `models/checkpoints` and compatible SDXL LoRAs in `models/loras` (or the corresponding configured extra model folders). Check model-specific license terms.
4. Restart ComfyUI. Load [generate.json](workflows/generate.json) into the workflow editor, select your actual checkpoint filename, and queue a generation. [generate-api.json](workflows/generate-api.json) is the API-format equivalent for use with `/prompt`. For two LoRAs, import [generate-loras.json](workflows/generate-loras.json) ([API graph](workflows/generate-loras-api.json)) and select your downloaded files. See the roadmap for adapter validation. Example images have been withdrawn pending separate artwork review.

## LoRA

Add one **Illustrious Metal LoRA** node per adapter. Connect its output to the next LoRA node's `previous` input, then connect the last output to **Illustrious Metal Generate**'s `loras` input. Enter trigger words in the positive prompt where the adapter requires them.

Conventional Kohya SDXL U-Net and CLIP-L/G adapters are supported; a single strength applies to the adapter's U-Net and text-encoder targets. LoHa, LoKr and other unsupported formats raise explicit errors. Use one generation node for all sampling/decoding, then wire its IMAGE output to ordinary Preview Image, Save Image, image scaling or other IMAGE-processing nodes. The second output contains native timing and memory metrics as JSON.

The renderer starts one process per request, uses the low-memory streaming preset and releases unused ComfyUI model caches before launching. An unlinked, file-backed overlay stores folded LoRA weights for the session, avoiding a second full anonymous-memory copy; allow several GiB of temporary disk space for full-network adapters. Temporary PNG, latent and logs are removed after completion or cancellation. Step progress is forwarded to ComfyUI, and changes to selected weight/tokenizer files invalidate cached nodes. Separate ComfyUI MODEL/CLIP/KSampler compatibility, live image previews and independent U-Net/CLIP strengths are future work. Do not expect pixel-identical output to ComfyUI's samplers merely from the same seed.

## Image-to-image and masked editing

Use **Illustrious Metal Edit** with a single standard `IMAGE` input (for example Load Image or the output of Generate), optional standard `MASK`, and denoise strength. Dimensions come from the image and must be at least 256 and divisible by 32. The mask uses white to repaint and black to preserve; outside-mask pixels remain exact at 8-bit PNG precision. The edit node returns IMAGE and metrics JSON. Batch inputs are not yet supported. A real 512×512 ComfyUI LoadImage/LoadImageMask/Edit/SaveImage graph verified all 196,608 outside-mask pixels unchanged and changes inside.

## Validation

`python -m unittest discover -s comfyui_illustrious_metal/tests` tests adapter chaining, CLI argument mapping, IMAGE format, failure propagation and workflow shape with lightweight ComfyUI stubs. Real ComfyUI validation is reproducible with `python scripts/check-comfyui.py /path/to/ComfyUI CHECKPOINT LORA --extra-adapter SECOND_LORA --output output/comfy-test --mps --edit` (use ComfyUI's Python environment; omit options not needed). The script starts an isolated server, submits actual graphs, checks history and output pixels, then stops the server. The standard MPS comparison matches seeds/settings but not engine-specific initial noise. See the [roadmap](../docs/ROADMAP.md).
