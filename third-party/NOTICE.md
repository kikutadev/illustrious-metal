# References and licenses

Illustrious Metal is a Rust/Metal implementation of SDXL inference. Apple MLX
and mlx-examples were consulted for operator behavior, GPU dispatch, and weight
loading; the MLX MIT notice is retained in [MLX-LICENSE](MLX-LICENSE).
[mlx-diffuser](https://github.com/amirhossein-razlighi/mlx_diffuser)
(CC0-1.0) is used as an external benchmark reference, not a runtime dependency.

Rust dependencies are obtained through Cargo and retain their own licenses
(see Cargo.lock and each crate's license). No model weights or tokenizer data
are distributed with this source. Checkpoint and tokenizer terms apply separately.
