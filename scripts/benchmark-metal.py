#!/usr/bin/env python3
"""Compare Metal render settings using identical generation inputs.

Usage: benchmark-metal.py CHECKPOINT PROFILE OUTPUT_JSON --width 1280 --height 1792
Run from the engine root. Temporary image and latent files are deleted on exit.
"""
import argparse
import array
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile
import time


def sha256(path):
    with path.open("rb") as file:
        h = hashlib.sha256()
        for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
            h.update(chunk)
        return h.hexdigest()


def floats(path):
    values = array.array("f")
    values.frombytes(path.read_bytes())
    if not all(math.isfinite(x) for x in values):
        raise ValueError("nonfinite latent")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1536)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--cfg", type=float, default=4.5)
    parser.add_argument("--seed", type=int, default=931277)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--screen", action="store_true", help="Ten isolated latent-only candidates with an adjacent baseline on both sides")
    parser.add_argument("--engine", default="target/release/illustrious-metal")
    parser.add_argument("--tokenizer", default="assets/clip-tokenizer")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    if args.output.exists():
        parser.error("output exists; choose a new path")
    base = ["--tokenizer", args.tokenizer, "--preset", "stream",
            "--direct-weight-read", "--steps", str(args.steps),
            "--sampler", "dpmpp_2m", "--scheduler", "karras",
            "--cfg", str(args.cfg), "--seed", str(args.seed),
            "--vae-norm-fused", "--vae-residual-fused", "--vae-wg-up",
            "--vae-wg4", "--wg-aligned", "--latent-checkpoint-every", "0"]
    cases = [
        ("stream", []),
        ("tuned", ["--ffn-tile", "3", "--ffn-down-tile", "5",
                   "--attn-jmajor", "--cross-exact",
                   "--weight-read-threads", "4", "--weight-prefetch-mib", "256"]),
    ]
    if args.screen:
        base.append("--latent-only")
        candidates = [
            ("ffn-tile3", ["--ffn-tile","3"]),
            ("ffn-down5", ["--ffn-down-tile","5"]),
            ("jmajor", ["--attn-jmajor"]),
            ("cross96", ["--cross-exact"]),
            ("prefetch256", ["--weight-prefetch-mib","256"]),
            ("read4", ["--weight-read-threads","4"]),
            ("attn-k64", ["--attn-k","64"]),
            ("arena256", ["--arena-mib","256"]),
            ("gpu-sampler", ["--gpu-sampler"]),
            ("wg-tile4", ["--wg-tile","4"]),
        ]
        cases = [item for candidate in candidates for item in [("stream",[]),candidate]] + [("stream",[])]
    result = {"checkpoint_sha256": sha256(args.checkpoint),
              "engine_sha256": sha256(Path(args.engine)),
              "profile": json.loads(args.profile.read_text()),
              "size": [args.width, args.height], "base_flags": base,
              "runs": []}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="metal-benchmark-") as temp:
        root = Path(temp)
        reference = None
        for i in range(args.repeats):
            for j, (name, extra) in enumerate(cases if i % 2 == 0 else reversed(cases)):
                prefix = root / f"{i}-{j}-{name}"
                command = [args.engine, "render", str(args.checkpoint),
                           str(args.profile), str(args.width), str(args.height),
                           str(prefix)] + base + extra
                print("START", i, name, flush=True)
                start = time.monotonic()
                subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
                elapsed = time.monotonic() - start
                metrics = json.loads(prefix.with_suffix(".json").read_text())
                if metrics["status"] != "complete":
                    raise RuntimeError("incomplete render")
                latent_path = root / (prefix.name + "-latent.f32")
                latent = floats(latent_path)
                png_hash = None if args.screen else sha256(prefix.with_suffix(".png"))
                latent_hash = sha256(latent_path)
                if reference is None:
                    reference = (latent, png_hash, latent_hash)
                if len(latent) != len(reference[0]):
                    raise RuntimeError("latent shape changed")
                errors = [abs(a-b) for a,b in zip(latent, reference[0])]
                row = {"repeat": i, "case": name, "extra": extra,
                       "wall_seconds": elapsed, "metrics": metrics,
                       "png_sha256": png_hash, "latent_sha256": latent_hash,
                       "png_exact": None if args.screen else png_hash == reference[1],
                       "latent_exact": latent_hash == reference[2],
                       "latent_mae": sum(errors)/len(errors),
                       "latent_max": max(errors)}
                result["runs"].append(row)
                args.output.write_text(json.dumps(result, indent=2) + "\n")
                print(name, metrics["total_seconds"], row["png_exact"],
                      row["latent_exact"], flush=True)


if __name__ == "__main__":
    main()
