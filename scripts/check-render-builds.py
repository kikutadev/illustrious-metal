#!/usr/bin/env python3
"""Alternating complete native renders with identical inputs; retain no QA images."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

p=argparse.ArgumentParser()
p.add_argument("checkpoint",type=Path)
p.add_argument("profile",type=Path)
p.add_argument("tokenizer",type=Path)
p.add_argument("baseline",type=Path)
p.add_argument("candidate",type=Path)
p.add_argument("--adapter",type=Path)
p.add_argument("--width",type=int,default=1024)
p.add_argument("--height",type=int,default=1536)
p.add_argument("--steps",type=int,default=4)
p.add_argument("--repeats",type=int,default=2)
a=p.parse_args()
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    reference=None
    order=(("baseline",a.baseline),("candidate",a.candidate))
    for repeat in range(a.repeats):
        for name,binary in (order if repeat%2==0 else order[::-1]):
            prefix=root/"render"
            flags=["--tokenizer",str(a.tokenizer.resolve()),"--preset","stream","--direct-weight-read",
                   "--vae-norm-fused","--vae-residual-fused","--vae-wg-up","--vae-wg4","--wg-aligned",
                   "--steps",str(a.steps),"--seed","931277","--cfg","4.5","--sampler","dpmpp_2m","--scheduler","karras"]
            if a.adapter:flags+=["--lora",str(a.adapter.resolve()),"--lora-scale",".5","--lora-clip-scale","0"]
            command=[str(binary.resolve()),"render",str(a.checkpoint.resolve()),str(a.profile.resolve()),str(a.width),str(a.height),str(prefix),*flags]
            proc=subprocess.run(command,capture_output=True,text=True)
            assert proc.returncode==0,proc.stderr[-4000:]
            metrics=json.loads(prefix.with_suffix(".json").read_text())
            assert metrics["status"]=="complete"
            files=[prefix.with_suffix(".png"),root/"render-latent.f32"]
            hashes=[hashlib.sha256(f.read_bytes()).hexdigest() for f in files]
            if reference is None:reference=hashes
            assert reference==hashes,(name,hashes,reference)
            keys=("total_seconds","diffusion_seconds","vae_seconds","sampled_metal_allocated_peak_bytes","rss_peak_bytes","physical_footprint_lifetime_peak_bytes")
            print(json.dumps(dict(build=name,hashes=hashes,**{k:metrics.get(k) for k in keys})),flush=True)
            for f in root.iterdir():
                if f.is_file():f.unlink()
    print("PASS complete image and latent bit-identical",flush=True)
