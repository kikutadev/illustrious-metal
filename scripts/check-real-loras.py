"""Render real LoRA variants and verify zero-scale equivalence.
Run within the GPU scheduler if one is installed. Results stay in --output.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]

def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("smooth", type=Path)
    p.add_argument("light", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--art", action="store_true", help="also render gallery variants")
    a = p.parse_args()
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    checkpoint, smooth, light = [x.resolve() for x in (a.checkpoint,a.smooth,a.light)]
    report = {}
    def render(name, adapters, width=256, height=256, steps=2, seed=42, profile="gallery-rain"):
        prefix = out / name
        cmd = [str(ROOT/"target/release/illustrious-metal"), "render", str(checkpoint), str(ROOT/"examples"/(profile+".json")), str(width),str(height),str(prefix),"--tokenizer",str(ROOT/"assets/clip-tokenizer"),"--preset","stream","--direct-weight-read","--steps",str(steps),"--sampler","dpmpp_2m","--scheduler","karras","--cfg","5","--seed",str(seed),"--vae-norm-fused","--vae-residual-fused","--vae-wg-up","--vae-wg4","--wg-aligned","--latent-checkpoint-every","0"]
        for path, strength in adapters:
            cmd.extend(["--lora",str(path),"--lora-scale",str(strength)])
        subprocess.run(cmd,check=True,stdout=subprocess.DEVNULL)
        m=json.loads(prefix.with_suffix(".json").read_text())
        assert m["status"]=="complete"
        report[name]={"png_sha256":digest(prefix.with_suffix(".png")),"latent_sha256":digest(prefix.with_name(name+"-latent.f32")),"seconds":m["total_seconds"],"footprint_bytes":m["physical_footprint_lifetime_peak_bytes"],"loras":[[p.name,s] for p,s in adapters],"size":[width,height],"steps":steps,"seed":seed,"profile":profile}
        (out/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
        print(name,report[name],flush=True)
        return report[name]["latent_sha256"]
    baseline=render("baseline",[])
    assert render("zero",[(smooth,0),(light,0)])==baseline,"zero strength changed output"
    s=render("smooth05",[(smooth,0.5)])
    l=render("light05",[(light,0.5)])
    combo=render("combined",[(smooth,0.5),(light,0.5)])
    full=render("smooth10",[(smooth,1)])
    assert len({baseline,s,l,combo,full})==5,"adapter/strength did not change latent"
    if a.art:
        for name, adapters in [("winter-baseline",[]),("winter-smooth",[(smooth,0.5)]),("winter-light",[(light,0.5)]),("winter-combined",[(smooth,0.5),(light,0.5)])]:
            render(name,adapters,768,1024,16,528119,"gallery-winter")

if __name__=="__main__":
    main()
