#!/usr/bin/env python3
"""End-to-end native LoRA smoke test with deterministic synthetic adapters.
Run from repo root under the local GPU scheduler, with a FP16 SDXL checkpoint.
"""
import hashlib
import json
import pathlib
import random
import struct
import subprocess
import sys
import tempfile


def adapter(path, targets, seed):
    rng = random.Random(seed)
    header, payload = {}, bytearray()
    for stem, out, ins in targets:
        for suffix, shape in [("lora_down.weight", [2, ins]), ("lora_up.weight", [out, 2])]:
            data = b"".join(struct.pack("<e", rng.uniform(-0.2, 0.2)) for _ in range(shape[0]*shape[1]))
            header[stem+"."+suffix] = {"dtype": "F16", "shape": shape, "data_offsets": [len(payload), len(payload)+len(data)]}
            payload.extend(data)
    h = json.dumps(header).encode()
    h += b" " * (-len(h) % 8)
    path.write_bytes(struct.pack("<Q", len(h)) + h + payload)


def main():
    checkpoint = pathlib.Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory(prefix="native-lora-smoke-") as tmp:
        p = pathlib.Path(tmp)
        a, b = p/"a.safetensors", p/"b.safetensors"
        adapter(a, [("lora_unet_down_blocks_2_attentions_0_transformer_blocks_0_attn1_to_q",1280,1280),
                    ("lora_te1_text_model_encoder_layers_0_self_attn_q_proj",768,768)], 12)
        adapter(b, [("lora_unet_down_blocks_2_attentions_0_transformer_blocks_0_attn1_to_q",1280,1280),
                    ("lora_te2_text_model_encoder_layers_0_self_attn_k_proj",1280,1280)], 13)
        profile=p/"profile.json"
        profile.write_text(json.dumps({"prompt":"1girl, silver hair, winter coat, snow, illustration","negative_prompt":"low quality"}))
        hashes = {}
        for name, args in [
            ("base", []),
            ("zero", ["--lora",str(a),"--lora-scale","0","--lora",str(b),"--lora-scale","0"]),
            ("single", ["--lora",str(a),"--lora-scale","0.5"]),
            ("both", ["--lora",str(a),"--lora-scale","0.5","--lora",str(b),"--lora-scale","0.8"]),
        ]:
            prefix=p/name
            cmd=["target/release/illustrious-metal","render",str(checkpoint),str(profile),"256","256",str(prefix),"--tokenizer","assets/clip-tokenizer","--preset","stream","--direct-weight-read","--steps","2","--cfg","4.5","--seed","42","--latent-checkpoint-every","0"]+args
            subprocess.run(cmd,check=True,stdout=subprocess.DEVNULL)
            report=json.loads(prefix.with_suffix(".json").read_text())
            assert report["status"]=="complete"
            assert len(report["loras"])==len(args)//4
            if args: assert all(x["targets"]==2 for x in report["loras"])
            hashes[name]=hashlib.sha256((p/(name+"-latent.f32")).read_bytes()).hexdigest()
            print(name, hashes[name], report["loras"], flush=True)
        assert hashes["base"]==hashes["zero"]
        assert len({hashes["base"],hashes["single"],hashes["both"]})==3
        print("PASS",flush=True)


if __name__=="__main__":
    main()
