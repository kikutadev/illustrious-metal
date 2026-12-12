"""Run a real, isolated ComfyUI server and submit an Illustrious Metal graph."""
import argparse
import json
import shutil
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("comfy", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--extra-adapter", type=Path, action="append", default=[])
    parser.add_argument("--strength-model", type=float, default=0.5)
    parser.add_argument("--strength-clip", type=float, default=0.5)
    parser.add_argument("--profile", type=Path, default=ROOT / "examples/gallery-rain.json")
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--sampler", default="dpmpp_2m")
    parser.add_argument("--scheduler", default="karras")
    parser.add_argument("--prefetch-mib",type=int,default=0)
    parser.add_argument("--resident-mib", type=int, default=0)
    parser.add_argument("--compare-resident", action="store_true", help="Compare streaming and resident native checkpoint with identical inputs")
    parser.add_argument("--registration-only",action="store_true")
    parser.add_argument("--native-only", action="store_true", help="Skip the additional MPS reference graph")
    parser.add_argument("--standard-lora", action="store_true", help="Compare standard LoRA Loader chain with native LoRA nodes")
    parser.add_argument("--standard-edit", action="store_true", help="Run standard image-to-image and latent mask graph after native KSampler")
    parser.add_argument("--advanced-workflows", action="store_true", help="Qualify standard advanced/custom sampling, MODEL-only LoRA, batch and tiled VAE")
    parser.add_argument("--sampling-patches", action="store_true", help="Qualify standard discrete sampling model patches")
    parser.add_argument("--regional", action="store_true", help="Test ordinary ConditioningSetArea and ConditioningCombine with a small region")
    parser.add_argument("--control", type=Path, action="append", default=[], help="Test a full SDXL ControlNet or T2I adapter")
    parser.add_argument("--control-image", type=Path, help="Reference image for standard Canny preprocessing")
    parser.add_argument("--control-compare", action="store_true", help="Compare combined, scheduled control against stock MPS")
    parser.add_argument("--control-stock", action="store_true", help="Compare each single active control against stock MPS")
    parser.add_argument("--seed", type=int, default=391803)
    parser.add_argument("--cfg", type=float, default=5)
    parser.add_argument("--mps", action="store_true", help="Also render an ordinary ComfyUI KSampler graph (seed matched, not noise matched)")
    parser.add_argument("--edit", action="store_true", help="Test a masked edit and verify exact outside-mask pixels")
    parser.add_argument("--shared", action="store_true", help="Use shared standard NOISE/SIGMAS/LATENT and compare native and MPS samplers")
    parser.add_argument("--native-vae",action="store_true",help="Use native VAE sockets in the checkpoint loader")
    parser.add_argument("--native-checkpoint", action="store_true", help="Test zero-stock-UNet checkpoint loader instead of wrapper")
    parser.add_argument("--native-model", action="store_true", help="Test standard KSampler with native MODEL wrapper and compare stock")
    parser.add_argument("--conditioned", action="store_true", help="Share the actual standard SDXL CONDITIONING tensors with native sampling")
    parser.add_argument("--refine", action="store_true", help="Test standard LatentUpscale and partial SIGMAS with a second native sampler")
    parser.add_argument("--batch-count", type=int, default=1, help="Validate native sampling of a standard empty LATENT batch")
    parser.add_argument("--latent-only", action="store_true", help="Skip the first native decode in the refinement graph")
    parser.add_argument("--refine-width", type=int, default=640)
    parser.add_argument("--refine-height", type=int, default=640)
    args = parser.parse_args()
    if (args.standard_lora or args.standard_edit or args.advanced_workflows or args.regional or args.control or args.sampling_patches) and not args.native_checkpoint:
        parser.error("standard LoRA/edit requires --native-checkpoint")
    if args.control_stock and (not args.control or args.control_compare):
        parser.error("--control-stock requires single-control tests")
    if args.control_compare and len(args.control)!=2:
        parser.error("--control-compare requires exactly two control models")
    if args.control and not args.control_image:
        parser.error("--control requires --control-image")
    if (args.resident_mib or args.prefetch_mib) and not args.native_checkpoint:
        parser.error("native weight budgets require --native-checkpoint")
    if args.native_only and (not args.mps or args.shared):
        parser.error("--native-only requires --mps without --shared")
    if args.compare_resident and (not args.native_checkpoint or not args.resident_mib):
        parser.error("--compare-resident requires --native-checkpoint and nonzero --resident-mib")
    if args.native_checkpoint:
        args.native_model=True
    if args.native_model and (not args.mps or args.shared or args.edit or args.refine or args.batch_count > 1):
        parser.error('--native-model requires standalone --mps')
    if args.conditioned and (not args.shared or not args.mps or args.edit or args.refine or args.batch_count > 1):
        parser.error("--conditioned requires a standalone --mps --shared test")
    if args.latent_only and (not args.refine or args.edit or args.mps or args.shared or args.batch_count > 1):
        parser.error("--latent-only requires a standalone --refine test")
    comfy, checkpoint, adapter, output = [p.resolve() for p in (args.comfy,args.checkpoint,args.adapter,args.output)]
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="illustrious-comfy-qa-") as tmp:
        base = Path(tmp)
        adapters = [adapter, *(p.resolve() for p in args.extra_adapter)]
        for folder, target in [("custom_nodes/illustrious_metal", ROOT),("models/checkpoints/"+checkpoint.name,checkpoint),*(("models/loras/"+p.name,p) for p in adapters)]:
            p = base / folder
            p.parent.mkdir(parents=True, exist_ok=True)
            p.symlink_to(target)
        if args.control:
            for path in args.control:
                p=base/"models/controlnet"/path.name
                p.parent.mkdir(parents=True,exist_ok=True)
                p.symlink_to(path.resolve())
            p=base/"input"/"control-reference.png"
            p.parent.mkdir(parents=True,exist_ok=True)
            from PIL import Image
            with Image.open(args.control_image) as im:
                im.convert("RGB").resize((args.width,args.height),Image.Resampling.LANCZOS).save(p)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1",0))
            port = sock.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        def request(path, body=None):
            data = None if body is None else json.dumps(body).encode()
            req = urllib.request.Request(url+path, data=data, headers={"Content-Type":"application/json"})
            with urllib.request.urlopen(req, timeout=10) as response:
                return json.load(response)
        log = output / "comfy.log"
        with log.open("wb") as f:
            proc = subprocess.Popen([sys.executable,str(comfy/"main.py"),"--base-directory",str(base),"--output-directory",str(output),"--listen","127.0.0.1","--port",str(port),*([] if args.mps else ["--cpu"]),"--disable-all-custom-nodes","--whitelist-custom-nodes","illustrious_metal"],cwd=comfy,stdout=f,stderr=subprocess.STDOUT)
            try:
                for _ in range(90):
                    if proc.poll() is not None:
                        raise RuntimeError(f"ComfyUI exited; see {log}")
                    try:
                        info = request("/object_info")
                        break
                    except OSError:
                        time.sleep(1)
                else:
                    raise RuntimeError("ComfyUI startup timeout")
                assert "IllustriousMetalGenerate" in info and "IllustriousMetalLoRA" in info
                assert "prefetch_mib" in info["IllustriousMetalCheckpoint"]["input"]["optional"]
                if args.registration_only:
                    print("PASS: actual ComfyUI repository root registration and native prefetch schema",flush=True)
                    return
                graph = json.loads((ROOT/"comfyui_illustrious_metal/workflows/generate-api.json").read_text())
                profile = json.loads(args.profile.read_text())
                graph["1"]["inputs"].update(checkpoint=checkpoint.name,width=args.width,height=args.height,steps=args.steps,seed=args.seed,cfg=args.cfg,positive=profile["prompt"],negative=profile["negative_prompt"])
                for i, adapter in enumerate(adapters, 3):
                    inputs = {"lora_name":adapter.name,"strength":args.strength_model,"strength_clip":args.strength_clip}
                    if i > 3: inputs["previous"] = [str(i-1),0]
                    graph[str(i)]={"class_type":"IllustriousMetalLoRA","inputs":inputs}
                graph["1"]["inputs"]["loras"] = [str(len(adapters)+2),0]
                graph["2"]["inputs"]["filename_prefix"]="native-comfy"

                def submit(graph, name):
                    prompt_id = request("/prompt",{"prompt":graph})["prompt_id"]
                    while True:
                        try:
                            history = request("/history/"+prompt_id)
                        except (TimeoutError,ConnectionError):
                            time.sleep(1)
                            continue
                        if prompt_id in history:
                            result = history[prompt_id]
                            (output/(name+"-history.json")).write_text(json.dumps(result,indent=2))
                            assert result["status"]["status_str"]=="success",result["status"]
                            images = result["outputs"]["2"]["images"]
                            from PIL import Image
                            p = output / images[0]["filename"]
                            with Image.open(p) as im:
                                assert im.size == ((args.refine_width,args.refine_height) if args.latent_only else (args.width,args.height))
                            if args.batch_count > 1:
                                assert len(images)==args.batch_count
                                from PIL import ImageChops
                                with Image.open(output/images[1]["filename"]) as other, Image.open(p) as first:
                                    assert ImageChops.difference(other.convert("RGB"),first.convert("RGB")).getbbox() is not None
                            print("Real ComfyUI graph succeeded:",p,flush=True)
                            return p
                        if proc.poll() is not None: raise RuntimeError("ComfyUI exited during generation")
                        time.sleep(1)

                if args.shared:
                    if not args.mps:
                        raise ValueError("--shared requires --mps")
                    graph["1"]["class_type"] = "IllustriousMetalSample"
                    inputs = graph["1"]["inputs"]
                    inputs.pop("width")
                    inputs.pop("height")
                    inputs.update(latent_image=["100",0],noise=["101",0],sigmas=["103",0])
                    graph.update({
                        "100":{"class_type":"EmptyLatentImage","inputs":{"width":args.width,"height":args.height,"batch_size":1}},
                        "101":{"class_type":"RandomNoise","inputs":{"noise_seed":args.seed}},
                        "102":{"class_type":"CheckpointLoaderSimple","inputs":{"ckpt_name":checkpoint.name}},
                        "103":{"class_type":"BasicScheduler","inputs":{"model":["102",0],"scheduler":"karras","steps":args.steps,"denoise":1.0}},
                        "104":{"class_type":"VAEDecode","inputs":{"samples":["1",2],"vae":["102",2]}},
                        "105":{"class_type":"SaveImage","inputs":{"images":["104",0],"filename_prefix":"native-latent-standard-vae"}},
                        "106":{"class_type":"KSamplerSelect","inputs":{"sampler_name":"dpmpp_2m"}},
                        "107":{"class_type":"SamplerCustomAdvanced","inputs":{"noise":["101",0],"guider":["108",0],"sampler":["106",0],"sigmas":["103",0],"latent_image":["100",0]}},
                        "108":{"class_type":"CFGGuider","inputs":{"model":["102",0],"positive":["109",0],"negative":["110",0],"cfg":args.cfg}},
                        "109":{"class_type":"CLIPTextEncode","inputs":{"text":profile["prompt"],"clip":["102",1]}},
                        "110":{"class_type":"CLIPTextEncode","inputs":{"text":profile["negative_prompt"],"clip":["102",1]}},
                        "111":{"class_type":"VAEDecode","inputs":{"samples":["107",0],"vae":["102",2]}},
                        "112":{"class_type":"SaveImage","inputs":{"images":["111",0],"filename_prefix":"standard-shared"}}
                    })
                    model, clip = ["102",0], ["102",1]
                    for i, adapter in enumerate(adapters, 120):
                        graph[str(i)] = {"class_type":"LoraLoader","inputs":{"model":model,"clip":clip,"lora_name":adapter.name,"strength_model":args.strength_model,"strength_clip":args.strength_clip}}
                        model, clip = [str(i),0],[str(i),1]
                    graph["108"]["inputs"]["model"] = model
                    graph["109"]["inputs"]["clip"] = clip
                    graph["110"]["inputs"]["clip"] = clip
                    if args.conditioned:
                        graph["1"]["class_type"] = "IllustriousMetalConditionedSample"
                        inputs.update(positive=["109",0],negative=["110",0])
                        for i in range(3,3+len(adapters)):
                            graph[str(i)]["inputs"]["strength_clip"] = 0.0
                        for i,key in [("109","prompt"),("110","negative_prompt")]:
                            graph[i]={"class_type":"CLIPTextEncodeSDXL","inputs":{"clip":clip,"text_g":profile[key],"text_l":profile[key],"width":args.width,"height":args.height,"crop_w":0,"crop_h":0,"target_width":args.width,"target_height":args.height}}
                        graph["104"]["inputs"]["samples"]=["1",0]
                        graph["2"]["inputs"]["images"]=["104",0]
                        del graph["105"]
                if args.batch_count > 1:
                    if args.refine or args.shared or args.edit or args.mps:
                        raise ValueError("Batch test must run separately")
                    graph["1"]["class_type"]="IllustriousMetalSample"
                    inputs=graph["1"]["inputs"]
                    inputs.pop("width")
                    inputs.pop("height")
                    inputs.update(latent_image=["100",0],noise=["101",0],sigmas=["103",0])
                    graph.update({
                        "100":{"class_type":"EmptyLatentImage","inputs":{"width":args.width,"height":args.height,"batch_size":args.batch_count}},
                        "101":{"class_type":"RandomNoise","inputs":{"noise_seed":args.seed}},
                        "103":{"class_type":"KarrasScheduler","inputs":{"steps":args.steps,"sigma_max":14.614642,"sigma_min":0.0291675,"rho":7}}
                    })
                if args.refine:
                    if args.shared:
                        raise ValueError("--refine and --shared are separate tests")
                    graph["1"]["class_type"]="IllustriousMetalSample"
                    inputs=graph["1"]["inputs"]
                    inputs.pop("width")
                    inputs.pop("height")
                    inputs.update(latent_image=["100",0],noise=["101",0],sigmas=["103",0])
                    graph.update({
                        "100":{"class_type":"EmptyLatentImage","inputs":{"width":args.width,"height":args.height,"batch_size":1}},
                        "101":{"class_type":"RandomNoise","inputs":{"noise_seed":args.seed}},
                        "103":{"class_type":"KarrasScheduler","inputs":{"steps":args.steps,"sigma_max":14.614642,"sigma_min":0.0291675,"rho":7}},
                        "200":{"class_type":"LatentUpscale","inputs":{"samples":["1",2],"upscale_method":"bislerp","width":args.refine_width,"height":args.refine_height,"crop":"disabled"}},
                        "201":{"class_type":"SplitSigmas","inputs":{"sigmas":["103",0],"step":args.steps//2}},
                        "202":{"class_type":"IllustriousMetalSample","inputs":dict(inputs,latent_image=["200",0],sigmas=["201",1])},
                        "203":{"class_type":"SaveImage","inputs":{"images":["202",0],"filename_prefix":"native-refine"}}
                    })
                if args.latent_only:
                    graph["1"]["class_type"]="IllustriousMetalLatent"
                    graph["200"]["inputs"]["samples"]=["1",0]
                    graph["2"]["inputs"]=graph.pop("203")["inputs"]
                if args.native_model:
                    graph.update({
                        "100":{"class_type":"CheckpointLoaderSimple","inputs":{"ckpt_name":checkpoint.name}},
                        "101":{"class_type":"IllustriousMetalModel","inputs":{"model":["100",0],"checkpoint":checkpoint.name,"loras":["3",0]}},
                        "102":{"class_type":"LoraLoader","inputs":{"model":["100",0],"clip":["100",1],"lora_name":adapter.name,"strength_model":0.0,"strength_clip":args.strength_clip}},
                        "103":{"class_type":"CLIPTextEncode","inputs":{"clip":["102",1],"text":profile["prompt"]}},
                        "104":{"class_type":"CLIPTextEncode","inputs":{"clip":["102",1],"text":profile["negative_prompt"]}},
                        "105":{"class_type":"EmptyLatentImage","inputs":{"width":args.width,"height":args.height,"batch_size":1}},
                        "106":{"class_type":"KSampler","inputs":{"model":["101",0],"positive":["103",0],"negative":["104",0],"latent_image":["105",0],"seed":args.seed,"steps":args.steps,"cfg":args.cfg,"sampler_name":args.sampler,"scheduler":args.scheduler,"denoise":1}},
                        "107":{"class_type":"VAEDecode","inputs":{"samples":["106",0],"vae":["100",2]}}
                    })
                    if args.native_checkpoint:
                        graph["100"]={"class_type":"IllustriousMetalCheckpoint","inputs":{"checkpoint":checkpoint.name,"loras":[str(len(adapters)+2),0],"resident_mib":0 if args.compare_resident else args.resident_mib}}
                        if args.native_vae:graph["100"]["inputs"]["native_vae"]=True
                        if args.prefetch_mib:graph["100"]["inputs"]["prefetch_mib"]=args.prefetch_mib
                        del graph["101"]
                        del graph["102"]
                        graph["106"]["inputs"]["model"]=["100",0]
                        graph["103"]["inputs"]["clip"]=["100",1]
                        graph["104"]["inputs"]["clip"]=["100",1]
                    else:
                        graph["3"]["inputs"]["strength_clip"]=0.0
                    graph["2"]["inputs"]["images"]=["107",0]
                    del graph["1"]
                    if not args.native_checkpoint and len(adapters)!=1:
                        raise ValueError("Native MODEL wrapper test requires one adapter")
                def use_standard_loras(g, *, stock=False):
                    if stock:
                        g["100"]={"class_type":"CheckpointLoaderSimple","inputs":{"ckpt_name":checkpoint.name}}
                    else:
                        g["100"]["inputs"].pop("loras", None)
                    model,clip=["100",0],["100",1]
                    for j,path in enumerate(adapters):
                        i=str(210+j)
                        g[i]={"class_type":"LoraLoader","inputs":{"model":model,"clip":clip,"lora_name":path.name,"strength_model":args.strength_model,"strength_clip":args.strength_clip}}
                        model,clip=[i,0],[i,1]
                    g["103"]["inputs"]["clip"]=clip
                    g["104"]["inputs"]["clip"]=clip
                    g["106"]["inputs"]["model"]=model

                native = submit(graph, "native")
                if args.control:
                    import copy
                    from PIL import Image, ImageChops
                    def controlled(path,strength,name,stock=False,standard=False):
                        g=copy.deepcopy(graph)
                        g.update({
                            "190":{"class_type":"LoadImage","inputs":{"image":"control-reference.png"}},
                            "191":{"class_type":"Canny","inputs":{"image":["190",0],"low_threshold":0.1,"high_threshold":0.2}},
                            "192":{"class_type":"ControlNetLoader","inputs":{"control_net_name":path.name}},
                            "193":{"class_type":"ControlNetApplyAdvanced","inputs":{"positive":["103",0],"negative":["104",0],"control_net":["192",0],"image":["191",0],"strength":strength,"start_percent":0.0,"end_percent":1.0}}
                        })
                        g["106"]["inputs"].update(positive=["193",0],negative=["193",1])
                        g["2"]["inputs"]["filename_prefix"]=name
                        if stock or standard:
                            use_standard_loras(g, stock=stock)
                        return submit(g,name)
                    if args.control_compare:
                        # Full ControlNet and T2I inject different block lists.
                        # Test both together, with an early-only control schedule.
                        g=copy.deepcopy(graph)
                        g.update({
                            "190":{"class_type":"LoadImage","inputs":{"image":"control-reference.png"}},
                            "191":{"class_type":"Canny","inputs":{"image":["190",0],"low_threshold":0.1,"high_threshold":0.2}},
                            "192":{"class_type":"ControlNetLoader","inputs":{"control_net_name":args.control[0].name}},
                            "193":{"class_type":"ControlNetApplyAdvanced","inputs":{"positive":["103",0],"negative":["104",0],"control_net":["192",0],"image":["191",0],"strength":0.7,"start_percent":0.0,"end_percent":0.65}},
                            "194":{"class_type":"ControlNetLoader","inputs":{"control_net_name":args.control[1].name}},
                            "195":{"class_type":"ControlNetApplyAdvanced","inputs":{"positive":["193",0],"negative":["193",1],"control_net":["194",0],"image":["191",0],"strength":0.35,"start_percent":0.0,"end_percent":0.8}}
                        })
                        g["106"]["inputs"].update(positive=["195",0],negative=["195",1])
                        g["2"]["inputs"]["filename_prefix"]="combined-native"
                        native_control=submit(g,"combined-native")
                        use_standard_loras(g, stock=True)
                        g["2"]["inputs"]["filename_prefix"]="combined-stock"
                        stock=submit(g,"combined-stock")
                        import numpy as np
                        a=np.asarray(Image.open(native_control).convert("RGB"),dtype=np.float64)
                        b=np.asarray(Image.open(stock).convert("RGB"),dtype=np.float64)
                        mse=np.mean((a-b)**2)
                        result={"mae":float(np.mean(np.abs(a-b))),"psnr":float(10*np.log10(255**2/mse)) if mse else None}
                        (output/"control-comparison.json").write_text(json.dumps(result,indent=2)+"\n")
                        print("Combined scheduled controls, native vs stock MPS:",result,flush=True)
                    for i,path in enumerate(args.control if not args.control_compare else []):
                        zero=controlled(path,0.0,f"control-{i}-zero")
                        with Image.open(native) as a,Image.open(zero) as b:
                            assert ImageChops.difference(a.convert("RGB"),b.convert("RGB")).getbbox() is None
                        active=controlled(path,0.8,f"control-{i}-active")
                        with Image.open(native) as a,Image.open(active) as b:
                            assert ImageChops.difference(a.convert("RGB"),b.convert("RGB")).getbbox() is not None
                        print(f"{path.name}: zero matches baseline; active changes output",flush=True)
                        if args.standard_lora:
                            for strength,expected in [(0.0,zero),(0.8,active)]:
                                ordinary=controlled(path,strength,f"control-{i}-standard-lora-{strength}",standard=True)
                                with Image.open(expected) as a,Image.open(ordinary) as b:
                                    assert ImageChops.difference(a.convert("RGB"),b.convert("RGB")).getbbox() is None
                            print(f"{path.name}: standard/native LoRA chains match with zero and active control",flush=True)
                        if args.control_stock:
                            import numpy as np
                            stock=controlled(path,0.8,f"control-{i}-stock",stock=True)
                            a=np.asarray(Image.open(active).convert("RGB"),dtype=np.float64)
                            b=np.asarray(Image.open(stock).convert("RGB"),dtype=np.float64)
                            mse=np.mean((a-b)**2)
                            result={"mae":float(np.mean(np.abs(a-b))),"psnr":float(10*np.log10(255**2/mse)) if mse else None}
                            (output/f"control-{i}-comparison.json").write_text(json.dumps(result,indent=2)+"\n")
                            print(path.name,"native vs stock",result,flush=True)
                if args.sampling_patches:
                    import copy
                    from PIL import Image,ImageChops
                    def sampling_graph(sampling,zsnr,stock=False):
                        g=copy.deepcopy(graph)
                        if stock:
                            g["100"]={"class_type":"CheckpointLoaderSimple","inputs":{"ckpt_name":checkpoint.name}}
                            model,clip=["100",0],["100",1]
                            for j,path in enumerate(adapters):
                                i=str(210+j)
                                g[i]={"class_type":"LoraLoader","inputs":{"model":model,"clip":clip,"lora_name":path.name,"strength_model":args.strength_model,"strength_clip":args.strength_clip}}
                                model,clip=[i,0],[i,1]
                            g["103"]["inputs"]["clip"]=clip
                            g["104"]["inputs"]["clip"]=clip
                        else:
                            model=g["106"]["inputs"]["model"]
                        g["196"]={"class_type":"ModelSamplingDiscrete","inputs":{"model":model,"sampling":sampling,"zsnr":zsnr}}
                        g["106"]["inputs"]["model"]=["196",0]
                        name=f"sampling-{sampling}-zsnr-{int(zsnr)}-"+("stock" if stock else "native")
                        g["2"]["inputs"]["filename_prefix"]=name
                        return submit(g,name)
                    eps=sampling_graph("eps",False)
                    with Image.open(native) as a, Image.open(eps) as b:
                        assert ImageChops.difference(a.convert("RGB"),b.convert("RGB")).getbbox() is None
                    print("Default EPS sampling patch is pixel exact",flush=True)
                    v=sampling_graph("v_prediction",True)
                    stock=sampling_graph("v_prediction",True,stock=True)
                    import numpy as np
                    a=np.asarray(Image.open(v).convert("RGB"),dtype=np.float64)
                    b=np.asarray(Image.open(stock).convert("RGB"),dtype=np.float64)
                    mse=np.mean((a-b)**2)
                    result={"mae":float(np.mean(np.abs(a-b))),"psnr":float(10*np.log10(255**2/mse)) if mse else None}
                    (output/"sampling-comparison.json").write_text(json.dumps(result,indent=2)+"\n")
                    print("v_prediction/zsnr override: functional parity probe on EPS checkpoint",result,flush=True)
                if args.regional:
                    import copy
                    from PIL import Image, ImageChops
                    regional=copy.deepcopy(graph)
                    regional.update({
                        "180":{"class_type":"CLIPTextEncode","inputs":{"clip":["100",1],"text":"a small bouquet of bright yellow flowers"}},
                        "181":{"class_type":"ConditioningSetArea","inputs":{"conditioning":["180",0],"width":128,"height":192,"x":32,"y":32,"strength":1.0}},
                        "182":{"class_type":"ConditioningCombine","inputs":{"conditioning_1":["103",0],"conditioning_2":["181",0]}}
                    })
                    regional["106"]["inputs"]["positive"]=["182",0]
                    regional["2"]["inputs"]["filename_prefix"]="regional"
                    result=submit(regional,"regional")
                    with Image.open(native) as a, Image.open(result) as b:
                        assert ImageChops.difference(a.convert("RGB"),b.convert("RGB")).getbbox() is not None
                    print("Small 128x192 regional conditioning completes and changes output",flush=True)
                    regional["181"]["inputs"].update(width=64,height=96)
                    regional["2"]["inputs"]["filename_prefix"]="regional-small"
                    submit(regional,"regional-small")
                    print("Small 64x96 regional conditioning completes",flush=True)
                if args.advanced_workflows:
                    import copy
                    from PIL import Image, ImageChops
                    def equal(a,b):
                        with Image.open(a) as x, Image.open(b) as y:
                            assert ImageChops.difference(x.convert("RGB"),y.convert("RGB")).getbbox() is None
                    def variant(name,change):
                        g=copy.deepcopy(graph)
                        g["2"]["inputs"]["filename_prefix"]=name
                        change(g)
                        return submit(g,name)
                    def advanced(g):
                        k=g["106"]["inputs"]
                        k["noise_seed"]=k.pop("seed")
                        k.pop("denoise")
                        k.update(add_noise="enable",start_at_step=0,end_at_step=args.steps,return_with_leftover_noise="disable")
                        g["106"]["class_type"]="KSamplerAdvanced"
                    equal(native,variant("advanced",advanced))
                    print("Full KSamplerAdvanced matches KSampler exactly",flush=True)
                    def custom(g):
                        k=g["106"]["inputs"]
                        g["160"]={"class_type":"BasicScheduler","inputs":{"model":k["model"],"scheduler":k["scheduler"],"steps":k["steps"],"denoise":1.0}}
                        g["161"]={"class_type":"KSamplerSelect","inputs":{"sampler_name":k["sampler_name"]}}
                        g["162"]={"class_type":"RandomNoise","inputs":{"noise_seed":k["seed"]}}
                        g["163"]={"class_type":"CFGGuider","inputs":{"model":k["model"],"positive":k["positive"],"negative":k["negative"],"cfg":k["cfg"]}}
                        g["106"]={"class_type":"SamplerCustomAdvanced","inputs":{"noise":["162",0],"guider":["163",0],"sampler":["161",0],"sigmas":["160",0],"latent_image":k["latent_image"]}}
                    equal(native,variant("custom-advanced",custom))
                    print("SamplerCustomAdvanced with NOISE/GUIDER/SAMPLER/SIGMAS matches KSampler",flush=True)
                    def split(g):
                        advanced(g)
                        k=g["106"]["inputs"]
                        first=copy.deepcopy(g["106"])
                        first["inputs"].update(end_at_step=max(1,args.steps//2),return_with_leftover_noise="enable")
                        g["164"]=first
                        k.update(add_noise="disable",start_at_step=max(1,args.steps//2),latent_image=["164",0])
                    variant("advanced-split",split)
                    print("Two-stage KSamplerAdvanced with leftover noise completed",flush=True)
                    def model_only(g):
                        g["100"]["inputs"].pop("loras")
                        # Keep the same ordinary CLIP behavior independently of MODEL.
                        model,clip=["100",0],["100",1]
                        for j,adapter in enumerate(adapters):
                            i=str(170+j*2);c=str(171+j*2)
                            g[i]={"class_type":"LoraLoaderModelOnly","inputs":{"model":model,"lora_name":adapter.name,"strength_model":args.strength_model}}
                            # Standard loader with model strength 0 is equivalent to CLIP-only.
                            g[c]={"class_type":"LoraLoader","inputs":{"model":["100",0],"clip":clip,"lora_name":adapter.name,"strength_model":0.0,"strength_clip":args.strength_clip}}
                            model,clip=[i,0],[c,1]
                        g["106"]["inputs"]["model"]=model
                        g["103"]["inputs"]["clip"]=clip
                        g["104"]["inputs"]["clip"]=clip
                    equal(native,variant("model-only",model_only))
                    print("MODEL-only LoRA chain and independent CLIP chain match",flush=True)
                    def tiled_batch(g):
                        g["105"]["inputs"]["batch_size"]=2
                        g["107"]["class_type"]="VAEDecodeTiled"
                        g["107"]["inputs"].update(tile_size=256,overlap=64,temporal_size=64,temporal_overlap=8)
                    variant("tiled-batch",tiled_batch)
                    h=json.loads((output/"tiled-batch-history.json").read_text())
                    images=h["outputs"]["2"]["images"]
                    assert len(images)==2
                    with Image.open(output/images[0]["filename"]) as a, Image.open(output/images[1]["filename"]) as b:
                        assert a.size==b.size==(args.width,args.height)
                        assert ImageChops.difference(a.convert("RGB"),b.convert("RGB")).getbbox() is not None
                    print("Two distinct batch outputs with tiled VAE decode",flush=True)
                if args.standard_lora:
                    from PIL import Image, ImageChops
                    use_standard_loras(graph)
                    graph["2"]["inputs"]["filename_prefix"]="standard-lora"
                    standard_lora=submit(graph,"standard-lora")
                    with Image.open(native) as a, Image.open(standard_lora) as b:
                        assert ImageChops.difference(a.convert("RGB"),b.convert("RGB")).getbbox() is None
                    print("Standard and native LoRA chains yield identical RGB pixels",flush=True)
                if args.standard_edit:
                    from PIL import Image,ImageChops
                    import numpy as np
                    input_dir=base/"input"
                    input_dir.mkdir(exist_ok=True)
                    shutil.copyfile(native,input_dir/"source.png")
                    mask=np.zeros((args.height,args.width),dtype=np.uint8)
                    mask[args.height//4:args.height*3//4,args.width//4:args.width*3//4]=255
                    Image.fromarray(mask).save(input_dir/"mask.png")
                    graph.update({
                        "200":{"class_type":"LoadImage","inputs":{"image":"source.png"}},
                        "201":{"class_type":"VAEEncode","inputs":{"pixels":["200",0],"vae":["100",2]}},
                        "202":{"class_type":"LoadImageMask","inputs":{"image":"mask.png","channel":"red"}},
                        "203":{"class_type":"SetLatentNoiseMask","inputs":{"samples":["201",0],"mask":["202",0]}}
                    })
                    graph["106"]["inputs"].update(latent_image=["201",0],denoise=.6)
                    graph["2"]["inputs"]["filename_prefix"]="standard-img2img"
                    img2img=submit(graph,"standard-img2img")
                    graph["106"]["inputs"]["latent_image"]=["203",0]
                    graph["2"]["inputs"]["filename_prefix"]="standard-masked"
                    masked=submit(graph,"standard-masked")
                    with Image.open(img2img) as a, Image.open(masked) as b:
                        assert ImageChops.difference(a.convert("RGB"),b.convert("RGB")).getbbox() is not None
                    print("Standard VAEEncode/SetLatentNoiseMask graphs succeeded",flush=True)
                if args.compare_resident:
                    graph["100"]["inputs"]["resident_mib"]=args.resident_mib
                    graph["2"]["inputs"]["filename_prefix"]="resident-comfy"
                    resident=submit(graph,"resident")
                    from PIL import Image, ImageChops
                    with Image.open(native) as a, Image.open(resident) as b:
                        assert ImageChops.difference(a.convert("RGB"),b.convert("RGB")).getbbox() is None
                    print("Streaming and resident native RGB pixels exactly match",flush=True)
                if args.refine:
                    from PIL import Image
                    history=json.loads((output/"native-history.json").read_text())
                    refined=output/history["outputs"]["2" if args.latent_only else "203"]["images"][0]["filename"]
                    with Image.open(refined) as im:
                        assert im.size==(args.refine_width,args.refine_height)
                    print("Standard LatentUpscale and partial schedule refinement succeeded",flush=True)
                if args.shared:
                    history = json.loads((output/"native-history.json").read_text())
                    assert all(k in history["outputs"] for k in (("2","112") if args.conditioned else ("2","105","112")))
                    if args.conditioned:
                        print("Shared standard SDXL CONDITIONING and LoRA strengths succeeded",flush=True)
                    print("Shared NOISE/SIGMAS and standard VAE decode succeeded",flush=True)
                if args.edit:
                    from PIL import Image
                    import numpy as np
                    input_dir = base/"input"
                    input_dir.mkdir(exist_ok=True)
                    shutil.copyfile(native, input_dir/"source.png")
                    mask = np.zeros((args.height,args.width),dtype=np.uint8)
                    mask[args.height//4:args.height*3//4,args.width//4:args.width*3//4]=255
                    Image.fromarray(mask).save(input_dir/"mask.png")
                    edit = {
                        "1":{"class_type":"IllustriousMetalEdit","inputs":{"checkpoint":checkpoint.name,"positive":profile["prompt"],"negative":profile["negative_prompt"],"image":["3",0],"mask":["4",0],"denoise":0.5,"seed":args.seed,"steps":args.steps,"cfg":args.cfg,"sampler":"dpmpp_2m","scheduler":"karras"}},
                        "2":{"class_type":"SaveImage","inputs":{"images":["1",0],"filename_prefix":"masked-edit"}},
                        "3":{"class_type":"LoadImage","inputs":{"image":"source.png"}},
                        "4":{"class_type":"LoadImageMask","inputs":{"image":"mask.png","channel":"red"}}
                    }
                    changed = submit(edit,"edit")
                    before = np.asarray(Image.open(native).convert("RGB"))
                    after = np.asarray(Image.open(changed).convert("RGB"))
                    assert np.array_equal(before[mask==0],after[mask==0]),"Outside-mask pixels changed"
                    assert not np.array_equal(before[mask!=0],after[mask!=0]),"No inside-mask change"
                    print("Mask outside pixels exact; inside changed",flush=True)
                if args.mps and not args.shared and not args.native_only:
                    standard = {
                        "1":{"class_type":"CheckpointLoaderSimple","inputs":{"ckpt_name":checkpoint.name}},
                        "2":{"class_type":"SaveImage","inputs":{"images":["8",0],"filename_prefix":"standard-comfy"}},
                        "4":{"class_type":"CLIPTextEncode","inputs":{"text":profile["prompt"],"clip":["1",1]}},
                        "5":{"class_type":"CLIPTextEncode","inputs":{"text":profile["negative_prompt"],"clip":["1",1]}},
                        "6":{"class_type":"EmptyLatentImage","inputs":{"width":args.width,"height":args.height,"batch_size":1}},
                        "7":{"class_type":"KSampler","inputs":{"model":["1",0],"positive":["4",0],"negative":["5",0],"latent_image":["6",0],"seed":args.seed,"steps":args.steps,"cfg":args.cfg,"sampler_name":args.sampler,"scheduler":args.scheduler,"denoise":1}},
                        "8":{"class_type":"VAEDecode","inputs":{"samples":["7",0],"vae":["1",2]}}
                    }
                    model, clip = ["1",0], ["1",1]
                    for i, adapter in enumerate(adapters, 9):
                        standard[str(i)] = {"class_type":"LoraLoader","inputs":{"model":model,"clip":clip,"lora_name":adapter.name,"strength_model":args.strength_model,"strength_clip":args.strength_clip}}
                        model, clip = [str(i),0],[str(i),1]
                    standard["7"]["inputs"]["model"] = model
                    standard["4"]["inputs"]["clip"] = clip
                    standard["5"]["inputs"]["clip"] = clip
                    submit(standard,"standard")
            finally:
                proc.terminate()
                try: proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

if __name__ == "__main__":
    main()
