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
    parser.add_argument("--profile", type=Path, default=ROOT / "examples/gallery-rain.json")
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--mps", action="store_true", help="Also render an ordinary ComfyUI KSampler graph (seed matched, not noise matched)")
    parser.add_argument("--edit", action="store_true", help="Test a masked edit and verify exact outside-mask pixels")
    args = parser.parse_args()
    comfy, checkpoint, adapter, output = [p.resolve() for p in (args.comfy,args.checkpoint,args.adapter,args.output)]
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="illustrious-comfy-qa-") as tmp:
        base = Path(tmp)
        adapters = [adapter, *(p.resolve() for p in args.extra_adapter)]
        for folder, target in [("custom_nodes/illustrious_metal", ROOT / "comfyui_illustrious_metal"),("models/checkpoints/"+checkpoint.name,checkpoint),*(("models/loras/"+p.name,p) for p in adapters)]:
            p = base / folder
            p.parent.mkdir(parents=True, exist_ok=True)
            p.symlink_to(target)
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
                graph = json.loads((ROOT/"comfyui_illustrious_metal/workflows/generate-api.json").read_text())
                profile = json.loads(args.profile.read_text())
                graph["1"]["inputs"].update(checkpoint=checkpoint.name,width=args.width,height=args.height,steps=args.steps,seed=391803,cfg=5,positive=profile["prompt"],negative=profile["negative_prompt"])
                for i, adapter in enumerate(adapters, 3):
                    inputs = {"lora_name":adapter.name,"strength":0.5}
                    if i > 3: inputs["previous"] = [str(i-1),0]
                    graph[str(i)]={"class_type":"IllustriousMetalLoRA","inputs":inputs}
                graph["1"]["inputs"]["loras"] = [str(len(adapters)+2),0]
                graph["2"]["inputs"]["filename_prefix"]="native-comfy"

                def submit(graph, name):
                    prompt_id = request("/prompt",{"prompt":graph})["prompt_id"]
                    for _ in range(600):
                        history = request("/history/"+prompt_id)
                        if prompt_id in history:
                            result = history[prompt_id]
                            (output/(name+"-history.json")).write_text(json.dumps(result,indent=2))
                            assert result["status"]["status_str"]=="success",result["status"]
                            images = result["outputs"]["2"]["images"]
                            from PIL import Image
                            p = output / images[0]["filename"]
                            with Image.open(p) as im:
                                assert im.size == (args.width,args.height)
                            print("Real ComfyUI graph succeeded:",p,flush=True)
                            return p
                        if proc.poll() is not None: raise RuntimeError("ComfyUI exited during generation")
                        time.sleep(1)
                    raise RuntimeError("ComfyUI graph timeout")

                native = submit(graph, "native")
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
                        "1":{"class_type":"IllustriousMetalEdit","inputs":{"checkpoint":checkpoint.name,"positive":profile["prompt"],"negative":profile["negative_prompt"],"image":["3",0],"mask":["4",0],"denoise":0.5,"seed":391803,"steps":args.steps,"cfg":5,"sampler":"dpmpp_2m","scheduler":"karras"}},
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
                if args.mps:
                    standard = {
                        "1":{"class_type":"CheckpointLoaderSimple","inputs":{"ckpt_name":checkpoint.name}},
                        "2":{"class_type":"SaveImage","inputs":{"images":["8",0],"filename_prefix":"standard-comfy"}},
                        "4":{"class_type":"CLIPTextEncode","inputs":{"text":profile["prompt"],"clip":["1",1]}},
                        "5":{"class_type":"CLIPTextEncode","inputs":{"text":profile["negative_prompt"],"clip":["1",1]}},
                        "6":{"class_type":"EmptyLatentImage","inputs":{"width":args.width,"height":args.height,"batch_size":1}},
                        "7":{"class_type":"KSampler","inputs":{"model":["1",0],"positive":["4",0],"negative":["5",0],"latent_image":["6",0],"seed":391803,"steps":args.steps,"cfg":5,"sampler_name":"dpmpp_2m","scheduler":"karras","denoise":1}},
                        "8":{"class_type":"VAEDecode","inputs":{"samples":["7",0],"vae":["1",2]}}
                    }
                    model, clip = ["1",0], ["1",1]
                    for i, adapter in enumerate(adapters, 9):
                        standard[str(i)] = {"class_type":"LoraLoader","inputs":{"model":model,"clip":clip,"lora_name":adapter.name,"strength_model":0.5,"strength_clip":0.5}}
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
