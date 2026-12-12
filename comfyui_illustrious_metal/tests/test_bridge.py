"""Bridge tests using lightweight ComfyUI stubs; no GPU or checkpoint required."""
import importlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from PIL import Image
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class BridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder_paths = types.ModuleType("folder_paths")
        folder_paths.get_filename_list = lambda kind: ["model.safetensors", "unsafe.ckpt"]
        folder_paths.get_full_path_or_raise = lambda kind, name: f"/{kind}/{name}"
        management = types.ModuleType("comfy.model_management")
        management.unload_all_models = lambda: None
        management.soft_empty_cache = lambda: None
        management.throw_exception_if_processing_interrupted = lambda: None
        comfy = types.ModuleType("comfy")
        comfy.model_management = management
        utils = types.ModuleType("comfy.utils")
        utils.ProgressBar = lambda steps: types.SimpleNamespace(update_absolute=lambda value, total: None)
        torch = types.ModuleType("torch")
        torch.from_numpy = lambda array: types.SimpleNamespace(unsqueeze=lambda axis: np.expand_dims(array, axis))
        package = types.ModuleType("illustrious_bridge_test")
        package.__path__ = [str(ROOT)]
        with patch.dict(sys.modules, {"folder_paths": folder_paths, "comfy": comfy,
                                      "comfy.model_management": management, "comfy.utils": utils, "torch": torch,
                                      package.__name__: package}):
            cls.bridge = importlib.import_module(package.__name__+".nodes")
            cls.client = cls.bridge.render_client

    def test_lora_chain_and_checkpoint_filter(self):
        lora = self.bridge.IllustriousMetalLoRA()
        first, = lora.append("detail.safetensors", 0.5)
        second, = lora.append("style.safetensors", -0.25, first)
        self.assertEqual(first, (("/loras/detail.safetensors", 0.5),))
        self.assertEqual(second[-1], ("/loras/style.safetensors", -0.25))
        self.assertEqual(self.bridge.IllustriousMetalGenerate.INPUT_TYPES()["required"]["checkpoint"][0], ["model.safetensors"])

    def test_independent_lora_strengths(self):
        node = self.bridge.IllustriousMetalLoRA()
        first, = node.append("a.safetensors", 0.5, strength_clip=0.0)
        second, = node.append("b.safetensors", 0.0, previous=first, strength_clip=-0.25)
        self.assertEqual(second, (("/loras/a.safetensors",0.5,0.0),("/loras/b.safetensors",0.0,-0.25)))
        cmd = self.client._command("/bin/engine","tok","model","profile","out",256,256,42,2,5,"euler","normal",second)
        self.assertEqual(cmd[-12:], ["--lora","/loras/a.safetensors","--lora-scale","0.5","--lora-clip-scale","0.0","--lora","/loras/b.safetensors","--lora-scale","0.0","--lora-clip-scale","-0.25"])

    def test_predictor_resident_memory_budget(self):
        with patch.object(self.client, "_binary", return_value=Path("/bin/engine")):
            self.assertEqual(self.client._predictor_command("model",None),["/bin/engine","unet-server","model"])
            cmd=self.client._predictor_command("model",(("adapter",.5,0),),resident_mib=6144)
            self.assertEqual(cmd[3:9],["--resident-mib","6144","--kv-contexts","2","--weight-read-threads","2"])
            self.assertEqual(cmd[-6:],["--lora","adapter","--lora-scale","0.5","--lora-clip-scale","0"])
            self.assertEqual(self.client._predictor_command("model",None,prefetch_mib=256)[3:],["--weight-prefetch-mib","256","--weight-read-threads","2"])
            self.assertEqual(self.client._predictor_command("model",None,resident_mib=1024,prefetch_mib=256).count("--weight-read-threads"),1)
            for budget in [-1,2049,1.5]:
                with self.assertRaises(ValueError):self.client._predictor_command("model",None,prefetch_mib=budget)
            for budget in [-1,8193,1.5]:
                with self.assertRaises(ValueError):
                    self.client._predictor_command("model",None,resident_mib=budget)

    def test_native_predictor_needs_no_external_tokenizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            engine=root/"engine"
            engine.write_text("#!/bin/sh\n")
            engine.chmod(0o755)
            with patch.dict(self.client.os.environ, {"ILLUSTRIOUS_METAL_BIN":str(engine),"ILLUSTRIOUS_METAL_TOKENIZER":str(root/"absent")}):
                self.assertEqual(self.client._predictor_command("model",None),[str(engine.resolve()),"unet-server","model"])
                with self.assertRaisesRegex(RuntimeError,"fetch-tokenizer"):
                    self.client._engine()

    def test_image_contract_and_command(self):
        calls = []
        def fake_run(cmd, log, steps):
            self.assertEqual(steps, 2)
            calls.append(cmd)
            self.assertEqual(json.loads(Path(cmd[3]).read_text())["prompt"], "--literal prompt")
            prefix = Path(cmd[6])
            Image.new("RGB", (256, 256), (255, 128, 0)).save(prefix.with_suffix(".png"))
            prefix.with_suffix(".json").write_text('{"steps": 2}')
        with patch.object(self.client, "_engine", return_value=(Path("/bin/engine"), Path("/tokenizer"))), patch.object(self.client, "_run", side_effect=fake_run):
            arr, metrics = self.bridge.IllustriousMetalGenerate().generate(
                "model.safetensors", "--literal prompt", "negative", 256, 256, 9, 2, 4,
                "euler", "normal", (("/loras/detail.safetensors", 0.5),))
        self.assertEqual(arr.shape, (1, 256, 256, 3))
        self.assertEqual(arr.dtype, np.float32)
        self.assertAlmostEqual(float(arr[0, 0, 0, 1]), 128/255)
        self.assertEqual(json.loads(metrics)["steps"], 2)
        self.assertEqual(calls[0][-4:], ["--lora", "/loras/detail.safetensors", "--lora-scale", "0.5"])
        self.assertFalse(Path(calls[0][3]).exists())

    def test_native_error_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "render.log"
            with self.assertRaisesRegex(RuntimeError, "test engine error"):
                self.client._run([sys.executable, "-c", "import sys; print('test engine error'); sys.exit(2)"], log)

    def test_progress_and_changed_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "render.log"
            seen = []
            with patch.object(self.client, "ProgressBar", lambda total: types.SimpleNamespace(update_absolute=lambda value, total: seen.append((value, total)))):
                self.client._run([sys.executable, "-c", "print('step 1/2 0.1s'); print('step 2/2 0.1s')"], log, 2)
            self.assertEqual(seen, [(1, 2), (2, 2)])
            before = self.bridge._signature(log)
            log.write_text("changed")
            self.assertNotEqual(before, self.bridge._signature(log))

    def test_masked_edit_image_contract(self):
        class Tensor:
            def __init__(self, a): self.a = a
            @property
            def ndim(self): return self.a.ndim
            @property
            def shape(self): return self.a.shape
            def detach(self): return self
            def cpu(self): return self
            def numpy(self): return self.a
        image = Tensor(np.full((1, 256, 288, 3), 0.5, np.float32))
        mask = Tensor(np.zeros((1, 256, 288), np.float32))
        def fake_run(cmd, log, steps):
            prefix = Path(cmd[6])
            with Image.open(cmd[cmd.index("--init-image")+1]) as im:
                self.assertEqual(im.size, (288,256))
                self.assertEqual(im.getpixel((0,0)), (128,128,128))
                im.save(prefix.with_suffix(".png"))
            with Image.open(cmd[cmd.index("--mask")+1]) as im:
                self.assertEqual(im.size, (288,256))
                self.assertEqual(im.getpixel((0,0)), 0)
            self.assertEqual(cmd[cmd.index("--strength")+1], "0.5")
            prefix.with_suffix(".json").write_text('{"steps": 2}')
        with patch.object(self.client, "_engine", return_value=(Path("/bin/engine"), Path("/tokenizer"))), patch.object(self.client, "_run", side_effect=fake_run):
            arr,_ = self.bridge.IllustriousMetalEdit().edit("model.safetensors","p","n",image,0.5,9,2,4,"euler","normal",mask=mask)
        self.assertEqual(arr.shape, (1,256,288,3))
        with self.assertRaisesRegex(ValueError,"one RGB"):
            self.bridge.IllustriousMetalEdit().edit("model.safetensors","p","n",Tensor(np.zeros((2,256,288,3))),0.5,9,2,4,"euler","normal")

    def test_shared_sampler_and_validation(self):
        class Tensor:
            def __init__(self, a): self.a = a
            def detach(self): return self
            def cpu(self): return self
            def float(self): return self
            def numpy(self): return self.a
        empty = {"samples": Tensor(np.zeros((1,4,32,36),np.float32))}
        raw = np.arange(1*4*32*36,dtype=np.float32).reshape(1,4,32,36)
        noise = types.SimpleNamespace(generate_noise=lambda latent: Tensor(raw))
        sigmas = Tensor(np.array([14.61464, 1.0, 0.0],np.float32))
        node = self.bridge.IllustriousMetalSample()
        with patch.object(node,"generate",return_value="sent") as generate:
            self.assertEqual(node.sample("m","p","n",42,99,5,"dpmpp_2m","karras",empty,noise=noise,sigmas=sigmas),"sent")
            args, kwargs = generate.call_args
            self.assertEqual(args[3:7],(288,256,42,2))
            np.testing.assert_array_equal(kwargs["noise_array"],raw.transpose(0,2,3,1))
            self.assertEqual(kwargs["explicit_schedule"]["timesteps"][0],999)
            self.assertTrue(kwargs["return_latent"])
        for invalid in ({"samples": Tensor(raw)}, dict(empty,noise_mask=Tensor(np.zeros((1,32,36)))), {"samples": Tensor(np.zeros((17,4,32,36)))}):
            with self.assertRaises(ValueError):
                node.sample("m","p","n",42,2,5,"euler","karras",invalid)
        with patch.object(node,"generate",return_value="sent") as generate:
            node.sample("m","p","n",42,2,5,"euler","normal",{"samples":Tensor(raw)},sigmas=Tensor(np.array([1.,0.1,0.],np.float32)))
            np.testing.assert_array_equal(generate.call_args.kwargs["clean_latent"],raw.transpose(0,2,3,1)*np.float32(0.13025))
        for invalid in ([15.,0.1,0.], [14.61464,1.,1.,0.], [14.61464,float("nan"),0.], [14.61464,1.,0.2]):
            with self.assertRaises(ValueError):
                self.bridge._sdxl_schedule(Tensor(np.array(invalid,np.float32)))
        with self.assertRaisesRegex(ValueError,"deterministic"):
            node.sample("m","p","n",42,2,5,"euler_ancestral","karras",empty,noise=noise)

    def test_latent_output_layout_and_scale(self):
        raw = np.arange(32*32*4,dtype=np.float32).reshape(32,32,4) / 4096
        def fake_run(cmd, log, steps):
            prefix=Path(cmd[6])
            Image.new("RGB",(256,256)).save(prefix.with_suffix(".png"))
            prefix.with_suffix(".json").write_text('{"steps":2}')
            raw.astype("<f4").tofile(prefix.with_name(prefix.name+"-latent.f32"))
        with patch.object(self.client,"_engine",return_value=(Path("/bin/engine"),Path("/tokenizer"))), patch.object(self.client,"_run",side_effect=fake_run), patch.object(self.client.torch,"from_numpy",side_effect=lambda x: x if x.ndim==4 else types.SimpleNamespace(unsqueeze=lambda axis:np.expand_dims(x,axis))):
            image, metrics, latent=self.bridge.IllustriousMetalGenerate().generate("m","p","n",256,256,42,2,5,"euler","normal",return_latent=True)
        np.testing.assert_array_equal(latent["samples"],raw.transpose(2,0,1)[None]/np.float32(0.13025))

    def test_external_conditioning_contract(self):
        class Tensor:
            def __init__(self,a): self.a=a
            def detach(self): return self
            def cpu(self): return self
            def float(self): return self
            def numpy(self): return self.a
        ctx=Tensor(np.ones((1,77,2048),np.float32))
        pooled=Tensor(np.full((1,1280),2,np.float32))
        entry=[[ctx,{"pooled_output":pooled,"width":512,"height":768,"crop_w":0,"crop_h":8,"target_width":896,"target_height":1152}]]
        data,sizes=self.bridge._conditioning_array(entry)
        self.assertEqual(sizes,(768,512,8,0,1152,896))
        self.assertEqual(data.size,77*2048+1280)
        np.testing.assert_array_equal(data[-1280:],np.full(1280,2,np.float32))
        self.assertEqual(self.bridge._conditioning_array([[ctx,{"pooled_output":pooled}]])[1],(768,768,0,0,768,768))
        for bad in ([],entry*2,[[ctx,dict(entry[0][1],mask=ctx)]],[[ctx,{}]],[[Tensor(np.zeros((1,77,768))),{"pooled_output":pooled}]],[[Tensor(np.full((1,77,2048),np.nan)),{"pooled_output":pooled}]]):
            with self.assertRaises(ValueError):
                self.bridge._conditioning_array(bad)
        node=self.bridge.IllustriousMetalConditionedSample()
        self.assertEqual(node.INPUT_TYPES()["required"]["positive"],("CONDITIONING",))
        with patch.object(node,"sample",return_value="sent") as sample:
            self.assertEqual(node.sample_conditioned("m",entry,entry,42,2,5,"euler","normal",{}),"sent")
            self.assertEqual(sample.call_args.kwargs["conditions"][2],sizes)
        with self.assertRaisesRegex(ValueError,"CLIP LoRA"):
            node.sample_conditioned("m",entry,entry,42,2,5,"euler","normal",{},loras=(("a",0.5),))
        with self.assertRaisesRegex(ValueError,"metadata must match"):
            node.sample_conditioned("m",entry,[[ctx,{"pooled_output":pooled}]],42,2,5,"euler","normal",{})

    def test_latent_only_output_needs_no_png(self):
        class Tensor:
            def __init__(self,a): self.a=a
            def detach(self): return self
            def cpu(self): return self
            def float(self): return self
            def numpy(self): return self.a
        raw = np.arange(32*32*4,dtype=np.float32).reshape(32,32,4)
        def fake_run(cmd,log,steps):
            self.assertIn("--latent-only",cmd)
            prefix=Path(cmd[6])
            prefix.with_suffix(".json").write_text('{"latent_only":true}')
            raw.astype("<f4").tofile(prefix.with_name(prefix.name+"-latent.f32"))
        with patch.object(self.client,"_engine",return_value=(Path("/bin/engine"),Path("/tokenizer"))), patch.object(self.client,"_run",side_effect=fake_run), patch.object(self.client.torch,"from_numpy",side_effect=lambda x:x):
            latent,metrics=self.bridge.IllustriousMetalLatent().sample("m","p","n",42,2,5,"euler","normal",{"samples":Tensor(np.zeros((1,4,32,32),np.float32))})
        self.assertTrue(json.loads(metrics)["latent_only"])
        np.testing.assert_array_equal(latent["samples"],raw.transpose(2,0,1)[None]/np.float32(0.13025))

    def test_batch_manifest_noise_and_outputs(self):
        noise = np.arange(2*32*32*4,dtype=np.float32).reshape(2,32,32,4)
        def fake_run(cmd, log, steps, count):
            self.assertEqual(cmd[1],"render-batch")
            self.assertEqual(count,2)
            self.assertIn("--reuse-text",cmd)
            jobs=json.loads(Path(cmd[3]).read_text())
            self.assertEqual([j["seed"] for j in jobs],[42,43])
            for i,job in enumerate(jobs):
                np.testing.assert_array_equal(np.fromfile(job["initial_noise"],dtype="<f4"),noise[i].ravel())
                prefix=Path(job["prefix"])
                Image.new("RGB",(256,256),(i,0,0)).save(prefix.with_suffix(".png"))
                prefix.with_suffix(".json").write_text(json.dumps({"seed":job["seed"]}))
                noise[i].astype("<f4").tofile(prefix.with_name(prefix.name+"-latent.f32"))
        with patch.object(self.client,"_engine",return_value=(Path("/bin/engine"),Path("/tokenizer"))), patch.object(self.client,"_run",side_effect=fake_run), patch.object(self.client.torch,"from_numpy",side_effect=lambda x:x):
            images,metrics,latent=self.client._batch_generate("m","p","n",256,256,42,2,5,"euler","normal",None,2,noise,None)
        self.assertEqual(images.shape,(2,256,256,3))
        self.assertEqual([r["seed"] for r in json.loads(metrics)],[42,43])
        np.testing.assert_array_equal(latent["samples"],noise.transpose(0,3,1,2)/np.float32(0.13025))

    def test_workflow_matches_inputs(self):
        api = json.loads((ROOT / "workflows/generate-api.json").read_text())
        required = self.bridge.IllustriousMetalGenerate.INPUT_TYPES()["required"]
        self.assertEqual(set(api["1"]["inputs"]), set(required))
        self.assertEqual(api["2"]["inputs"]["images"], ["1", 0])
        ui = json.loads((ROOT / "workflows/generate.json").read_text())
        self.assertEqual(ui["nodes"][0]["type"], api["1"]["class_type"])
        self.assertEqual(ui["links"][0][-1], "IMAGE")
        sample = json.loads((ROOT / "workflows/sample-api.json").read_text())
        required = self.bridge.IllustriousMetalSample.INPUT_TYPES()["required"]
        self.assertTrue(set(required) <= set(sample["4"]["inputs"]))
        self.assertEqual(sample["4"]["inputs"]["noise"], ["2",0])
        self.assertEqual(sample["4"]["inputs"]["sigmas"], ["3",0])
        refine = json.loads((ROOT / "workflows/latent-refine-api.json").read_text())
        refine_ui = json.loads((ROOT / "workflows/latent-refine.json").read_text())
        self.assertEqual(refine["4"]["class_type"], "IllustriousMetalLatent")
        self.assertEqual(refine["5"]["inputs"]["samples"], ["4",0])
        self.assertEqual(refine["7"]["inputs"]["sigmas"], ["6",1])
        nodes = {n["id"]:n for n in refine_ui["nodes"]}
        for lid,src,slot,dst,port,kind in refine_ui["links"]:
            output = nodes[src]["outputs"][slot]
            entry = nodes[dst]["inputs"][port]
            self.assertEqual(output["type"],kind)
            self.assertEqual(entry["type"],kind)
            self.assertIn(lid,output["links"])
            self.assertEqual(entry["link"],lid)
            self.assertEqual(refine[str(dst)]["inputs"][entry["name"]],[str(src),slot])
        conditioned = json.loads((ROOT / "workflows/conditioned-api.json").read_text())
        required = self.bridge.IllustriousMetalConditionedSample.INPUT_TYPES()["required"]
        self.assertTrue(set(required) <= set(conditioned["7"]["inputs"]))
        self.assertEqual(conditioned["7"]["inputs"]["positive"],["2",0])
        self.assertEqual(conditioned["7"]["inputs"]["negative"],["3",0])
        self.assertEqual(conditioned["8"]["inputs"]["samples"],["7",0])
        native = json.loads((ROOT / "workflows/native-checkpoint-api.json").read_text())
        native_ui = json.loads((ROOT / "workflows/native-checkpoint.json").read_text())
        self.assertEqual(native["1"]["class_type"],"IllustriousMetalCheckpoint")
        self.assertEqual(set(native["1"]["inputs"]),set(self.bridge.IllustriousMetalCheckpoint.INPUT_TYPES()["required"]))
        self.assertEqual(self.bridge.IllustriousMetalCheckpoint.RETURN_TYPES,("MODEL","CLIP","VAE"))
        self.assertEqual(native["6"]["inputs"]["model"],["1",0])
        nodes = {n["id"]:n for n in native_ui["nodes"]}
        for lid,src,slot,dst,port,kind in native_ui["links"]:
            self.assertEqual(nodes[src]["outputs"][slot]["type"],kind)
            self.assertIn(lid,nodes[src]["outputs"][slot]["links"])
            entry = nodes[dst]["inputs"][port]
            self.assertEqual(entry["type"],kind)
            self.assertEqual(entry["link"],lid)
            self.assertEqual(native[str(dst)]["inputs"][entry["name"]],[str(src),slot])
        dual = json.loads((ROOT / "workflows/generate-loras-api.json").read_text())
        self.assertEqual(dual["1"]["inputs"]["loras"], ["4",0])
        self.assertEqual(dual["4"]["inputs"]["previous"], ["3",0])
        dual_ui = json.loads((ROOT / "workflows/generate-loras.json").read_text())
        self.assertEqual(len(dual_ui["links"]), 3)
        self.assertEqual(dual_ui["nodes"][0]["inputs"][0]["link"], 3)


if __name__ == "__main__":
    unittest.main()
