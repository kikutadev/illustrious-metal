"""Bridge tests using lightweight ComfyUI stubs; no GPU or checkpoint required."""
import importlib.util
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
        spec = importlib.util.spec_from_file_location("illustrious_bridge", ROOT / "__init__.py")
        cls.bridge = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"folder_paths": folder_paths, "comfy": comfy,
                                      "comfy.model_management": management, "comfy.utils": utils, "torch": torch}):
            spec.loader.exec_module(cls.bridge)

    def test_lora_chain_and_checkpoint_filter(self):
        lora = self.bridge.IllustriousMetalLoRA()
        first, = lora.append("detail.safetensors", 0.5)
        second, = lora.append("style.safetensors", -0.25, first)
        self.assertEqual(first, (("/loras/detail.safetensors", 0.5),))
        self.assertEqual(second[-1], ("/loras/style.safetensors", -0.25))
        self.assertEqual(self.bridge.IllustriousMetalGenerate.INPUT_TYPES()["required"]["checkpoint"][0], ["model.safetensors"])

    def test_image_contract_and_command(self):
        calls = []
        def fake_run(cmd, log, steps):
            self.assertEqual(steps, 2)
            calls.append(cmd)
            self.assertEqual(json.loads(Path(cmd[3]).read_text())["prompt"], "--literal prompt")
            prefix = Path(cmd[6])
            Image.new("RGB", (256, 256), (255, 128, 0)).save(prefix.with_suffix(".png"))
            prefix.with_suffix(".json").write_text('{"steps": 2}')
        with patch.object(self.bridge, "_engine", return_value=(Path("/bin/engine"), Path("/tokenizer"))), patch.object(self.bridge, "_run", side_effect=fake_run):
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
                self.bridge._run([sys.executable, "-c", "import sys; print('test engine error'); sys.exit(2)"], log)

    def test_progress_and_changed_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "render.log"
            seen = []
            with patch.object(self.bridge, "ProgressBar", lambda total: types.SimpleNamespace(update_absolute=lambda value, total: seen.append((value, total)))):
                self.bridge._run([sys.executable, "-c", "print('step 1/2 0.1s'); print('step 2/2 0.1s')"], log, 2)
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
        with patch.object(self.bridge, "_engine", return_value=(Path("/bin/engine"), Path("/tokenizer"))), patch.object(self.bridge, "_run", side_effect=fake_run):
            arr,_ = self.bridge.IllustriousMetalEdit().edit("model.safetensors","p","n",image,0.5,9,2,4,"euler","normal",mask=mask)
        self.assertEqual(arr.shape, (1,256,288,3))
        with self.assertRaisesRegex(ValueError,"one RGB"):
            self.bridge.IllustriousMetalEdit().edit("model.safetensors","p","n",Tensor(np.zeros((2,256,288,3))),0.5,9,2,4,"euler","normal")

    def test_workflow_matches_inputs(self):
        api = json.loads((ROOT / "workflows/generate-api.json").read_text())
        required = self.bridge.IllustriousMetalGenerate.INPUT_TYPES()["required"]
        self.assertEqual(set(api["1"]["inputs"]), set(required))
        self.assertEqual(api["2"]["inputs"]["images"], ["1", 0])
        ui = json.loads((ROOT / "workflows/generate.json").read_text())
        self.assertEqual(ui["nodes"][0]["type"], api["1"]["class_type"])
        self.assertEqual(ui["links"][0][-1], "IMAGE")
        dual = json.loads((ROOT / "workflows/generate-loras-api.json").read_text())
        self.assertEqual(dual["1"]["inputs"]["loras"], ["4",0])
        self.assertEqual(dual["4"]["inputs"]["previous"], ["3",0])
        dual_ui = json.loads((ROOT / "workflows/generate-loras.json").read_text())
        self.assertEqual(len(dual_ui["links"]), 3)
        self.assertEqual(dual_ui["nodes"][0]["inputs"][0]["link"], 3)


if __name__ == "__main__":
    unittest.main()
