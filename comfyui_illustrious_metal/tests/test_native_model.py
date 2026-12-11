"""Protocol and lifecycle tests using a CPU-only stand-in for the predictor."""
import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
comfy = types.ModuleType("comfy")
management = types.ModuleType("comfy.model_management")
management.throw_exception_if_processing_interrupted = lambda: None
comfy.model_management = management
spec = importlib.util.spec_from_file_location("native_model", ROOT / "native_model.py")
native = importlib.util.module_from_spec(spec)
with patch.dict(sys.modules,{"comfy":comfy,"comfy.model_management":management}):
    spec.loader.exec_module(native)

ECHO = """
import json,sys
r=sys.stdin.buffer; w=sys.stdout.buffer
w.write(b'ready\\n'); w.flush()
while line:=r.readline():
 h=json.loads(line); n=h['batch']*h['width']*h['height']*4*4
 x=r.read(n)
 r.read(h['batch']*(h['tokens']*2048+2816)*4)
 w.write(x);w.flush()
"""

class NativeModelTests(unittest.TestCase):
    def test_protocol_bchw_roundtrip_and_repeated_session(self):
        predictor = native.Predictor([sys.executable,"-c",ECHO])
        x=torch.arange(2*4*32*36,dtype=torch.float32).reshape(2,4,32,36)/100
        c=torch.ones((2,77,2048))
        y=torch.zeros((2,2816))
        for _ in range(2):
            with predictor.session():
                child=predictor.child
                for t in (999, 250.5):
                    self.assertTrue(torch.equal(x,predictor.evaluate(x,t,c,y)))
                with self.assertRaisesRegex(RuntimeError,"Concurrent"):
                    with predictor.session():
                        pass
            self.assertIsNone(predictor.child)
            self.assertEqual(child.poll(),0)

    def test_fp16_control_wire_exact_and_float_preserved(self):
        import json
        predictor=native.Predictor([])
        predictor.child=object()
        writes=[]
        predictor._write=lambda data:writes.append(bytes(data))
        predictor._read=lambda n:bytearray(n)
        x=torch.zeros(1,4,8,8)
        ctx=torch.zeros(1,77,2048)
        adm=torch.zeros(1,2816)
        half=torch.arange(320,dtype=torch.float16).reshape(1,320,1,1).expand(1,320,8,8)
        fp32=torch.full((1,1280,2,2),0.1234567)
        control={"input":[half],"middle":[fp32]}
        predictor.evaluate(x,999,ctx,adm,control)
        header=json.loads(writes[0])
        self.assertEqual(header["control"],1|(1<<9))
        self.assertEqual(header["control_half"],1)
        self.assertEqual(len(writes[4]),1*8*8*320*2)
        self.assertEqual(len(writes[5]),1*2*2*1280*4)
        self.assertTrue(np.array_equal(np.frombuffer(writes[4],dtype="<f2").astype(np.float32),half.permute(0,2,3,1).float().reshape(-1).numpy()))
        self.assertTrue(np.array_equal(np.frombuffer(writes[5],dtype="<f4"),fp32.permute(0,2,3,1).reshape(-1).numpy()))

    def test_controllora_with_patched_base_scoped(self):
        class ControlLora: pass
        control=types.SimpleNamespace(previous_controlnet=ControlLora())
        model=types.SimpleNamespace()
        with patch.dict(sys.modules,{"comfy.controlnet":types.SimpleNamespace(ControlLora=ControlLora)}):
            controls=native.check_control_models({"positive":[{"control":control}],"negative":[{"control":control}]},True)
            self.assertEqual(controls,[control.previous_controlnet])
            self.assertEqual(native.check_control_models({"positive":[{"control":control}]},False),[])
            command=["binary","--lora-scale","0.5"]
            with self.assertRaisesRegex(RuntimeError,"interrupt"):
                with native.control_overlay_command(command,model,controls) as effective:
                    self.assertEqual(effective[-2],"--control-overlay")
                    path=Path(effective[-1])
                    self.assertEqual(str(path),model.native_control_overlay)
                    path.write_bytes(b"test")
                    raise RuntimeError("interrupt")
            self.assertFalse(path.exists())
            self.assertFalse(hasattr(model,"native_control_overlay"))
            with native.control_overlay_command(["binary","--lora-scale","0"],model,controls) as effective:
                self.assertEqual(effective,["binary","--lora-scale","0"])

    def test_control_entries_pop_order_broadcast_and_validation(self):
        down=torch.ones((1,320,16,24))
        middle=torch.full((2,1280,4,6),2.)
        up=torch.full((1,1280,1,1),3.)
        control={"input":[None,down],"middle":[middle],"output":[up]}
        entries=native.control_entries(control,2,16,24)
        self.assertEqual(tuple(entries[0].shape),(2,320,16,24))
        self.assertIsNone(entries[1])
        self.assertTrue(torch.equal(entries[9],middle))
        self.assertEqual(tuple(entries[10].shape),(2,1280,4,6))
        self.assertTrue(torch.all(entries[10]==3))
        self.assertEqual(len(control["input"]),2)
        t2i=native.control_entries({"input":[None]*9+[down]},2,16,24)
        self.assertTrue(torch.equal(t2i[0],entries[0]))
        for bad in ({"output":[torch.zeros(1,320,4,6)]},
                    {"input":[down]+[None]*9},{"middle":[torch.zeros(3,1280,4,6)]},
                    {"other":[]},{"input":[torch.zeros(1,320,15,24)]}):
            with self.assertRaises(ValueError):
                native.control_entries(bad,2,16,24)

    def test_clip_lora_chain_zero_independent_strength_and_missing_target(self):
        class Clip:
            cond_stage_model=object()
            def __init__(self,applied=()): self.applied=applied
            def clone(self): return Clip(self.applied)
            def add_patches(self,patches,strength):
                self.applied+=((patches,strength),)
                return list(patches)
        te="lora_te1_text_model_encoder_layers_0_mlp_fc1"
        tensors={te+".lora_up.weight":1,te+".lora_down.weight":2,"lora_unet_example.lora_up.weight":3}
        def mapped(data,key_map):
            self.assertTrue(all(k.startswith(te+".") for k in data))
            return {"clip_l.weight":7}
        comfy.lora=types.SimpleNamespace(model_lora_keys_clip=lambda *a:{te:"clip_l.weight"},load_lora=mapped)
        comfy.utils=types.SimpleNamespace(load_torch_file=lambda *a,**k:tensors)
        with patch.dict(sys.modules,{"comfy":comfy}):
            original=Clip()
            result=native.apply_clip_loras(original,[("first",.4,0),("second",.5,.25),("third",.7)])
            self.assertEqual(original.applied,())
            self.assertEqual([s for _,s in result.applied],[.25,.7])
            with self.assertRaisesRegex(ValueError,"finite"):
                native.apply_clip_loras(original,[("bad",.5,float("nan"))])
            comfy.lora.model_lora_keys_clip=lambda *a:{}
            with self.assertRaisesRegex(ValueError,"Unsupported CLIP"):
                native.apply_clip_loras(original,[("bad",.5,.25)])

    def test_control_lora_memory_reservation_is_scoped(self):
        class Control:
            def inference_memory_requirements(self,dtype):return 12
        c=Control()
        with self.assertRaisesRegex(RuntimeError,"interrupt"):
            with native.reserve_control_lora_memory([c],123):
                self.assertEqual(c.inference_memory_requirements(torch.float16),135)
                raise RuntimeError("interrupt")
        self.assertEqual(c.inference_memory_requirements(torch.float16),12)
        self.assertNotIn("inference_memory_requirements",vars(c))

    def test_control_lora_checkpoint_source_is_scoped_and_lazy(self):
        from safetensors.torch import save_file
        import tempfile
        class ControlLora:
            def pre_run(self,model,fn):
                sd=model.diffusion_model.state_dict()
                self.result={k:sd[k] for k in sd}
        controlmod=types.SimpleNamespace(ControlLora=ControlLora)
        original=ControlLora.pre_run
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"checkpoint.safetensors"
            save_file({
                "model.diffusion_model.input_blocks.0.0.weight":torch.ones(1,dtype=torch.float16),
                "model.diffusion_model.middle_block.0.bias":torch.zeros(1,dtype=torch.float16),
                "model.diffusion_model.output_blocks.0.0.weight":torch.ones(1),
                "conditioner.test":torch.ones(1),
            },str(path))
            model=types.SimpleNamespace(diffusion_model=native.NativeDiffusion(),native_checkpoint=str(path),get_dtype=lambda:torch.float16)
            ordinary=types.SimpleNamespace(diffusion_model=torch.nn.Linear(1,1))
            with patch.dict(sys.modules,{"comfy.controlnet":controlmod}), patch.object(management,"get_torch_device",lambda:torch.device("cpu"),create=True):
                native.install_control_lora_source()
                hook=ControlLora.pre_run
                native.install_control_lora_source()
                self.assertIs(ControlLora.pre_run,hook)
                c=ControlLora()
                c.pre_run(model,lambda x:x)
                self.assertEqual(set(c.result),{"input_blocks.0.0.weight","middle_block.0.bias"})
                self.assertEqual(len(model.diffusion_model.state_dict()),0)
                overlay=Path(tmp)/"overlay.safetensors"
                save_file({"input_blocks.0.0.weight":torch.full((1,),2,dtype=torch.float16)},str(overlay))
                model.native_control_overlay=str(overlay)
                c.pre_run(model,lambda x:x)
                self.assertEqual(c.result["input_blocks.0.0.weight"].item(),2)
                self.assertEqual(c.result["middle_block.0.bias"].item(),0)
                c.pre_run(ordinary,lambda x:x)
                self.assertEqual(set(c.result),{"weight","bias"})
        self.assertIsNot(ControlLora.pre_run,original)

    def test_native_key_discovery_is_scoped(self):
        stub=types.SimpleNamespace(model_lora_keys_unet=lambda model,key_map:dict(key_map,ordinary="ordinary.weight"))
        old=getattr(comfy,"lora",None)
        comfy.lora=stub
        try:
            with patch.dict(sys.modules,{"comfy":comfy}):
                native.install_native_lora_keys()
                hook=stub.model_lora_keys_unet
                native.install_native_lora_keys()
                self.assertIs(hook,stub.model_lora_keys_unet)
                key="diffusion_model.input_blocks.0.0.weight"
                model=types.SimpleNamespace(diffusion_model=native.NativeDiffusion(),native_weight_shapes={key:(2,3,1,1)})
                result=hook(model,{"existing":"existing.weight"})
                self.assertEqual(result["lora_unet_input_blocks_0_0"],key)
                self.assertEqual(result["diffusion_model.input_blocks.0.0"],key)
                self.assertEqual(result["existing"],"existing.weight")
                self.assertEqual(hook(object(),{}),{"ordinary":"ordinary.weight"})
                self.assertEqual(sum(p.numel() for p in model.diffusion_model.parameters()),0)
        finally:
            comfy.lora=old

    def test_native_lora_export_and_rejection(self):
        from safetensors.torch import load_file
        import tempfile
        class LoRAAdapter:
            def __init__(self,weights): self.weights=weights
        key="diffusion_model.input_blocks.0.0.weight"
        up=torch.arange(2,dtype=torch.float16).reshape(2,1,1,1)
        down=torch.ones(1,3,1,1,dtype=torch.float16)
        p=LoRAAdapter((up,down,2,None,None,None))
        shapes={key:(2,3,1,1)}
        with patch.dict(sys.modules,{"comfy.weight_adapter.lora":types.SimpleNamespace(LoRAAdapter=LoRAAdapter)}):
            accepted,tensors=native.collect_native_lora({key:p,"clip.weight":object()},shapes,-.5,1)
            self.assertEqual(accepted,[key])
            self.assertEqual(len(tensors),3)
            self.assertEqual(native.collect_native_lora({key:p},shapes,0,1),([key],{}))
            for bad in (object(),LoRAAdapter((up,down,2,None,torch.ones(1),None)),LoRAAdapter((up,down[:,:,:,:0],2,None,None,None))):
                with self.assertRaises(ValueError):
                    native.collect_native_lora({key:bad},shapes,.5,1)
            with self.assertRaises(ValueError):
                native.collect_native_lora({key:p},shapes,float("nan"),1)
            with self.assertRaises(ValueError):
                native.collect_native_lora({key:p},shapes,.5,.9)
        first=types.SimpleNamespace(get_attachment=lambda key:((-.5,tensors),))
        second=types.SimpleNamespace(get_attachment=lambda key:())
        with native.patched_command(["engine","unet-server","checkpoint"],first) as cmd:
            path=Path(cmd[4])
            self.assertTrue(path.is_file())
            self.assertEqual(cmd[5:],["--lora-scale","-0.5","--lora-clip-scale","0"])
            stored=load_file(str(path))
            self.assertEqual(set(stored),set(tensors))
            self.assertTrue(all(torch.equal(stored[k],v) for k,v in tensors.items()))
        self.assertFalse(path.exists())
        with native.patched_command(["engine"],second) as cmd:
            self.assertEqual(cmd,["engine"])

    def test_child_failure_and_interruption_cleanup(self):
        predictor=native.Predictor([sys.executable,"-c","import sys;print('startup error',file=sys.stderr);sys.exit(2)"])
        with self.assertRaises((RuntimeError,EOFError)):
            with predictor.session():
                pass
        self.assertIsNone(predictor.child)
        predictor=native.Predictor([sys.executable,"-c",ECHO])
        with predictor.session():
            child=predictor.child
            with patch.object(management,"throw_exception_if_processing_interrupted",side_effect=ValueError("cancel")):
                with self.assertRaisesRegex(ValueError,"cancel"):
                    predictor.evaluate(torch.zeros((1,4,32,32)),999,torch.zeros((1,77,2048)),torch.zeros((1,2816)))
        self.assertIsNotNone(child.poll())

if __name__=="__main__":
    unittest.main()
