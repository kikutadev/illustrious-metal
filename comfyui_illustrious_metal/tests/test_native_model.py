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
