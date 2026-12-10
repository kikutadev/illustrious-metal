"""Experimental standard MODEL wrapper for the native SDXL epsilon predictor."""
import contextlib
import json
import os
import select
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch
import comfy.model_management as model_management


class Predictor:
    def __init__(self, command):
        self.command = command
        self.child = None

    @contextlib.contextmanager
    def session(self):
        if self.child is not None:
            raise RuntimeError("Concurrent Illustrious Metal sampling is unsupported")
        with tempfile.TemporaryFile() as log:
            self.child = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, bufsize=0)
            try:
                if self._read(6) != b"ready\n":
                    raise RuntimeError("Native predictor startup failed")
                yield self
            except (BrokenPipeError, EOFError, RuntimeError) as exc:
                if self.child.poll() is not None:
                    log.seek(0)
                    raise RuntimeError(f"Native predictor failed: {log.read().decode(errors='replace')[-8192:]}") from exc
                raise
            finally:
                child, self.child = self.child, None
                if child.poll() is None:
                    try:
                        child.stdin.close()
                        child.wait(timeout=3)
                    except (BrokenPipeError, subprocess.TimeoutExpired):
                        child.terminate()
                        try:
                            child.wait(timeout=3)
                        except subprocess.TimeoutExpired:
                            child.kill()
                            child.wait()
                child.stdin.close()
                child.stdout.close()

    def _read(self, count):
        chunks = bytearray()
        fd = self.child.stdout.fileno()
        while len(chunks) < count:
            model_management.throw_exception_if_processing_interrupted()
            if select.select([fd],[],[],0.25)[0]:
                data = os.read(fd,min(count-len(chunks),65536))
                if not data:
                    raise EOFError("Native predictor closed stdout")
                chunks.extend(data)
        return chunks

    def _write(self, data):
        view = memoryview(data)
        fd = self.child.stdin.fileno()
        while view:
            model_management.throw_exception_if_processing_interrupted()
            if select.select([],[fd],[],0.25)[1]:
                view = view[os.write(fd,view[:65536]):]

    def evaluate(self, x, t, context, adm):
        child = self.child
        if child is None:
            raise RuntimeError("Native predictor must run within a sampling session")
        b,c,h,w = x.shape
        header = dict(batch=b,width=w,height=h,tokens=context.shape[1],timestep=float(t))
        self._write(json.dumps(header).encode()+b"\n")
        for a in (x.permute(0,2,3,1),context,adm):
            self._write(a.detach().cpu().float().contiguous().numpy().astype("<f4",copy=False).tobytes())
        data = self._read(b*h*w*4*4)
        if len(data) != b*h*w*4*4:
            raise EOFError("Incomplete native epsilon response")
        result = np.frombuffer(data,dtype="<f4").copy().reshape(b,h,w,4).transpose(0,3,1,2)
        if not np.isfinite(result).all():
            raise RuntimeError("Nonfinite native epsilon response")
        return torch.from_numpy(np.ascontiguousarray(result)).to(x.device)


def _check_model(patcher, checkpoint, wrapped=False):
    from comfy import model_base
    if type(patcher.model) is not model_base.SDXL or patcher.model.model_type != model_base.ModelType.EPS:
        raise ValueError("Native MODEL requires an SDXL EPS base checkpoint")
    init = getattr(patcher,"cached_patcher_init",None)
    if not init or not init[1] or Path(init[1][0]).resolve() != Path(checkpoint).resolve():
        raise ValueError("Native checkpoint must be the same standard CheckpointLoaderSimple file")
    for key in ("patches","object_patches","hook_patches","weight_wrapper_patches"):
        if getattr(patcher,key,None):
            raise ValueError(f"Unsupported MODEL modifications: {key}. Apply U-Net LoRA through native LoRA nodes.")
    if patcher.model_options.get("model_function_wrapper"):
        raise ValueError("Existing MODEL function wrapper is unsupported")
    options = patcher.model_options.get("transformer_options",{})
    if options.get("patches") or options.get("patches_replace"):
        raise ValueError("Existing transformer patches are unsupported")
    if not wrapped and (getattr(patcher,"wrappers",{}) or options.get("wrappers")):
        raise ValueError("Existing MODEL wrappers are unsupported")


def wrap_model(model, checkpoint, command):
    from comfy.patcher_extension import WrappersMP
    _check_model(model,checkpoint)
    patched = model.clone()
    predictor = Predictor(command)
    def outer(executor,*args,**kwargs):
        _check_model(executor.class_obj.model_patcher,checkpoint,wrapped=True)
        with predictor.session():
            return executor(*args,**kwargs)
    def diffusion(executor,x,timesteps=None,context=None,y=None,control=None,transformer_options=None,**kwargs):
        options = transformer_options or {}
        if control is not None or options.get("patches") or options.get("patches_replace"):
            raise ValueError("ControlNet and transformer patches are unsupported by native MODEL")
        if any(v is not None for v in kwargs.values()):
            raise ValueError(f"Unsupported native UNet arguments: {sorted(kwargs)}")
        if x.ndim!=4 or x.shape[1]!=4 or context is None or y is None:
            raise ValueError("Expected SDXL latent, context and ADM")
        b,c,h,w=x.shape
        if not 1<=b<=32 or not all(32<=s<=256 and s%4==0 for s in (h,w)):
            raise ValueError("Expected SDXL latent dimensions 32–256 divisible by four")
        if context.ndim!=3 or context.shape[0]!=b or context.shape[2]!=2048 or not 1<=context.shape[1]<=616 or tuple(y.shape)!=(b,2816) or timesteps.numel()!=b:
            raise ValueError("Invalid SDXL context, ADM or timestep")
        times=timesteps.detach().cpu().float().reshape(-1).tolist()
        parts=[]
        i=0
        while i<b:
            model_management.throw_exception_if_processing_interrupted()
            n=2 if i+1<b and times[i]==times[i+1] else 1
            parts.append(predictor.evaluate(x[i:i+n],times[i],context[i:i+n],y[i:i+n]))
            i+=n
        model_management.throw_exception_if_processing_interrupted()
        return torch.cat(parts,dim=0)
    patched.add_wrapper_with_key(WrappersMP.OUTER_SAMPLE,"illustrious_metal",outer)
    patched.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL,"illustrious_metal",diffusion)
    return patched
