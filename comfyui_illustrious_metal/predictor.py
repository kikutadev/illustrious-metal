"""Native predictor child lifecycle and binary tensor transport."""
import contextlib
import json
import logging
import os
import select
import subprocess
import tempfile

import numpy as np
import torch
import comfy.model_management as model_management

from .control import control_entries

class Predictor:
    def __init__(self, command):
        self.command = tuple(command)
        self.child = None
        count=int(self.command[self.command.index("--kv-contexts")+1]) if "--kv-contexts" in self.command else 1
        if count not in (1,2):raise ValueError("Expected one or two native context slots")
        self.contexts=[None]*count
        self.recent=[]

    @contextlib.contextmanager
    def session(self):
        if self.child is not None:
            raise RuntimeError("Concurrent Illustrious Metal sampling is unsupported")
        self.contexts[:]=[None]*len(self.contexts)
        self.recent.clear()
        with tempfile.TemporaryFile() as log:
            self.child = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, bufsize=0)
            try:
                os.set_blocking(self.child.stdin.fileno(), False)
                os.set_blocking(self.child.stdout.fileno(), False)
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
                self.contexts[:]=[None]*len(self.contexts)
                self.recent.clear()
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
                if child.returncode==0:
                    log.seek(0)
                    diagnostics=log.read().decode(errors='replace').strip()
                    if diagnostics:
                        logging.info("Illustrious Metal predictor: %s",diagnostics[-8192:])

    def _read(self, count):
        chunks = bytearray(count)
        view = memoryview(chunks)
        fd = self.child.stdout.fileno()
        while view:
            model_management.throw_exception_if_processing_interrupted()
            if select.select([fd],[],[],0.25)[0]:
                try:
                    n = os.readv(fd,[view[:65536]])
                except BlockingIOError:
                    continue
                if not n:
                    raise EOFError("Native predictor closed stdout")
                view=view[n:]
        return chunks

    def _write(self, data):
        view = memoryview(data)
        fd = self.child.stdin.fileno()
        while view:
            model_management.throw_exception_if_processing_interrupted()
            if select.select([],[fd],[],0.25)[1]:
                try:
                    n = os.write(fd, view[:65536])
                except BlockingIOError:
                    continue
                if not n:
                    raise EOFError("Native predictor closed stdin")
                view = view[n:]

    def _write_tensor(self, tensor, half=False):
        # Keep the contiguous CPU array alive during the pipe write. Avoid
        # copying every large ControlNet residual again via ndarray.tobytes().
        cpu=tensor.detach().cpu()
        if half:
            if cpu.dtype!=torch.float16:
                raise ValueError("Half control wire requires FP16 input")
        else:
            cpu=cpu.float()
        array=cpu.contiguous().numpy().astype("<f2" if half else "<f4",copy=False)
        self._write(memoryview(array).cast("B"))

    def evaluate(self, x, t, context, adm, control=None):
        child = self.child
        if child is None:
            raise RuntimeError("Native predictor must run within a sampling session")
        b,c,h,w = x.shape
        header = dict(batch=b,width=w,height=h,tokens=context.shape[1],timestep=float(t))
        entries=control_entries(control,b,h,w)
        mask=sum(1<<i for i,value in enumerate(entries) if value is not None)
        half_mask=sum(1<<i for i,value in enumerate(entries)
                      if value is not None and value.dtype==torch.float16)
        if mask:
            header["control"]=mask
        if half_mask:
            header["control_half"]=half_mask
        ctx=context.detach().cpu().float().contiguous().numpy().astype("<f4",copy=False)
        if not np.isfinite(ctx).all():
            raise ValueError("Nonfinite native context")
        bits=ctx.view("<u4")
        hit=next((i for i,value in enumerate(self.contexts) if value is not None and np.array_equal(value,bits)),None)
        if hit is not None:header["context_slot"]=hit
        self._write(json.dumps(header,allow_nan=False).encode()+b"\n")
        self._write_tensor(x.permute(0,2,3,1))
        if hit is None:self._write(memoryview(ctx).cast("B"))
        self._write_tensor(adm)
        for i,value in enumerate(entries):
            if value is not None:
                self._write_tensor(value.permute(0,2,3,1),bool(half_mask & (1<<i)))
        data = self._read(b*h*w*4*4)
        if len(data) != b*h*w*4*4:
            raise EOFError("Incomplete native epsilon response")
        result = np.frombuffer(data,dtype="<f4").reshape(b,h,w,4).transpose(0,3,1,2)
        if not np.isfinite(result).all():
            raise RuntimeError("Nonfinite native epsilon response")
        if hit is None:
            slot=next((i for i,value in enumerate(self.contexts) if value is None),None)
            if slot is None:slot=self.recent[-1]
            self.contexts[slot]=bits.copy()
        else:slot=hit
        if slot in self.recent:self.recent.remove(slot)
        self.recent.insert(0,slot)
        return torch.from_numpy(np.ascontiguousarray(result)).to(x.device)
