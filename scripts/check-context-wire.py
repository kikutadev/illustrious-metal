#!/usr/bin/env python3
"""Real SDXL wire regression: exact context references, batch, ADM and controls."""
import argparse,json,re,subprocess,tempfile
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser()
p.add_argument("checkpoint");p.add_argument("--binary",default="target/release/illustrious-metal")
a=p.parse_args()
rng=np.random.default_rng(381)
ctx=[rng.normal(0,.1,(b,t,2048)).astype("<f4") for b,t in ((1,77),(1,154),(2,77))]
frames=[]
for i,w,h,control in [(0,16,16,False),(1,16,16,False),(0,16,16,True),(1,20,16,False),(2,16,16,False),(0,16,16,False),(2,16,16,True)]:
    b,t,_=ctx[i].shape
    x=rng.normal(0,.5,(b,h,w,4)).astype("<f4").tobytes()
    adm=rng.normal(0,.1,(b,2816)).astype("<f4").tobytes()
    residual=rng.normal(0,.01,(b*h,w,320)).astype("<f2").tobytes() if control else b""
    frames.append((i,dict(batch=b,width=w,height=h,tokens=t,timestep=500,control=int(control),control_half=int(control)),x,adm,residual))
def run(reuse,capacity):
    cmd=[a.binary,"unet-server",a.checkpoint,"--kv-contexts",str(capacity)]
    with tempfile.TemporaryFile() as log:
        proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)
        try:
            assert proc.stdout.read(6)==b"ready\n"
            out=[];slots=[None]*capacity;recent=[];saved=0
            for i,h,x,adm,residual in frames:
                hit=slots.index(i) if i in slots else None
                head=dict(h);data=ctx[i].tobytes()
                if hit is not None and reuse:
                    head["context_slot"]=hit;saved+=len(data);data=b""
                proc.stdin.write(json.dumps(head).encode()+b"\n"+x+data+adm+residual);proc.stdin.flush()
                y=proc.stdout.read(len(x));assert len(y)==len(x)
                assert np.isfinite(np.frombuffer(y,dtype="<f4")).all()
                out.append(y)
                slot=hit if hit is not None else (slots.index(None) if None in slots else recent[-1])
                slots[slot]=i
                if slot in recent:recent.remove(slot)
                recent.insert(0,slot)
            proc.stdin.close();assert proc.wait()==0
            log.seek(0);report=log.read().decode()
            assert f"omitted_context_bytes={saved}" in report,report[-2000:]
            return out,saved
        finally:
            if proc.poll() is None:proc.kill();proc.wait()
            proc.stdout.close()
base,_=run(False,2)
new,saved=run(True,2)
assert base==new
assert saved==3153920,saved
print("PASS seven exact predictions including mixed FP16 controls, batch and geometry; saved",saved,"bytes",flush=True)
