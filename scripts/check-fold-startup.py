#!/usr/bin/env python3
"""Compare old/new weight-major adapter folding with real two-LoRA predictions."""
import argparse,hashlib,json,subprocess,tempfile,time
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser()
p.add_argument("checkpoint");p.add_argument("baseline");p.add_argument("candidate");p.add_argument("output",type=Path)
p.add_argument("adapters",nargs="+")
a=p.parse_args()
rng=np.random.default_rng(128)
ctx=rng.normal(0,.1,(1,77,2048)).astype("<f4")
adm=rng.normal(0,.1,(1,2816)).astype("<f4")
x=rng.normal(0,.5,(1,16,16,4)).astype("<f4")
packet=json.dumps(dict(batch=1,width=16,height=16,tokens=77,timestep=500)).encode()+b"\n"+x.tobytes()+ctx.tobytes()+adm.tobytes()
flags=[v for i,f in enumerate(a.adapters) for v in ("--lora",f,"--lora-scale",str(.35 if i==0 else -.25),"--lora-clip-scale","0")]
rows=[]
for binary in (a.baseline,a.candidate,a.candidate,a.baseline):
    with tempfile.TemporaryFile() as log:
        start=time.monotonic()
        proc=subprocess.Popen([binary,"unet-server",a.checkpoint,*flags],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)
        try:
            assert proc.stdout.read(6)==b"ready\n"
            ready=time.monotonic()
            proc.stdin.write(packet);proc.stdin.flush()
            out=proc.stdout.read(x.nbytes)
            assert len(out)==x.nbytes and np.isfinite(np.frombuffer(out,"<f4")).all()
            done=time.monotonic();proc.stdin.close();assert proc.wait()==0
            log.seek(0);diagnostics=log.read().decode()
            row=dict(binary=binary,startup=ready-start,predict=done-ready,sha256=hashlib.sha256(out).hexdigest(),diagnostics=diagnostics)
            rows.append(row);print(row,flush=True)
        finally:
            if proc.poll() is None:proc.kill();proc.wait()
            proc.stdout.close()
    a.output.write_text(json.dumps(rows,indent=2)+"\n")
assert len({r["sha256"] for r in rows})==1
print("PASS real multi-adapter prediction exact")
