"""ABBA timing and exact predictor regression for source-aware LoRA prefetch."""
import argparse,hashlib,json,re,subprocess,time
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser()
p.add_argument("checkpoint")
p.add_argument("baseline")
p.add_argument("adapter")
p.add_argument("output",type=Path)
p.add_argument("--binary",default="target/release/illustrious-metal")
a=p.parse_args()
rng=np.random.default_rng(728)
ctx=rng.normal(0,.1,(1,77,2048)).astype("<f4")
adm=rng.normal(0,.1,(1,2816)).astype("<f4")
frames=[]
for i in range(6):
    x=rng.normal(0,.5,(1,64,48,4)).astype("<f4")
    h=json.dumps(dict(batch=1,width=48,height=64,tokens=77,timestep=999-i*130)).encode()+b"\n"
    frames.append((h+x.tobytes()+ctx.tobytes()+adm.tobytes(),x.nbytes))
rows=[]
for exe in (a.baseline,a.binary,a.binary,a.baseline):
    cmd=[exe,"unet-server",a.checkpoint,"--lora",a.adapter,"--lora-scale","0.35","--lora-clip-scale","0","--weight-prefetch-mib","256","--weight-read-threads","2","--kv-contexts","2"]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE) as proc:
        if proc.stdout.read(6)!=b"ready\n":raise RuntimeError(proc.stderr.read().decode())
        times=[];hashes=[]
        for data,n in frames:
            t=time.perf_counter()
            proc.stdin.write(data);proc.stdin.flush()
            raw=proc.stdout.read(n)
            assert len(raw)==n and np.isfinite(np.frombuffer(raw,"<f4")).all()
            hashes.append(hashlib.sha256(raw).hexdigest());times.append(time.perf_counter()-t)
        proc.stdin.close()
        log=proc.stderr.read().decode();assert proc.wait()==0,log
    row=dict(binary=exe,seconds=sum(times),step_seconds=times,hashes=hashes,diagnostics=log)
    rows.append(row);assert hashes==rows[0]["hashes"]
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(rows,indent=2)+"\n")
    print(exe,round(sum(times),4),log[-3000:],flush=True)
print("PASS: 24 exact predictions")
