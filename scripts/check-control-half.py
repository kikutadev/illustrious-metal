#!/usr/bin/env python3
"""Real all-site FP16/FP32 residual regression on the native predictor."""
import argparse,json,subprocess,tempfile,time
import numpy as np
p=argparse.ArgumentParser()
p.add_argument("checkpoint");p.add_argument("baseline");p.add_argument("candidate")
a=p.parse_args()
rng=np.random.default_rng(721)
frames=[]
for b,h,w,half_mask in [(1,32,24,(1<<19)-1),(2,16,16,0x55555),(1,16,20,0)]:
    ctx=rng.normal(0,.1,(b,77,2048)).astype("<f4")
    adm=rng.normal(0,.1,(b,2816)).astype("<f4")
    x=rng.normal(0,.5,(b,h,w,4)).astype("<f4")
    residuals=[]
    for i in range(19):
        block=i if i<9 else 8 if i==9 else 18-i
        scale=1 if block<3 else 2 if block<6 else 4
        c=(320,320,320,320,640,640,640,1280,1280)[block]
        # Actual finite half subnormals and normal values.
        v=rng.normal(0,.01,(b*h//scale,w//scale,c)).astype("<f2" if half_mask&(1<<i) else "<f4")
        residuals.append(v.tobytes())
    header=dict(batch=b,width=w,height=h,tokens=77,timestep=500,control=(1<<19)-1,control_half=half_mask)
    frames.append((json.dumps(header).encode()+b"\n"+x.tobytes()+ctx.tobytes()+adm.tobytes()+b"".join(residuals),x.nbytes))
def run(binary):
    with tempfile.TemporaryFile() as log:
        proc=subprocess.Popen([binary,"unet-server",a.checkpoint],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)
        try:
            assert proc.stdout.read(6)==b"ready\n"
            t=time.monotonic();outputs=[]
            for packet,n in frames:
                proc.stdin.write(packet);proc.stdin.flush()
                y=proc.stdout.read(n)
                assert len(y)==n and np.isfinite(np.frombuffer(y,"<f4")).all()
                outputs.append(y)
            proc.stdin.close();assert proc.wait()==0
            log.seek(0);print(binary,time.monotonic()-t,log.read().decode()[-1500:],flush=True)
            return outputs
        finally:
            if proc.poll() is None:proc.kill();proc.wait()
            proc.stdout.close()
assert run(a.baseline)==run(a.candidate)
print("PASS all 19 residual sites, half/float/mixed, three real predictions bit-exact")
