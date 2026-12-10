"""Sequential, evidence-led predictor experiments. Exact output gate precedes timing."""
import argparse, hashlib, json, re, subprocess, time
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("baseline")
    p.add_argument("output",type=Path)
    p.add_argument("--binary",default="target/release/illustrious-metal")
    args=p.parse_args()
    rng=np.random.default_rng(20261211)
    a=rng.normal(0,.1,(1,77,2048)).astype("<f4")
    b=rng.normal(0,.1,(1,154,2048)).astype("<f4")
    packets=[]
    for i,ctx in enumerate([a,b,a,b,a,b]):
        batch,tokens,_=ctx.shape
        x=rng.normal(0,.5,(batch,48,40,4)).astype("<f4")
        adm=rng.normal(0,.1,(batch,2816)).astype("<f4")
        hdr=json.dumps(dict(batch=batch,width=40,height=48,tokens=tokens,timestep=999-i*130)).encode()+b"\n"
        packets.append((hdr+x.tobytes()+ctx.tobytes()+adm.tobytes(),x.nbytes))
    def run(binary,options):
        flags=[s for k,v in options.items() for s in [k,str(v)]]
        t0=time.perf_counter()
        with subprocess.Popen([binary,"unet-server",args.checkpoint,*flags],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE) as proc:
            if proc.stdout.read(6)!=b"ready\n":
                raise RuntimeError(proc.stderr.read().decode())
            startup=time.perf_counter()-t0
            times=[]; hashes=[]
            for data,n in packets:
                t=time.perf_counter()
                proc.stdin.write(data);proc.stdin.flush()
                raw=proc.stdout.read(n)
                assert len(raw)==n and np.isfinite(np.frombuffer(raw,"<f4")).all()
                hashes.append(hashlib.sha256(raw).hexdigest())
                times.append(time.perf_counter()-t)
            proc.stdin.close()
            log=proc.stderr.read().decode()
            assert proc.wait()==0,log
        peak=int(re.search(r"sampled_metal_peak_bytes=(\d+)",log)[1])
        return dict(binary=binary,options=options,seconds=sum(times),step_seconds=times,startup=startup,peak=peak,hashes=hashes,log=log)
    current_bin=args.baseline;current={}
    changes=[("direct-wire-read",{}),("two-context-slots",{"--kv-contexts":2}),("resident-512",{"--resident-mib":512}),("resident-1536",{"--resident-mib":1536}),("resident-3072",{"--resident-mib":3072}),("resident-6144",{"--resident-mib":6144}),("parallel-read2",{"--weight-read-threads":2}),("parallel-read4",{"--weight-read-threads":4}),("prefetch128",{"--weight-prefetch-mib":128}),("prefetch512",{"--weight-prefetch-mib":512})]
    rows=[]; reference=None
    for name,delta in changes:
        before=run(current_bin,current)
        if reference is None:reference=before["hashes"]
        assert before["hashes"]==reference
        candidate={**current,**delta}
        test=run(args.binary,candidate)
        after=run(current_bin,current)
        assert after["hashes"]==reference
        exact=test["hashes"]==reference
        baseline=(before["seconds"]+after["seconds"])/2
        gain=1-test["seconds"]/baseline
        # Require improvement against both neighbors, not a single noisy baseline.
        adopted=exact and test["seconds"] < .97*min(before["seconds"],after["seconds"]) and test["peak"] < 7*1024**3
        if name=="direct-wire-read":adopted=exact
        rows.append(dict(name=name,before=before,candidate=test,after=after,exact=exact,gain=gain,adopted=adopted))
        if adopted:current_bin=args.binary;current=candidate
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(dict(cycles=rows,selected=current),indent=2)+"\n")
        print(name,"exact",exact,"seconds",round(baseline,3),round(test["seconds"],3),"peak",test["peak"],"adopt",adopted,flush=True)

if __name__=="__main__":main()
