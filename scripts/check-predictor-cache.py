"""Compare exact predictor context residency, alternating one/two-slot ABBA."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
import numpy as np

def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--binary", default="target/release/illustrious-metal")
    p.add_argument("--output", type=Path, default=Path("output/predictor-cache-abba.json"))
    args = p.parse_args()
    rng = np.random.default_rng(73)
    a = rng.normal(0, .1, (1,77,2048)).astype("<f4")
    b = rng.normal(0, .1, (1,154,2048)).astype("<f4")
    c = rng.normal(0, .1, (2,77,2048)).astype("<f4")
    cases = []
    for i,ctx in enumerate([a,b,a,b,a,b,c,a,b,c]):
        batch,tokens,_ = ctx.shape
        x = rng.normal(0,.5,(batch,64,48,4)).astype("<f4")
        adm = rng.normal(0,.1,(batch,2816)).astype("<f4")
        header = json.dumps(dict(batch=batch,width=48,height=64,tokens=tokens,timestep=999-i*75)).encode()+b"\n"
        cases.append((header+x.tobytes()+ctx.tobytes()+adm.tobytes(),x.nbytes))
    rows = []
    for slots in [1,2,2,1]:
        with subprocess.Popen([args.binary,"unet-server",args.checkpoint,"--kv-contexts",str(slots)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE) as proc:
            assert proc.stdout.read(6)==b"ready\n"
            t = time.monotonic()
            hashes=[]
            for packet,nbytes in cases:
                proc.stdin.write(packet)
                proc.stdin.flush()
                data=proc.stdout.read(nbytes)
                assert len(data)==nbytes and np.isfinite(np.frombuffer(data,dtype="<f4")).all()
                hashes.append(hashlib.sha256(data).hexdigest())
            elapsed=time.monotonic()-t
            proc.stdin.close()
            log=proc.stderr.read().decode()
            assert proc.wait()==0,log
            rows.append(dict(slots=slots,seconds=elapsed,hashes=hashes,diagnostics=log))
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(rows,indent=2)+"\n")
        print(slots,elapsed,log,flush=True)
    assert all(r["hashes"]==rows[0]["hashes"] for r in rows)
    print("All 40 responses match exactly.")

if __name__=="__main__":
    main()
