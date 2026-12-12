#!/usr/bin/env python3
"""Compare native VAE decode output and sampled peak Metal memory, alternating builds."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import re
import sys
import numpy as np

p=argparse.ArgumentParser()
p.add_argument("checkpoint",type=Path)
p.add_argument("baseline",type=Path)
p.add_argument("candidate",type=Path)
p.add_argument("--width",type=int,default=1024)
p.add_argument("--height",type=int,default=1536)
p.add_argument("--repeats",type=int,default=2)
p.add_argument("--mode",choices=("encode","decode"),default="decode")
p.add_argument("--count",type=int,default=1)
a=p.parse_args()
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    source=root/"input.f32"
    rng=np.random.default_rng(138)
    if a.mode=="decode":
        data=rng.normal(0,1,(a.count,a.height//8,a.width//8,4)).astype("<f4")
        expected_size=a.count*a.width*a.height*3*4
    else:
        data=rng.random((a.count,a.height,a.width,3),dtype=np.float32).astype("<f4")
        expected_size=a.count*(a.width//8)*(a.height//8)*4*4
    data.tofile(source)
    rows=[]
    order=[("baseline",a.baseline),("candidate",a.candidate)]
    for repeat in range(a.repeats):
        for label,binary in (order if repeat%2==0 else order[::-1]):
            dest=root/"image.f32"
            command=[str(binary.resolve()),"vae-io",str(a.checkpoint.resolve()),a.mode,str(source),str(a.width),str(a.height),str(a.count),str(dest)]
            if sys.platform=="darwin":command=["/usr/bin/time","-l",*command]
            run=subprocess.run(command,capture_output=True,text=True,check=True)
            report=json.loads(run.stdout)
            digest=hashlib.sha256(dest.read_bytes()).hexdigest()
            assert dest.stat().st_size==expected_size
            row=dict(build=label,sha256=digest,seconds=report["seconds"],sampled_metal_peak_bytes=report["sampled_metal_peak_bytes"])
            for field,pattern in (("rss_peak_bytes",r"^\s*(\d+)\s+maximum resident set size"),("physical_footprint_peak_bytes",r"^\s*(\d+)\s+peak memory footprint")):
                match=re.search(pattern,run.stderr,re.M)
                if match:row[field]=int(match.group(1))
            if "input_staging_bytes" in report:row["input_staging_bytes"]=report["input_staging_bytes"]
            rows.append(row)
            print(json.dumps(row),flush=True)
            dest.unlink()
    assert len({r["sha256"] for r in rows})==1
    print("PASS all VAE float outputs bit-identical",flush=True)
