#!/usr/bin/env python3
"""Compare native raw VAE transport to prior standalone images and single batches."""
import argparse,json,subprocess,tempfile
from pathlib import Path
from PIL import Image
import numpy as np
p=argparse.ArgumentParser()
p.add_argument("binary");p.add_argument("checkpoint");p.add_argument("prefix",nargs=2)
a=p.parse_args()
prefixes=list(map(Path,a.prefix))
images=[np.array(Image.open(p.with_suffix(".png")).convert("RGB")) for p in prefixes]
h,w,_=images[0].shape
assert all(x.shape==(h,w,3) for x in images)
latents=[np.fromfile(p.with_name(p.name+"-latent.f32"),dtype="<f4")/np.float32(.13025) for p in prefixes]
def run(mode,source,width,height,count,dest,ok=True):
    r=subprocess.run([a.binary,"vae-io",a.checkpoint,mode,str(source),str(width),str(height),str(count),str(dest)],capture_output=True,text=True)
    assert (r.returncode==0)==ok,r.stderr[-3000:]
    return json.loads(r.stdout) if ok else None
with tempfile.TemporaryDirectory() as d:
    d=Path(d);source=d/"latent.f32";out=d/"batch.f32"
    np.stack(latents).tofile(source)
    report=run("decode",source,w,h,2,out)
    rgb=np.fromfile(out,dtype="<f4").reshape(2,h,w,3)
    for i,x in enumerate(latents):
        x.tofile(source);single=d/f"single-{i}.f32"
        run("decode",source,w,h,1,single)
        assert np.array_equal(np.fromfile(single,dtype="<f4").reshape(h,w,3),rgb[i])
        assert np.array_equal(np.floor(rgb[i]*255+.5).astype(np.uint8),images[i])
    # Native image encode batch versus separate calls, plus unscaled geometry.
    px=np.stack([x[:256,:256].astype("<f4")/255 for x in images])
    px.tofile(source);batch=d/"encoded.f32"
    run("encode",source,256,256,2,batch)
    enc=np.fromfile(batch,dtype="<f4").reshape(2,32,32,4)
    assert np.isfinite(enc).all()
    for i,x in enumerate(px):
        x.tofile(source);single=d/f"encoded-{i}.f32"
        run("encode",source,256,256,1,single)
        assert np.array_equal(np.fromfile(single,dtype="<f4").reshape(32,32,4),enc[i])
    np.array([float("nan")],dtype="<f4").tofile(source)
    bad=d/"bad.f32";run("decode",source,w,h,2,bad,ok=False);assert not bad.exists()
    print("PASS native decode batch/single/prior PNG exact, native encode batch/single exact",report,flush=True)
