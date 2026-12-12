"""Real ComfyUI native checkpoint and ordinary VAE sockets, mocked decoder child."""
import sys
from pathlib import Path
from unittest.mock import patch
comfy,ckpt=map(lambda s:Path(s).resolve(),sys.argv[1:3])
sys.argv=[sys.argv[0],"--cpu"]
sys.path[:0]=[str(comfy),str(Path(__file__).resolve().parents[1])]
import comfy.options
comfy.options.enable_args_parsing()
import torch,numpy as np,nodes
from comfyui_illustrious_metal import checkpoint,render_client
from comfyui_illustrious_metal.nodes import NativeVAE
model,clip,vae=checkpoint.load_native_checkpoint(str(ckpt),[str(Path(__file__).resolve().parents[1]/"target/release/illustrious-metal")],[],native_vae=True)
assert isinstance(vae,NativeVAE) and not list(model.model.diffusion_model.parameters()) and clip is not None
pixels=torch.full((2,256,256,3),.25)
latent=torch.arange(2*4*32*32,dtype=torch.float32).reshape(2,4,32,32)/8192
def fake(cmd,log,**kwargs):
    assert cmd[1]=="vae-io" and cmd[5:8]==["256","256","2"]
    data=np.fromfile(cmd[4],dtype="<f4")
    if cmd[3]=="encode":
        assert np.array_equal(data.reshape(pixels.shape),pixels.numpy())
        latent.permute(0,2,3,1).contiguous().numpy().tofile(cmd[8])
    else:
        assert np.array_equal(data.reshape(2,32,32,4),latent.permute(0,2,3,1).numpy())
        pixels.numpy().tofile(cmd[8])
with patch.object(render_client,"_run",side_effect=fake):
    result=nodes.VAEEncode().encode(vae,pixels)[0]
    assert torch.equal(result["samples"],latent)
    image=nodes.VAEDecode().decode(vae,result)[0]
    assert torch.equal(image,pixels)
    for bad in (pixels[:,:,:255],pixels*float("nan"),pixels*5):
        try:vae.encode(bad)
        except ValueError:pass
        else:raise AssertionError("invalid VAE input")
print("PASS actual checkpoint native VAE socket (no Torch VAE), raw encode/decode and invalid input")
