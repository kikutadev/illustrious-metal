"""Weightless SDXL diffusion module used by the Comfy MODEL wrapper."""
import torch

class NativeDiffusion(torch.nn.Module):
    """No torch UNet weights; only the native diffusion wrapper may execute."""
    dtype = torch.float16

    def forward(self, x, timesteps=None, context=None, y=None, control=None, transformer_options=None, **kwargs):
        from comfy.patcher_extension import WrapperExecutor, WrappersMP, get_all_wrappers
        options = transformer_options or {}
        def missing(*args, **kwargs):
            raise RuntimeError("Native diffusion wrapper missing")
        wrappers = get_all_wrappers(WrappersMP.DIFFUSION_MODEL, options)
        return WrapperExecutor.new_class_executor(missing,self,wrappers).execute(x,timesteps,context,y,control,options,**kwargs)
