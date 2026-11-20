"""Verify actual CUDA compute and current OpenGL renderer on the NVIDIA dGPU."""
import ctypes


def require_discrete(backend):
    import torch
    if not torch.cuda.is_available():raise RuntimeError('NVIDIA CUDA unavailable;no fallback')
    torch.cuda.set_device(0)
    name=torch.cuda.get_device_name(0)
    if 'RTX 5060' not in name:raise RuntimeError('Unexpected dedicated CUDA device:'+name)
    backend.env.renderer._gl_context.make_current()
    library=ctypes.WinDLL('opengl32')
    get=library.glGetString;get.argtypes=[ctypes.c_uint];get.restype=ctypes.c_char_p
    vendor=get(0x1F00);renderer=get(0x1F01)
    if vendor is None or renderer is None:raise RuntimeError('Cannot verify current OpenGL renderer')
    vendor=vendor.decode('utf-8','replace');renderer=renderer.decode('utf-8','replace')
    if 'NVIDIA' not in vendor.upper() or 'RTX 5060' not in renderer:raise RuntimeError('Renderer is not required NVIDIA dGPU:'+vendor+' / '+renderer)
    return {'compute_device':'cuda:0','compute_name':name,'gl_vendor':vendor,'gl_renderer':renderer}


def probe():
    from research.skill_recovery import common
    from research.perception_lifecycle.probe import bound_release
    from spatial.backend import RealBackend
    backend=None
    with common.worker_session(common.ROOT/'.runtime/shared_cut_gpu_probe_20261013',stage='dedicated GPU identity probe',device='cuda'):
        try:
            backend=RealBackend('cuda:0');result=require_discrete(backend)
            common.write_json(common.ROOT/'reports/shared_cut_20261013/GPU_PROBE.json',{'status':'PASS','observed_utc':common.now_utc(),**result})
            print(result)
        finally:
            if backend is not None:bound_release(backend)
