"""Capture a fixed-shape denoiser while preserving its scheduler and sampling RNG."""
import time


def capture_unet_graph(torch, original, inputs, result):
    started = time.perf_counter()
    buffers = tuple(value.clone() for value in inputs)
    current = torch.cuda.current_stream()
    warm = torch.cuda.Stream()
    warm.wait_stream(current)
    with torch.cuda.stream(warm):
        for _ in range(3):
            original(*buffers)
    current.wait_stream(warm)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = original(*buffers)
    torch.cuda.synchronize()
    result["graph_setup_s"] = time.perf_counter() - started

    def replay(sample, timestep, global_cond):
        for value, buffer in zip((sample, timestep, global_cond), buffers, strict=True):
            if (value.shape, value.dtype, value.device) != (buffer.shape, buffer.dtype, buffer.device):
                raise ValueError("captured UNet input identity differs")
            buffer.copy_(value)
        graph.replay()
        return output

    return replay, buffers


def install_unet_graph(torch, model, result):
    unet = model.unet
    original = unet.forward
    replay = None

    def forward(sample, timestep, global_cond):
        nonlocal replay
        if replay is None:
            replay, _ = capture_unet_graph(torch, original, (sample, timestep, global_cond), result)
        return replay(sample, timestep, global_cond)

    unet.forward = forward


