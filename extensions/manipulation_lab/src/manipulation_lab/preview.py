"""Export recorded simulator RGB, without loading a simulator or GPU."""
import io
from .storage import atomic_write, inside, read_json, write_json
from .runner import verify_episode


def export_preview(run, out, index=0):
    import numpy as np
    from PIL import Image, ImageDraw
    run, out = inside(run), inside(out)
    manifest = read_json(run / "manifest.json")
    if not manifest["identity"]["render"]:
        raise ValueError("This run has no recorded RGB")
    episode = run / "episodes" / f"{index:03d}"
    receipt = verify_episode(episode, manifest)
    frames = []
    with np.load(episode / "trace.npz", allow_pickle=False) as data:
        for i in range(receipt["steps"] + 1):
            canvas = Image.new("RGB", (512, 284), "#182028")
            for j, camera in enumerate(("cam_top", "cam_side")):
                frame = Image.fromarray(data["observation.images." + camera][i])
                canvas.paste(frame.resize((256, 256), Image.Resampling.NEAREST), (j * 256, 0))
            phase = "reset" if i == 0 else str(data["phase"][i - 1])
            ImageDraw.Draw(canvas).text((8, 263), f"DEVELOPMENT | step {i:03d} | {phase} | top / side", fill="white")
            frames.append(canvas)
    out.mkdir(parents=True, exist_ok=False)
    gif = io.BytesIO()
    frames[0].save(gif, format="GIF", save_all=True, append_images=frames[1:], duration=100,
                   loop=0, optimize=False)
    atomic_write(out / "episode.gif", gif.getvalue())
    selected = [0, len(frames) // 5, 2 * len(frames) // 5, 3 * len(frames) // 5, 4 * len(frames) // 5, len(frames) - 1]
    sheet = Image.new("RGB", (1024, 852), "#182028")
    for j, i in enumerate(selected):
        sheet.paste(frames[i], ((j % 2) * 512, (j // 2) * 284))
    png = io.BytesIO()
    sheet.save(png, format="PNG")
    atomic_write(out / "contact_sheet.png", png.getvalue())
    result = {"source_run": str(run), "trace_sha256": receipt["trace_sha256"],
              "source": "recorded_mujoco_rgb", "development_only": True,
              "frames": len(frames), "success": receipt["success"], "selected_frames": selected}
    write_json(out / "PROVENANCE.json", result)
    return {**result, "out": str(out)}
