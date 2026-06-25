import os
import urllib.request

import folder_paths

RIFE_MODEL_NAME = "rife_v4.25_lite.safetensors"
RIFE_DOWNLOAD_URLS = [
    "https://huggingface.co/Comfy-Org/frame_interpolation/resolve/main/frame_interpolation/rife_v4.25_lite.safetensors",
    "https://huggingface.co/Comfy-Org/frame_interpolation/resolve/main/frame_interpolation/rife_v4.25.safetensors",
]

_rife_patcher_cache = {}


def get_frame_interpolation_dir() -> str:
    paths = folder_paths.get_folder_paths("frame_interpolation")
    fi_dir = paths[0] if paths else os.path.join(folder_paths.models_dir, "frame_interpolation")
    os.makedirs(fi_dir, exist_ok=True)
    return fi_dir


def ensure_rife_model(model_name: str = RIFE_MODEL_NAME) -> str:
    fi_dir = get_frame_interpolation_dir()
    model_path = os.path.join(fi_dir, model_name)
    if os.path.isfile(model_path) and os.path.getsize(model_path) > 1_000_000:
        return model_name

    print(f"MimicMotion: downloading RIFE model {model_name}...")
    last_error = None
    for url in RIFE_DOWNLOAD_URLS:
        try:
            tmp_path = model_path + ".download"
            urllib.request.urlretrieve(url, tmp_path)
            if os.path.getsize(tmp_path) < 1_000_000:
                raise OSError("Downloaded file is too small")
            os.replace(tmp_path, model_path)
            print(f"MimicMotion: RIFE model saved to {model_path}")
            return model_name
        except Exception as e:
            last_error = e
            if os.path.isfile(model_path + ".download"):
                os.remove(model_path + ".download")
            print(f"MimicMotion: RIFE download failed from {url}: {e}")

    raise RuntimeError(
        f"Could not download {model_name}. Place it manually in {fi_dir}. Last error: {last_error}"
    )


def get_rife_patcher(model_name: str = RIFE_MODEL_NAME):
    if model_name not in _rife_patcher_cache:
        from comfy_extras.nodes_frame_interpolation import FrameInterpolationModelLoader

        ensure_rife_model(model_name)
        _rife_patcher_cache[model_name] = FrameInterpolationModelLoader.execute(model_name)[0]
    return _rife_patcher_cache[model_name]


def interpolate_video_frames(frames_fchw_uint8, multiplier: int):
    """Interpolate uint8 tensor [F,C,H,W] using ComfyUI RIFE."""
    if multiplier < 2 or frames_fchw_uint8.shape[0] < 2:
        return frames_fchw_uint8

    from comfy import model_management
    from comfy_extras.nodes_frame_interpolation import FrameInterpolate

    images = frames_fchw_uint8.permute(0, 2, 3, 1).float() / 255.0
    patcher = get_rife_patcher()
    try:
        result = FrameInterpolate.execute(patcher, images, multiplier)[0]
    finally:
        model_management.soft_empty_cache()
    return (result.clamp(0.0, 1.0) * 255.0).byte().permute(0, 3, 1, 2)
