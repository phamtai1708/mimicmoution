import os,sys
now_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(now_dir)

import math
import random
import torch
# import logging
import cuda_malloc
import folder_paths
import numpy as np
from PIL import Image
from datetime import datetime
from omegaconf import OmegaConf
from huggingface_hub import snapshot_download
try:
    from moviepy import VideoFileClip, AudioFileClip
except ImportError:
    from moviepy.editor import VideoFileClip, AudioFileClip
from torchvision.transforms.functional import pil_to_tensor, resize, center_crop,to_pil_image

from mimicmotion.pipelines.pipeline_mimicmotion import MimicMotionPipeline
from mimicmotion.utils.loader import create_pipeline
from mimicmotion.utils.utils import save_to_mp4
from mimicmotion.utils.rife import interpolate_video_frames

# logging.basicConfig(level=logging.INFO, format="%(asctime)s: [%(levelname)s] %(message)s")
# logger = logging.getLogger(__name__)
device = torch.device("cuda" if cuda_malloc.cuda_malloc_supported() else "cpu")

input_path = folder_paths.get_input_directory()
output_dir = folder_paths.get_output_directory()
ckpt_dir = os.path.join(now_dir, "models")
svd_dir = os.path.join(ckpt_dir,"stable-video-diffusion-img2vid-xt-1-1")
ASPECT_RATIO = 9 / 16
# yzd-v/DWPose
os.environ["dwpose"] = os.path.join(ckpt_dir,"DWPose")
snapshot_download(repo_id="yzd-v/DWPose",local_dir=os.environ["dwpose"],
                    allow_patterns=["dw-ll_ucoco_384.onnx","yolox_l.onnx"])

from mimicmotion.dwpose.preprocess import get_video_pose, get_image_pose

MIMICMOTION_CKPT_CANDIDATES = (
    "MimicMotion.pth",
    "MimicMotion_1-1.pth",
    "MimicMotion_1.pth",
)

QUALITY_PRESETS = {
    "custom": None,
    # H100 94GB: full frames, 768p, large tiles, no RIFE (best motion fidelity)
    "h100_quality": {
        "resolution": 768,
        "sample_stride": 1,
        "tile_size": 48,
        "tile_overlap": 4,
        "decode_chunk_size": 0,
        "num_inference_steps": 25,
        "guidance_scale": 2.0,
        "fps": 24,
        "enable_rife": False,
        "rife_multiplier": 1,
        "output_fps": 24,
    },
    # H100 94GB: stride 2, fewer steps — good for longer clips
    "h100_fast": {
        "resolution": 768,
        "sample_stride": 2,
        "tile_size": 64,
        "tile_overlap": 4,
        "decode_chunk_size": 0,
        "num_inference_steps": 18,
        "guidance_scale": 2.0,
        "fps": 24,
        "enable_rife": False,
        "rife_multiplier": 1,
        "output_fps": 24,
    },
    # 16GB consumer GPU: sparse render + RIFE
    "consumer_16gb": {
        "resolution": 576,
        "sample_stride": 4,
        "tile_size": 16,
        "tile_overlap": 6,
        "decode_chunk_size": 8,
        "num_inference_steps": 15,
        "guidance_scale": 2.0,
        "fps": 8,
        "enable_rife": True,
        "rife_multiplier": 3,
        "output_fps": 24,
    },
}


def apply_quality_preset(preset, **params):
    overrides = QUALITY_PRESETS.get(preset)
    if overrides:
        params.update(overrides)
    return params


def configure_cuda_performance():
    if not torch.cuda.is_available():
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

def resolve_mimicmotion_ckpt(models_dir: str) -> str:
    for name in MIMICMOTION_CKPT_CANDIDATES:
        path = os.path.join(models_dir, name)
        if os.path.isfile(path):
            return path

    for name in sorted(os.listdir(models_dir)):
        if name.endswith(".pth"):
            return os.path.join(models_dir, name)

    raise FileNotFoundError(
        "MimicMotion checkpoint not found in "
        f"{models_dir}. Expected one of: {', '.join(MIMICMOTION_CKPT_CANDIDATES)}"
    )

def mux_audio_to_video(video_path, audio_path, output_path, fps):
    video_clip = VideoFileClip(video_path)
    audio_clip = AudioFileClip(audio_path)
    try:
        if hasattr(video_clip, "with_audio"):
            video_clip = video_clip.with_audio(audio_clip)
        else:
            video_clip = video_clip.set_audio(audio_clip)
        video_clip.write_videofile(
            output_path,
            fps=fps,
            codec="libx264",
            audio_codec="aac",
            logger=None,
        )
    finally:
        video_clip.close()
        audio_clip.close()

class MimicMotionNode:
    def __init__(self) -> None:
        # weights/stable-video-diffusion-img2vid-xt-1-1
        snapshot_download(repo_id="weights/stable-video-diffusion-img2vid-xt-1-1",local_dir=svd_dir,
                          ignore_patterns=["svd_xt*"],allow_patterns=["*.json","*fp16*"])
        
        # ixaac/MimicMotion
        snapshot_download(repo_id="ixaac/MimicMotion",local_dir=ckpt_dir,
                          allow_patterns="*.pth")
        
        
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required":{
                "ref_image":("IMAGE",),
                "ref_video_path":("VIDEO",),
                "quality_preset": (list(QUALITY_PRESETS.keys()), {
                    "default": "h100_quality",
                    "tooltip": "h100_quality = best motion copy on H100. consumer_16gb = sparse + RIFE.",
                }),
                "resolution":([576,768],{
                    "default":768,
                }),
                "sample_stride":("INT",{
                    "default": 1, "min": 1, "max": 8,
                    "tooltip": "1 = every frame (best quality). Higher = faster, fewer frames rendered.",
                }),
                "tile_size": ("INT",{
                    "default": 48, "min": 8, "max": 64,
                    "tooltip": "Frames per UNet pass. Larger = faster on high VRAM (H100: 48-64).",
                }),
                "tile_overlap": ("INT",{
                    "default": 4, "min": 2, "max": 12,
                }),
                "decode_chunk_size":("INT",{
                    "default": 0, "min": 0, "max": 128,
                    "tooltip": "VAE decode batch. 0 = all frames at once (best quality, needs VRAM).",
                }),
                "num_inference_steps":  ("INT",{
                    "default": 25, "min": 10, "max": 50,
                }),
                "guidance_scale":("FLOAT",{
                    "default": 2.0, "min": 1.0, "max": 3.0, "step": 0.1,
                }),
                "fps": ("INT",{
                    "default": 24, "min": 8, "max": 30,
                    "tooltip": "Output motion FPS (match your source video when not using RIFE).",
                }),
                "seed": ("INT",{
                    "default": 42,
                    "min": 0,
                    "max": 0xffffffffffffffff,
                    "control_after_generate": True,
                }),
                "enable_rife": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Optional RIFE upsampling. Off on H100 when rendering full frame rate.",
                }),
                "rife_multiplier": ("INT", {
                    "default": 1, "min": 1, "max": 4,
                    "tooltip": "Frame multiplier (1=off, 3 for sparse consumer GPU renders).",
                }),
                "output_fps": ("INT", {
                    "default": 24, "min": 8, "max": 60,
                    "tooltip": "Final video FPS when RIFE is enabled.",
                }),
            }
        }
    
    RETURN_TYPES = ("VIDEO",)
    #RETURN_NAMES = ("image_output_name",)

    FUNCTION = "gen_video"

    #OUTPUT_NODE = False

    CATEGORY = "AIFSH_MimicMotion"

    @torch.no_grad()
    def gen_video(self,ref_image,ref_video_path,quality_preset,resolution,sample_stride,
                  tile_size,tile_overlap,decode_chunk_size,num_inference_steps,
                  guidance_scale,fps,seed,enable_rife,rife_multiplier,output_fps):
        configure_cuda_performance()
        params = apply_quality_preset(
            quality_preset,
            resolution=resolution,
            sample_stride=sample_stride,
            tile_size=tile_size,
            tile_overlap=tile_overlap,
            decode_chunk_size=decode_chunk_size,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            fps=fps,
            enable_rife=enable_rife,
            rife_multiplier=rife_multiplier,
            output_fps=output_fps,
        )
        resolution = params["resolution"]
        sample_stride = params["sample_stride"]
        tile_size = params["tile_size"]
        tile_overlap = params["tile_overlap"]
        decode_chunk_size = params["decode_chunk_size"]
        num_inference_steps = params["num_inference_steps"]
        guidance_scale = params["guidance_scale"]
        fps = params["fps"]
        enable_rife = params["enable_rife"]
        rife_multiplier = params["rife_multiplier"]
        output_fps = params["output_fps"]
        if quality_preset != "custom":
            print(f"MimicMotion: preset={quality_preset} → {resolution}p stride={sample_stride} "
                  f"tile={tile_size}/{tile_overlap} steps={num_inference_steps} fps={fps} rife={enable_rife}")

        torch.set_default_dtype(torch.float16)
        infer_config = OmegaConf.load(os.path.join(now_dir,"test.yaml"))
        infer_config.base_model_path = svd_dir
        infer_config.ckpt_path = resolve_mimicmotion_ckpt(ckpt_dir)
        pipeline = create_pipeline(infer_config,device)

        ############################################## Pre-process data ##############################################
        ref_image = ref_image.numpy()[0] * 255
        ref_image = ref_image.astype(np.uint8)
        ref_image = Image.fromarray(ref_image)
        pose_pixels, image_pixels = preprocess(
            ref_video_path, ref_image, 
            resolution=resolution, sample_stride=sample_stride
        )
        vae_decode_chunk = None if decode_chunk_size <= 0 else decode_chunk_size
        task_config = {
            "tile_size": tile_size,
            "tile_overlap": tile_overlap,
            "decode_chunk_size": vae_decode_chunk,
            "num_inference_steps": num_inference_steps,
            "noise_aug_strength": 0,
            "guidance_scale": guidance_scale,
            "fps": fps,
            "seed": seed if isinstance(seed, int) and seed == seed else random.randint(0, 2**32 - 1),
        }
        ########################################### Run MimicMotion pipeline ###########################################
        _video_frames = run_pipeline(
            pipeline, 
            image_pixels, pose_pixels, 
            device, task_config
        )

        save_fps = fps
        if enable_rife and rife_multiplier >= 2:
            print(f"MimicMotion: RIFE interpolation x{rife_multiplier}...")
            _video_frames = interpolate_video_frames(_video_frames, rife_multiplier)
            save_fps = output_fps

        ################################### save results to output folder. ###########################################
        outfile = f"{output_dir}/mimicmotion_{os.path.basename(ref_video_path).split('.')[0]}" \
                    f"_{datetime.now().strftime('%Y%m%d%H%M%S')}.mp4"
        save_to_mp4(_video_frames, outfile, fps=save_fps)
        audio_path = ref_video_path + ".wav"
        if os.path.isfile(audio_path):
            merged_outfile = f"{output_dir}/mimicmotion_{os.path.basename(ref_video_path).split('.')[0]}" \
                    f"_{datetime.now().strftime('%Y%m%d%H%M%S')}.mp4"
            try:
                mux_audio_to_video(outfile, audio_path, merged_outfile, save_fps)
                outfile = merged_outfile
            except Exception as e:
                print(f"Failed to merge audio (video saved without audio): {e}")
        return (outfile, )


class PreViewVideo:
    @classmethod
    def INPUT_TYPES(s):
        return {"required":{
            "video":("VIDEO",),
        }}
    
    CATEGORY = "AIFSH_MimicMotion"
    DESCRIPTION = "hello world!"

    RETURN_TYPES = ()

    OUTPUT_NODE = True

    FUNCTION = "load_video"

    def load_video(self, video):
        video_name = os.path.basename(video)
        video_path_name = os.path.basename(os.path.dirname(video))
        return {"ui":{"video":[video_name,video_path_name]}}

class MimicMotionLoadVideo:
    @classmethod
    def INPUT_TYPES(s):
        files = [f for f in os.listdir(input_path) if os.path.isfile(os.path.join(input_path, f)) and f.split('.')[-1].lower() in ["mp4", "webm", "mkv", "avi"]]
        return {"required":{
            "video":(files,),
        }}
    
    CATEGORY = "AIFSH_MimicMotion"
    DESCRIPTION = "Load motion reference video from input folder"

    RETURN_TYPES = ("VIDEO",)

    OUTPUT_NODE = False

    FUNCTION = "load_video"

    def load_video(self, video):
        video_path = os.path.join(input_path, video)
        video_clip = VideoFileClip(video_path)
        audio_path = video_path + ".wav"
        try:
            if video_clip.audio is not None:
                video_clip.audio.write_audiofile(audio_path, logger=None)
                print(f"bgm save at {audio_path}")
            elif os.path.isfile(audio_path):
                os.remove(audio_path)
        except Exception:
            print("none audio")
        finally:
            video_clip.close()
        return (video_path,)


class MimicMotionPathToImages:
    """Bridge MimicMotion VIDEO path output to IMAGE batch for Frame Interpolate."""

    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "video_path": ("VIDEO",),
        }}

    RETURN_TYPES = ("IMAGE", "INT")
    RETURN_NAMES = ("images", "fps")
    FUNCTION = "load"
    CATEGORY = "AIFSH_MimicMotion"
    DESCRIPTION = "Convert MimicMotion mp4 path to image batch for frame interpolation"

    def load(self, video_path):
        import decord
        vr = decord.VideoReader(video_path, ctx=decord.cpu(0))
        if len(vr) == 0:
            raise ValueError(f"No frames found in video: {video_path}")
        frames = vr.get_batch(list(range(len(vr)))).asnumpy().astype(np.float32) / 255.0
        fps = max(1, int(round(vr.get_avg_fps())))
        return (torch.from_numpy(frames), fps)


def run_pipeline(pipeline: MimicMotionPipeline, image_pixels, pose_pixels, device, task_config):
    image_pixels = [to_pil_image(img.to(torch.uint8)) for img in (image_pixels + 1.0) * 127.5]
    pose_pixels = pose_pixels.unsqueeze(0).to(device)
    generator = torch.Generator(device=device)
    generator.manual_seed(task_config["seed"])
    frames = pipeline(
        image_pixels, image_pose=pose_pixels, num_frames=pose_pixels.size(1),
        tile_size=task_config["tile_size"], tile_overlap=task_config["tile_overlap"],
        height=pose_pixels.shape[-2], width=pose_pixels.shape[-1], fps=task_config["fps"],
        noise_aug_strength=task_config["noise_aug_strength"], num_inference_steps=task_config["num_inference_steps"],
        generator=generator, min_guidance_scale=task_config["guidance_scale"], 
        max_guidance_scale=task_config["guidance_scale"], decode_chunk_size=task_config['decode_chunk_size'], output_type="pt", device=device
    ).frames.cpu()
    video_frames = (frames * 255.0).to(torch.uint8)

    for vid_idx in range(video_frames.shape[0]):
        # deprecated first frame because of ref image
        _video_frames = video_frames[vid_idx, 1:]

    return _video_frames

def preprocess(video_path, image_pixels, resolution=576, sample_stride=2):
    """preprocess ref image pose and video pose

    Args:
        video_path (str): input video pose path
        image_pixels (Image): reference image pil
        resolution (int, optional):  Defaults to 576.
        sample_stride (int, optional): Defaults to 2.
    """
    # image_pixels = pil_loader(image_path)
    image_pixels = pil_to_tensor(image_pixels) # (c, h, w)
    h, w = image_pixels.shape[-2:]
    ############################ compute target h/w according to original aspect ratio ###############################
    if h>w:
        w_target, h_target = resolution, int(resolution / ASPECT_RATIO // 64) * 64
    else:
        w_target, h_target = int(resolution / ASPECT_RATIO // 64) * 64, resolution
    h_w_ratio = float(h) / float(w)
    if h_w_ratio < h_target / w_target:
        h_resize, w_resize = h_target, math.ceil(h_target / h_w_ratio)
    else:
        h_resize, w_resize = math.ceil(w_target * h_w_ratio), w_target
    image_pixels = resize(image_pixels, [h_resize, w_resize], antialias=None)
    image_pixels = center_crop(image_pixels, [h_target, w_target])
    image_pixels = image_pixels.permute((1, 2, 0)).numpy()
    ##################################### get image&video pose value #################################################
    image_pose = get_image_pose(image_pixels)
    video_pose = get_video_pose(video_path, image_pixels, sample_stride=sample_stride)
    pose_pixels = np.concatenate([np.expand_dims(image_pose, 0), video_pose])
    image_pixels = np.transpose(np.expand_dims(image_pixels, 0), (0, 3, 1, 2))
    return torch.from_numpy(pose_pixels.copy()) / 127.5 - 1, torch.from_numpy(image_pixels) / 127.5 - 1
