# Set the web directory, any .js file in that directory will be loaded by the frontend as a frontend extension
WEB_DIRECTORY = "./web"

from .nodes import MimicMotionNode, MimicMotionLoadVideo, PreViewVideo, MimicMotionPathToImages
# A dictionary that contains all nodes you want to export with their names
# NOTE: names should be globally unique (never register as "LoadVideo" — conflicts with ComfyUI core)
NODE_CLASS_MAPPINGS = {
    "MimicMotionNode": MimicMotionNode,
    "MimicMotionLoadVideo": MimicMotionLoadVideo,
    "PreViewVideo": PreViewVideo,
    "MimicMotionPathToImages": MimicMotionPathToImages,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MimicMotionLoadVideo": "Load Video (MimicMotion)",
    "MimicMotionNode": "MimicMotion (Generate)",
    "PreViewVideo": "Preview Video (MimicMotion)",
    "MimicMotionPathToImages": "MimicMotion Video → Images",
}
